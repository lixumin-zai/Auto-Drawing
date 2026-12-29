"""V4 Pure End-to-End 3D Continuous Pen-Tip 1D-DiT Rectified Flow Matching Head:
Zero-Box, Dual-Scale Fovea+Wide 2D Cross-Attention, Clip-Free `arcsinh` Coords, and Global Stride-2 `grid_sample`.

Generates normalized-progress `C_j in R^{M x 4} = [u_x, u_y, z_press_lift, dt_norm]` spanning `u in [0, 1]`
for EVERY character on the full image in parallel!
- Anchored ONLY by the character's 2D center cursor `(cx, cy) in [0, 1]^2` (ZERO bounding box!)
- Dual-scale 2D visual tokens for Cross-Attention:
    * Fovea (`10x10 = 100` tokens around `(cx, cy)` on `stride=2` `F_highres`) -> sharp 2px detail on small/normal text
    * Wide/Global (`8x8 = 64` tokens around `(cx, cy)` on anti-aliased pooled `F_highres`) -> full view of huge/wide-span chars!
- Global in-loop `grid_sample`: inverts `xy_t = cursor + tau * sinh(u_t)` and samples the ENTIRE `384x384` `stride=2`
  page feature map directly underneath every trajectory point — ZERO window boundary, ZERO clipping!
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FlowHeadConfig


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if (ch % 8 == 0 and ch >= 8) else (4 if ch % 4 == 0 else 1)
    return nn.GroupNorm(groups, ch)


def _fourier_encode(vals: torch.Tensor, num_freqs: int = 6) -> torch.Tensor:
    freqs = (2.0 ** torch.arange(num_freqs, device=vals.device, dtype=torch.float32)) * math.pi
    ang = vals.float().unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(*vals.shape[:-1], vals.shape[-1] * 2 * num_freqs)


class SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class _RoIResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            _gn(ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            _gn(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class DiT1DBlock(nn.Module):
    """1D Diffusion Transformer block with:
    1. Temporal Self-Attention across all M pen-tip trajectory points
    2. Dual-Scale 2D Spatial Cross-Attention into Fovea + Wide visual tokens
    3. GELU FFN — all modulated via AdaLN-Zero!
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm_cross = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_kv = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(approximate="tanh"),
            nn.Linear(hid, dim),
        )

        ada_mid = max(128, dim // 2)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, ada_mid),
            nn.SiLU(),
            nn.Linear(ada_mid, 9 * dim),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, roi_tokens: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift_c, scale_c, gate_c, shift2, scale2, gate2 = self.adaLN(cond).chunk(9, dim=-1)

        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + gate1.unsqueeze(1) * sa_out

        q_c = self.norm_cross(x) * (1.0 + scale_c.unsqueeze(1)) + shift_c.unsqueeze(1)
        kv = self.norm_kv(roi_tokens)
        ca_out, _ = self.cross_attn(q_c, kv, kv, need_weights=False)
        x = x + gate_c.unsqueeze(1) * ca_out

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.mlp(h2)
        return x


class StrokeFlowMatchingDiT(nn.Module):
    """V4 Zero-Box 1D-DiT velocity field `v_theta(X_t, t, h_j, cursor_j, F_highres)` with Dual-Scale Cross-Attention."""

    def __init__(self, vlm_hidden_size: int, cfg: FlowHeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.dit_dim
        self.num_points = cfg.num_points
        self.point_dim = cfg.point_dim
        self.arcsinh_tau = float(cfg.arcsinh_tau)

        Gf = int(cfg.fovea_grid_size)
        Gw = int(cfg.wide_grid_size)
        self.fovea_grid_size = Gf
        self.wide_grid_size = Gw
        self.fovea_half_span = float(cfg.fovea_half_span)
        self.wide_half_span = float(cfg.wide_half_span)

        # Point input + global stride-2 in-loop visual feature projection
        self.point_in = nn.Linear(cfg.point_dim + cfg.highres_dim, D)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.num_points, D) * 0.02)

        # Global conditioning: time + VLM hidden + 2D cursor & modality + visual global summary
        self.time_emb = SinusoidalTimestepEmbedder(D)
        self.vlm_proj = nn.Sequential(
            nn.LayerNorm(vlm_hidden_size),
            nn.Linear(vlm_hidden_size, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        # cursor(2) + fourier(2*2*6=24) + modality_probs(3) = 29
        self.cursor_mod_proj = nn.Sequential(
            nn.Linear(2 + 24 + 3, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )

        # Dual-Scale 2D visual token encoders (Fovea: fine local; Wide: full-page / giant-char context!)
        roi_mid = max(64, D // 2)
        self.fovea_stem = nn.Sequential(
            nn.Conv2d(cfg.highres_dim + 2, roi_mid, kernel_size=3, padding=1, bias=False),
            _gn(roi_mid),
            nn.SiLU(inplace=True),
            _RoIResBlock(roi_mid),
            _RoIResBlock(roi_mid),
        )
        self.fovea_proj = nn.Linear(roi_mid, D)
        self.fovea_pos_emb = nn.Parameter(torch.randn(1, Gf * Gf, D) * 0.02)

        self.wide_stem = nn.Sequential(
            nn.Conv2d(cfg.highres_dim + 2, roi_mid, kernel_size=3, padding=1, bias=False),
            _gn(roi_mid),
            nn.SiLU(inplace=True),
            _RoIResBlock(roi_mid),
        )
        self.wide_proj = nn.Linear(roi_mid, D)
        self.wide_pos_emb = nn.Parameter(torch.randn(1, Gw * Gw, D) * 0.02)

        self.roi_global_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )

        self.blocks = nn.ModuleList([DiT1DBlock(D, cfg.dit_heads) for _ in range(cfg.dit_depth)])
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.out_proj = nn.Linear(D, cfg.point_dim)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Canonical offset grids in [-1, 1] scaled by fovea_half_span / wide_half_span around (cx, cy)
        fy, fx = torch.meshgrid(torch.linspace(-1.0, 1.0, Gf), torch.linspace(-1.0, 1.0, Gf), indexing="ij")
        self.register_buffer("fovea_offsets", torch.stack([fx, fy], dim=-1).reshape(1, Gf * Gf, 2), persistent=False)
        self.register_buffer("fovea_coords", torch.stack([fx, fy], dim=0).unsqueeze(0), persistent=False)

        wy, wx = torch.meshgrid(torch.linspace(-1.0, 1.0, Gw), torch.linspace(-1.0, 1.0, Gw), indexing="ij")
        self.register_buffer("wide_offsets", torch.stack([wx, wy], dim=-1).reshape(1, Gw * Gw, 2), persistent=False)
        self.register_buffer("wide_coords", torch.stack([wx, wy], dim=0).unsqueeze(0), persistent=False)

        self.register_buffer("dim_weights", torch.tensor([2.5, 2.5, 1.5, 0.35], dtype=torch.float32), persistent=False)
        self.register_buffer("tan_weights", torch.tensor([2.5, 2.5, 1.0], dtype=torch.float32), persistent=False)

    def _arcsinh_to_grid_coords(self, u_xy: torch.Tensor, cursors: torch.Tensor) -> torch.Tensor:
        """Exact inverse mapping from center-relative `arcsinh` coords `(N, K, 2)` + `cursors (N, 2)`
        to PyTorch `grid_sample` coordinates in `[-1, 1]^2` across the ENTIRE full-page canvas!
        """
        disp = self.arcsinh_tau * torch.sinh(torch.clamp(u_xy.float(), -3.2, 3.2))  # (N, K, 2)
        global_xy = cursors.float().unsqueeze(1) + disp                             # [0, 1]
        grid_xy = torch.clamp(global_xy * 2.0 - 1.0, -1.10, 1.10)
        return grid_xy

    def _sample_highres_features(
        self,
        f_map: torch.Tensor,          # (B, C, Hf, Wf)
        batch_indices: torch.Tensor,  # (N,)
        grid_xy: torch.Tensor,        # (N, K, 2) in [-1, 1]
    ) -> torch.Tensor:
        N, K, _ = grid_xy.shape
        C = f_map.shape[1]
        out = torch.zeros((N, K, C), device=f_map.device, dtype=f_map.dtype)
        for b in torch.unique(batch_indices):
            mask = batch_indices == b
            g_b = grid_xy[mask].unsqueeze(0)  # (1, N_b, K, 2)
            sampled = F.grid_sample(
                f_map[b:b + 1],
                g_b.to(dtype=f_map.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            out[mask] = sampled[0].permute(1, 2, 0)
        return out

    def _extract_dual_scale_tokens(
        self,
        f_hr_w: torch.Tensor,         # (B, C_hr, Hf, Wf) stride-2 FPN
        batch_indices: torch.Tensor,  # (N,)
        cursors_w: torch.Tensor,      # (N, 2) in [0, 1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract concentric Fovea (10x10 local) + Wide (8x8 global/wide) 2D visual tokens around `(cx, cy)`."""
        N = cursors_w.shape[0]
        Gf = self.fovea_grid_size
        Gw = self.wide_grid_size
        work_dtype = f_hr_w.dtype

        # 1. Fovea 10x10 crisp local grid around (cx, cy) on full stride-2 F_highres
        f_xy = cursors_w.unsqueeze(1) + self.fovea_offsets.to(dtype=work_dtype) * self.fovea_half_span
        f_grid = torch.clamp(f_xy * 2.0 - 1.0, -1.15, 1.15)
        f_samp = self._sample_highres_features(f_hr_w, batch_indices, f_grid)  # (N, Gf*Gf, C_hr)
        f_map = f_samp.permute(0, 2, 1).reshape(N, self.cfg.highres_dim, Gf, Gf)
        f_enc = self.fovea_stem(torch.cat([f_map, self.fovea_coords.expand(N, -1, -1, -1).to(dtype=work_dtype)], dim=1))
        f_tokens = self.fovea_proj(f_enc.flatten(2).transpose(1, 2)) + self.fovea_pos_emb.to(dtype=work_dtype)

        # 2. Wide 8x8 anti-aliased grid around (cx, cy) covering giant/wide-span chars with ZERO clipping!
        f_wide_map = F.avg_pool2d(f_hr_w, kernel_size=4, stride=4) if min(f_hr_w.shape[-2:]) >= 32 else f_hr_w
        w_xy = cursors_w.unsqueeze(1) + self.wide_offsets.to(dtype=work_dtype) * self.wide_half_span
        w_grid = torch.clamp(w_xy * 2.0 - 1.0, -1.15, 1.15)
        w_samp = self._sample_highres_features(f_wide_map, batch_indices, w_grid)  # (N, Gw*Gw, C_hr)
        w_map = w_samp.permute(0, 2, 1).reshape(N, self.cfg.highres_dim, Gw, Gw)
        w_enc = self.wide_stem(torch.cat([w_map, self.wide_coords.expand(N, -1, -1, -1).to(dtype=work_dtype)], dim=1))
        w_tokens = self.wide_proj(w_enc.flatten(2).transpose(1, 2)) + self.wide_pos_emb.to(dtype=work_dtype)

        roi_tokens = torch.cat([f_tokens, w_tokens], dim=1)  # (N, 164, D)
        roi_global = self.roi_global_proj(roi_tokens.mean(dim=1))
        return roi_tokens, roi_global

    def forward_velocity(
        self,
        x_t: torch.Tensor,            # (N, M, 4)
        t: torch.Tensor,              # (N,) in [0, 1]
        vlm_h: torch.Tensor,          # (N, D_vlm)
        cursors: torch.Tensor,        # (N, 2) in [0, 1]
        mod_probs: torch.Tensor,      # (N, 3)
        f_highres: torch.Tensor,      # (B, C_hr, Hf, Wf)
        batch_indices: torch.Tensor,  # (N,)
        roi_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        N, M, _ = x_t.shape
        work_dtype = self.point_in.weight.dtype
        x_t_w = x_t.to(dtype=work_dtype)
        cursors_w = cursors.to(dtype=work_dtype)
        f_hr_w = f_highres.to(dtype=work_dtype)

        if roi_cache is None:
            roi_tokens, roi_global = self._extract_dual_scale_tokens(f_hr_w, batch_indices, cursors_w)
        else:
            roi_tokens, roi_global = roi_cache

        # Global in-loop `grid_sample` right underneath every trajectory point anywhere on the full page!
        pt_grid = self._arcsinh_to_grid_coords(x_t[:, :, :2], cursors)
        pt_vis = self._sample_highres_features(f_hr_w, batch_indices, pt_grid)
        vis_gate = (t >= self.cfg.grid_sample_start_t).to(dtype=work_dtype).view(N, 1, 1)
        pt_vis = pt_vis * vis_gate

        c_fourier = _fourier_encode(cursors, num_freqs=6).to(dtype=work_dtype)
        cond = (
            self.time_emb(t)
            + self.vlm_proj(vlm_h.to(dtype=work_dtype))
            + self.cursor_mod_proj(torch.cat([cursors_w, c_fourier, mod_probs.to(dtype=work_dtype)], dim=-1))
            + roi_global
        )

        h = self.point_in(torch.cat([x_t_w, pt_vis], dim=-1)) + self.pos_emb[:, :M, :].to(dtype=work_dtype)
        for blk in self.blocks:
            h = blk(h, cond, roi_tokens)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.out_proj(h).float()

    def compute_loss(
        self,
        pen3d_gt: torch.Tensor,       # (N, M, 4) float32
        vlm_h: torch.Tensor,          # (N, D_vlm)
        cursors: torch.Tensor,        # (N, 2) in [0, 1]
        mod_probs: torch.Tensor,      # (N, 3)
        f_highres: torch.Tensor,      # (B, C_hr, Hf, Wf)
        batch_indices: torch.Tensor,  # (N,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Rectified Flow velocity MSE + adjacent-step tangent smoothness loss."""
        N = pen3d_gt.shape[0]
        device = pen3d_gt.device
        x1 = pen3d_gt.float()
        x0 = torch.randn_like(x1)

        t = torch.sigmoid(torch.randn((N,), device=device, dtype=torch.float32))
        t_view = t.view(N, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        v_pred = self.forward_velocity(x_t, t, vlm_h, cursors, mod_probs, f_highres, batch_indices)

        w = self.dim_weights.view(1, 1, self.point_dim)
        loss_vel = (((v_pred - v_target) ** 2) * w).mean()

        x1_hat = x_t + (1.0 - t_view) * v_pred

        # Adjacent-step tangent smoothness & crisp pen-lift transition consistency (weighted by t^2)
        dx_pred = x1_hat[:, 1:, :3] - x1_hat[:, :-1, :3]
        dx_gt = x1[:, 1:, :3] - x1[:, :-1, :3]
        tan_w = (t * t).view(N, 1, 1) * self.tan_weights.view(1, 1, 3)
        loss_tan = (((dx_pred - dx_gt) ** 2) * tan_w).mean()

        loss = loss_vel + 0.40 * loss_tan
        return loss, x1_hat, t

    @torch.no_grad()
    def sample(
        self,
        vlm_h: torch.Tensor,          # (N, D_vlm)
        cursors: torch.Tensor,        # (N, 2)
        mod_probs: torch.Tensor,      # (N, 3)
        f_highres: torch.Tensor,      # (B, C_hr, Hf, Wf)
        batch_indices: torch.Tensor,  # (N,)
        num_steps: int | None = None,
        seed: int | None = 42,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """Batched Rectified Flow Euler sampler -> `(N, M, 4)` crisp full-page 3D pen-tip trajectories."""
        N = vlm_h.shape[0]
        if N == 0:
            return torch.zeros((0, self.num_points, self.point_dim), device=vlm_h.device, dtype=torch.float32)

        steps = int(num_steps or self.cfg.num_infer_steps)
        device = vlm_h.device
        work_dtype = self.point_in.weight.dtype
        f_hr_w = f_highres.to(dtype=work_dtype)

        chunks_out: list[torch.Tensor] = []
        for s0 in range(0, N, chunk_size):
            s1 = min(N, s0 + chunk_size)
            n_c = s1 - s0
            gen = torch.Generator(device=device)
            if seed is not None:
                gen.manual_seed(seed + s0)
            x = torch.randn((n_c, self.num_points, self.point_dim), device=device, dtype=torch.float32, generator=gen)

            h_c = vlm_h[s0:s1]
            c_c = cursors[s0:s1]
            m_c = mod_probs[s0:s1]
            bi_c = batch_indices[s0:s1]

            # Precompute dual-scale Fovea+Wide 2D visual tokens ONCE outside the Euler loop!
            roi_cache = self._extract_dual_scale_tokens(f_hr_w, bi_c, c_c.to(dtype=work_dtype))

            dt = 1.0 / float(steps)
            for step_i in range(steps):
                t_val = torch.full((n_c,), step_i * dt, device=device, dtype=torch.float32)
                v = self.forward_velocity(x, t_val, h_c, c_c, m_c, f_highres, bi_c, roi_cache=roi_cache)
                x = x + dt * v

            x[:, :, 0:2] = torch.clamp(x[:, :, 0:2], -3.2, 3.2)
            x[:, :, 2] = torch.clamp(x[:, :, 2], -1.0, 1.0)
            x[:, :, 3] = torch.clamp(x[:, :, 3], 0.0, 1.0)
            chunks_out.append(x)

        return torch.cat(chunks_out, dim=0)
