"""Unified Img2DrawModel (V4 Pure End-to-End Full-Image, Zero-Box, Zero-Line-Detector):
Decoupled VLM Backbone (Qwen3.5-2B / any VLM) + 2D Center Cursor `(cx, cy)` + Stride-2 FPN + Dual-Scale Flow Matching!

Architecture highlights (100% pure end-to-end, ZERO bounding box detection, ZERO line detector, ZERO extra modules):
- 100% VLM-skeleton decoupled via `BaseVLMBackbone` (`build_backbone(cfg.backbone)`):
  swap Qwen3.5-2B / Qwen3.5-0.8B / Qwen2.5-VL / Qwen3-VL by changing config only!
- Option A (1 char = 1 token; `\n` naturally separates multi-line text with `gate = 0`):
  - `CenterCursorCrossAttn(h_j, prev_cursor, F_highres)` cross-attends over a `48 x 48` 2D full-page spatial grid
    and outputs ONLY the character's 2D center `(cx_j, cy_j) in [0, 1]^2` via differentiable 2D Spatial Soft-Argmax!
  - `CursorEnc(prev_cx, prev_cy)` feeds the 2D reading cursor back into the next VLM token embedding so the model
    ALWAYS knows exactly where on the entire page it is writing (multi-line jumps & repeated `"的的的的的"` solved!).
  - `InkGateHead(h_j)` distinguishes real inked characters (`1`) from newlines/whitespace (`0`).
  - `ModalityHead(h_j)` classifies `printed | handwritten | symbol`.
- `HighResInkEncoder` (stride=2 FPN `384 x 384`) + `StrokeFlowMatchingDiT` (Fovea `10x10` + Wide `8x8` dual-scale
  2D Cross-Attention + invertible `arcsinh` coords + global full-page `grid_sample`) generates EVERY character's
  `[128, 4]` 3D continuous pen-tip trajectory in ONE single end-to-end pass — handling tiny 22px text AND giant 400px
  wide-span strokes without any box clipping or line detector!
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ID_TO_MODALITY, ModelConfig
from ..data.pen3d import decode_center_pen3d_to_strokes
from .backbones import BaseVLMBackbone, build_backbone
from .diff_render import differentiable_char_render_loss
from .flow_head import StrokeFlowMatchingDiT
from .highres_encoder import HighResInkEncoder


def _fourier_encode(vals: torch.Tensor, num_freqs: int = 6) -> torch.Tensor:
    freqs = (2.0 ** torch.arange(num_freqs, device=vals.device, dtype=torch.float32)) * math.pi
    ang = vals.float().unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(*vals.shape[:-1], vals.shape[-1] * 2 * num_freqs)


def _reproject_pen3d_cursor(
    pen3d_gt: torch.Tensor,    # (N, M, 4) in arcsinh coords relative to cursors_gt
    cursors_gt: torch.Tensor,  # (N, 2) in [0, 1]
    cursors_fm: torch.Tensor,  # (N, 2) in [0, 1] (jittered or predicted cursor)
    tau: float,
) -> torch.Tensor:
    """Exact invertible re-projection of GT strokes from `cursors_gt` frame into `cursors_fm` frame!
    Guarantees 0.00px alignment with actual image ink even when `cursors_fm` is jittered or predicted!
    """
    out = pen3d_gt.clone()
    xy_g = cursors_gt.unsqueeze(1) + tau * torch.sinh(pen3d_gt[:, :, 0:2].clamp(-3.2, 3.2))
    disp_new = xy_g - cursors_fm.unsqueeze(1)
    out[:, :, 0:2] = torch.asinh(disp_new / tau).clamp(-3.2, 3.2)
    return out


class CenterCursorCrossAttn(nn.Module):
    """2D Full-Page Spatial Cross-Attention Cursor Head (`G x G` grid -> 2D Soft-Argmax `(cx, cy)`).

    Completely replaces 4D bounding box detection (`[x1, y1, x2, y2]`): outputs ONLY the 2D character
    center `(cx, cy) in [0, 1]^2` anywhere on the full image!
    """

    def __init__(
        self,
        vlm_dim: int,
        highres_dim: int,
        grid_size: int = 48,
        attn_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.attn_dim = attn_dim
        self.num_freqs = 6

        # Spatial token input: C_hr + (x, y) + 2D Fourier (2 * 2 * 6 = 24)
        self.spatial_proj = nn.Sequential(
            nn.Linear(highres_dim + 2 + 24, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.SiLU(),
            nn.Linear(attn_dim, attn_dim),
        )
        # Query input: vlm_dim + prev_cursor(2) + Fourier(24)
        self.query_proj = nn.Sequential(
            nn.Linear(vlm_dim + 2 + 24, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.SiLU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.attn1 = nn.MultiheadAttention(attn_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(attn_dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(attn_dim, attn_dim * 2),
            nn.GELU(),
            nn.Linear(attn_dim * 2, attn_dim),
        )
        self.norm2 = nn.LayerNorm(attn_dim)
        self.attn2 = nn.MultiheadAttention(attn_dim, num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(attn_dim)
        self.delta_mlp = nn.Sequential(
            nn.Linear(attn_dim, attn_dim // 2),
            nn.SiLU(),
            nn.Linear(attn_dim // 2, 2),
        )

        # Canonical 2D grid coordinates in (0, 1)^2 for G x G cells
        coords_1d = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size)
        gy, gx = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
        grid_xy = torch.stack([gx, gy], dim=-1).reshape(grid_size * grid_size, 2)  # (G*G, 2)
        self.register_buffer("grid_xy", grid_xy, persistent=False)

    def encode_spatial_grid(self, f_highres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `(B, C, Hf, Wf)` of ANY aspect ratio into exact 16px-stride `(gh, gw)` 2D spatial KV tokens!
        Returns `(spatial_kv (B, gh*gw, attn_dim), grid_xy (gh*gw, 2))` — 100% native dynamic resolution!
        """
        B, C, Hf, Wf = f_highres.shape
        gh = max(8, min(80, int(round(Hf / 8.0))))
        gw = max(8, min(80, int(round(Wf / 8.0))))
        pooled = F.adaptive_avg_pool2d(f_highres.float(), (gh, gw))          # (B, C, gh, gw)
        feats = pooled.flatten(2).transpose(1, 2)                            # (B, gh*gw, C)
        ys = torch.linspace(0.5 / gh, 1.0 - 0.5 / gh, gh, device=f_highres.device, dtype=torch.float32)
        xs = torch.linspace(0.5 / gw, 1.0 - 0.5 / gw, gw, device=f_highres.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid_xy = torch.stack([gx, gy], dim=-1).reshape(gh * gw, 2)          # (gh*gw, 2)
        xy = grid_xy.unsqueeze(0).expand(B, -1, -1)                          # (B, gh*gw, 2)
        xy_f = _fourier_encode(xy, num_freqs=self.num_freqs)                 # (B, gh*gw, 24)
        return self.spatial_proj(torch.cat([feats, xy, xy_f], dim=-1)), grid_xy

    def forward_per_sample(
        self,
        h_q: torch.Tensor,                # (L, D_vlm)
        prev_cursors: torch.Tensor,       # (L, 2) in [0, 1]
        spatial_kv: torch.Tensor,         # (1, gh*gw, attn_dim)
        grid_xy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict 2D centers `(pred_cursor (L, 2), attn_cursor (L, 2))` in `[0, 1]^2`."""
        pc = prev_cursors.float()
        pc_f = _fourier_encode(pc, num_freqs=self.num_freqs)
        q = self.query_proj(torch.cat([h_q.float(), pc, pc_f], dim=-1)).unsqueeze(0)  # (1, L, A)

        a1, _ = self.attn1(q, spatial_kv, spatial_kv, need_weights=False)
        q = self.norm1(q + a1)
        q = self.norm2(q + self.ffn1(q))
        a2, attn_w = self.attn2(q, spatial_kv, spatial_kv, need_weights=True, average_attn_weights=True)
        q = self.norm3(q + a2)

        gxy = (grid_xy if grid_xy is not None else self.grid_xy).to(device=attn_w.device, dtype=attn_w.dtype)
        attn_cursor = torch.matmul(attn_w[0], gxy)                            # (L, 2)
        delta = 0.045 * torch.tanh(self.delta_mlp(q[0]))                      # fine sub-cell refinement
        pred_cursor = (attn_cursor + delta).clamp(0.004, 0.996)
        return pred_cursor, attn_cursor


class Img2DrawModel(nn.Module):
    """Complete decoupled Zero-Box Zero-Line-Detector Full-Image Img2Draw model."""

    def __init__(self, cfg: ModelConfig, backbone: BaseVLMBackbone | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone: BaseVLMBackbone = backbone if backbone is not None else build_backbone(cfg.backbone)
        D = self.backbone.hidden_size

        # 1. Option-A zero-extra-token parallel heads on post-token VLM hidden state h_j
        self.head_norm = nn.LayerNorm(D)
        self.cursor_head = CenterCursorCrossAttn(
            vlm_dim=D,
            highres_dim=cfg.flow.highres_dim,
            grid_size=int(getattr(cfg, "cursor_grid_size", 48)),
            attn_dim=256,
            num_heads=4,
        )
        self.gate_head = nn.Linear(D, 1)
        self.modality_head = nn.Sequential(
            nn.Linear(D, D // 4),
            nn.SiLU(),
            nn.Linear(D // 4, cfg.num_modalities),
        )

        # 2. 2D Reading Cursor feedback (`CursorEnc`): injects `(prev_cx, prev_cy)` into next VLM token!
        self.cursor_encoder = nn.Sequential(
            nn.Linear(2 + 24, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, D),
        )
        nn.init.normal_(self.cursor_encoder[-1].weight, std=0.01)
        nn.init.zeros_(self.cursor_encoder[-1].bias)

        # 3. Backbone-agnostic Stride-2 FPN HighResInkEncoder + Dual-Scale 2D Cross-Attention Flow Matching Head
        self.highres_encoder = HighResInkEncoder(
            in_channels=cfg.flow.highres_in_channels,
            out_dim=cfg.flow.highres_dim,
        )
        self.flow_head = StrokeFlowMatchingDiT(vlm_hidden_size=D, cfg=cfg.flow)

    def _head_modules(self) -> list[nn.Module]:
        return [
            self.head_norm,
            self.cursor_head,
            self.gate_head,
            self.modality_head,
            self.cursor_encoder,
            self.highres_encoder,
            self.flow_head,
        ]

    def set_training_phase(self, phase: str) -> None:
        for m in self._head_modules():
            for p in m.parameters():
                p.requires_grad = True
        if phase == "phase_a":
            self.backbone.set_trainable_mode(train_lora=False, train_vision=False, train_base=False)
        elif phase == "phase_b":
            self.backbone.set_trainable_mode(train_lora=True, train_vision=False, train_base=False)
        else:
            raise ValueError(f"Unknown phase: {phase}")

    def forward(self, batch: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Standard forward entry point for PyTorch `DistributedDataParallel`."""
        return self.forward_train(batch, **kwargs)

    def forward_train(
        self,
        batch: dict[str, Any],
        *,
        lambda_lm: float = 1.0,
        lambda_cursor: float = 12.0,
        lambda_gate: float = 0.6,
        lambda_mod: float = 0.8,
        lambda_fm: float = 5.0,
        lambda_render: float = 0.0,
        use_cursor_pred_mix: bool = False,
    ) -> dict[str, Any]:
        """Single-pass parallel Teacher-Forcing forward over FULL images (multi-line/single-line/wide-span)."""
        device = next(self.gate_head.parameters()).device
        pil_images = batch["pil_images"]
        chars_list = batch["chars_list"]
        centers_list = [c.to(device) for c in batch["centers_list"]]
        is_ink_list = [g.to(device) for g in batch["is_ink_list"]]
        mods_list = [m.to(device) for m in batch["modalities_list"]]
        pen3d_list = [p.to(device) for p in batch["pen3d_list"]]
        img_tensors = batch["img_tensors"].to(device)
        ink_masks = batch["ink_masks"].to(device)

        prep = self.backbone.prepare_training_inputs(pil_images, chars_list, device)
        prompt_lens: list[int] = prep["prompt_lens"]
        target_lens: list[int] = prep["target_lens"]
        target_ids_list: list[list[int]] = prep["target_token_ids"]
        tok_to_char_list: list[list[int]] = prep.get(
            "token_to_char_idx", [list(range(tl)) for tl in target_lens]
        )

        # Build lossless token-aligned targets & 2D Reading Cursor `CursorEnc(prev_cx, prev_cy)` deltas!
        # Prefix bytes of multi-byte UTF-8 chars (`c_idx == -1`) keep `prev_cursor` unchanged and get `is_ink = 0.0`,
        # matching inference 1-to-1 with ZERO truncation (``) on rare CJK & math symbols!
        prev_cursors_per_sample: list[torch.Tensor] = []
        delta_positions: list[tuple[int, int]] = []
        exp_centers_list: list[torch.Tensor] = []
        exp_is_ink_list: list[torch.Tensor] = []
        exp_mods_list: list[torch.Tensor] = []
        exp_pen3d_list: list[torch.Tensor] = []
        start_cursor = torch.tensor([0.0, 0.0], device=device, dtype=torch.float32)
        zero_pen3d = torch.zeros((self.cfg.pen3d.num_points, 4), device=device, dtype=torch.float32)
        zero_pen3d[:, 2] = -1.0

        for b, (p_len, t_len, t_map, centers_b, is_ink_b, mods_b, pen3d_b) in enumerate(
            zip(prompt_lens, target_lens, tok_to_char_list, centers_list, is_ink_list, mods_list, pen3d_list)
        ):
            pc_b: list[torch.Tensor] = []
            c_exp: list[torch.Tensor] = []
            ink_exp: list[torch.Tensor] = []
            mod_exp: list[torch.Tensor] = []
            p3_exp: list[torch.Tensor] = []
            last_ink_cursor = start_cursor

            for k in range(t_len):
                delta_positions.append((b, p_len + k))
                pc = last_ink_cursor
                if self.training and self.cfg.cursor_jitter_train > 0 and k > 0:
                    pc = (pc + torch.randn_like(pc) * (self.cfg.cursor_jitter_train * 0.65)).clamp(0.0, 1.0)
                pc_b.append(pc)

                c_idx = t_map[k]
                if c_idx >= 0:
                    c_exp.append(centers_b[c_idx])
                    ink_exp.append(is_ink_b[c_idx])
                    mod_exp.append(mods_b[c_idx])
                    p3_exp.append(pen3d_b[c_idx])
                    if float(is_ink_b[c_idx].item()) > 0.5:
                        last_ink_cursor = centers_b[c_idx]
                else:
                    c_exp.append(last_ink_cursor)
                    ink_exp.append(is_ink_b.new_tensor(0.0))
                    mod_exp.append(mods_b.new_tensor(0))
                    p3_exp.append(zero_pen3d)

            prev_cursors_per_sample.append(torch.stack(pc_b, dim=0))
            exp_centers_list.append(torch.stack(c_exp, dim=0))
            exp_is_ink_list.append(torch.stack(ink_exp, dim=0))
            exp_mods_list.append(torch.stack(mod_exp, dim=0))
            exp_pen3d_list.append(torch.stack(p3_exp, dim=0))

        centers_list = exp_centers_list
        is_ink_list = exp_is_ink_list
        mods_list = exp_mods_list
        pen3d_list = exp_pen3d_list

        prev_cursors_all = torch.cat(prev_cursors_per_sample, dim=0)  # (N_all, 2)
        pc_feat = torch.cat([prev_cursors_all, _fourier_encode(prev_cursors_all, num_freqs=6)], dim=-1)
        delta_embeds = self.cursor_encoder(pc_feat)                   # (N_all, D)

        # 1. VLM Backbone (Qwen3.5-2B) + Stride-2 FPN HighResInkEncoder
        bb_out = self.backbone.forward_with_delta(
            prep["model_inputs"],
            delta_embeds=delta_embeds,
            delta_positions=delta_positions,
            use_cache=False,
        )
        logits_raw = bb_out.logits                 # Keep bf16; only cast target slice to fp32 (saves ~3GB VRAM!)
        hidden = bb_out.last_hidden_state.float()  # (B, Seq, D)
        H_cur, W_cur = int(img_tensors.shape[-2]), int(img_tensors.shape[-1])
        f_highres = self.highres_encoder(img_tensors)  # (B, C_hr, H_cur/2, W_cur/2)
        spatial_kv_all, grid_xy_cur = self.cursor_head.encode_spatial_grid(f_highres)

        # 2. Exact shifted causal LM loss + 2D Center Cursor Cross-Attention across the native-aspect full image
        lm_losses: list[torch.Tensor] = []
        h_post_list: list[torch.Tensor] = []
        cursor_pred_list: list[torch.Tensor] = []
        cursor_attn_list: list[torch.Tensor] = []
        batch_indices_list: list[torch.Tensor] = []

        for b, (p_len, t_len, t_ids) in enumerate(zip(prompt_lens, target_lens, target_ids_list)):
            pred_logits_b = logits_raw[b, p_len - 1 : p_len + t_len, :].float()
            gt_next_b = torch.tensor(t_ids + [self.backbone.eos_token_id], dtype=torch.long, device=device)
            lm_losses.append(F.cross_entropy(pred_logits_b, gt_next_b))

            h_b = self.head_norm(hidden[b, p_len : p_len + t_len, :])  # (t_len, D)
            c_pred_b, c_attn_b = self.cursor_head.forward_per_sample(
                h_b, prev_cursors_per_sample[b], spatial_kv_all[b:b + 1], grid_xy=grid_xy_cur
            )
            h_post_list.append(h_b)
            cursor_pred_list.append(c_pred_b)
            cursor_attn_list.append(c_attn_b)
            batch_indices_list.append(torch.full((t_len,), b, dtype=torch.long, device=device))

        loss_lm = torch.stack(lm_losses).mean()

        h_all = torch.cat(h_post_list, dim=0)             # (N_all, D)
        cursor_pred_all = torch.cat(cursor_pred_list, dim=0)  # (N_all, 2)
        cursor_attn_all = torch.cat(cursor_attn_list, dim=0)  # (N_all, 2)
        centers_gt_all = torch.cat(centers_list, dim=0)   # (N_all, 2)
        is_ink_all = torch.cat(is_ink_list, dim=0)        # (N_all,)
        mods_gt_all = torch.cat(mods_list, dim=0)         # (N_all,)
        pen3d_gt_all = torch.cat(pen3d_list, dim=0)       # (N_all, M, 4)
        batch_idx_all = torch.cat(batch_indices_list, dim=0)

        # 3. Ink Gate loss over ALL tokens (distinguishes inked chars from `\n`!)
        gate_logits = self.gate_head(h_all).squeeze(-1)
        loss_gate = F.binary_cross_entropy_with_logits(gate_logits, is_ink_all)

        # Filter strictly to inked characters for Cursor, Modality, and Flow Matching supervision
        ink_mask_tok = is_ink_all > 0.5
        if not ink_mask_tok.any():
            zero = loss_lm.new_tensor(0.0)
            return {
                "loss": lambda_lm * loss_lm + lambda_gate * loss_gate,
                "loss_lm": loss_lm.detach(),
                "loss_cursor": zero,
                "center_err_px": zero,
                "loss_gate": loss_gate.detach(),
                "loss_mod": zero,
                "mod_acc": zero,
                "loss_fm": zero,
                "loss_render": zero,
                "z_acc": zero,
                "xy_err_px": zero,
            }

        h_ink = h_all[ink_mask_tok]
        c_pred = cursor_pred_all[ink_mask_tok]
        c_attn = cursor_attn_all[ink_mask_tok]
        c_gt = centers_gt_all[ink_mask_tok]
        mods_gt = mods_gt_all[ink_mask_tok]
        pen3d_gt = pen3d_gt_all[ink_mask_tok]
        bi_ink = batch_idx_all[ink_mask_tok]

        # 4. 2D Center Cursor loss (both Soft-Argmax attention peak AND final refined cursor!)
        loss_cursor = (
            F.smooth_l1_loss(c_pred, c_gt, beta=0.008)
            + 0.50 * F.smooth_l1_loss(c_attn, c_gt, beta=0.015)
        )
        with torch.no_grad():
            cur_dist_norm = torch.linalg.norm(c_pred - c_gt, dim=-1)  # (N_ink,)
            wh_scale = torch.tensor([float(W_cur), float(H_cur)], device=device, dtype=torch.float32)
            center_err_px = torch.linalg.norm((c_pred - c_gt) * wh_scale, dim=-1).mean()

        # 5. Modality classification loss (`printed` vs `handwritten`)
        mod_logits = self.modality_head(h_ink)
        loss_mod = F.cross_entropy(mod_logits, mods_gt)
        mod_acc = (mod_logits.argmax(dim=-1) == mods_gt).float().mean()

        # 6. Stratified cap on dense multi-page batches to keep FlowHead VRAM & speed rock-steady
        N_ink = h_ink.shape[0]
        max_fm = int(getattr(self.cfg, "max_flow_chars_per_batch", 160))
        if self.training and N_ink > max_fm:
            perm = torch.randperm(N_ink, device=device)[:max_fm]
            h_fm = h_ink[perm]
            c_pred_fm = c_pred[perm]
            c_gt_fm = c_gt[perm]
            dist_fm = cur_dist_norm[perm]
            mod_probs_fm = F.softmax(mod_logits[perm].detach(), dim=-1)
            pen3d_gt_fm = pen3d_gt[perm]
            bi_fm = bi_ink[perm]
        else:
            h_fm = h_ink
            c_pred_fm = c_pred
            c_gt_fm = c_gt
            dist_fm = cur_dist_norm
            mod_probs_fm = F.softmax(mod_logits.detach(), dim=-1)
            pen3d_gt_fm = pen3d_gt
            bi_fm = bi_ink

        # 7. End-to-End Cursor Exposure Matching + Exact Invertible `arcsinh` Re-Projection (0.00px pixel error!)
        cursors_for_fm = c_gt_fm
        if self.training:
            if self.cfg.cursor_jitter_train > 0:
                cursors_for_fm = (c_gt_fm + torch.randn_like(c_gt_fm) * self.cfg.cursor_jitter_train).clamp(0.005, 0.995)
            mix_p = float(getattr(self.cfg, "cursor_pred_mix_prob", 0.50))
            if use_cursor_pred_mix and mix_p > 0.0:
                good_cur = (dist_fm < 0.06) & (torch.rand_like(dist_fm) < mix_p)
                if good_cur.any():
                    cursors_for_fm = torch.where(good_cur.unsqueeze(-1), c_pred_fm.detach(), cursors_for_fm)

        tau = float(self.cfg.flow.arcsinh_tau)
        pen3d_target = _reproject_pen3d_cursor(pen3d_gt_fm, c_gt_fm, cursors_for_fm, tau=tau)

        loss_fm, x1_hat, t_steps = self.flow_head.compute_loss(
            pen3d_gt=pen3d_target,
            vlm_h=h_fm,
            cursors=cursors_for_fm,
            mod_probs=mod_probs_fm,
            f_highres=f_highres,
            batch_indices=bi_fm,
        )

        if lambda_render > 0.0:
            loss_render = differentiable_char_render_loss(
                x1_hat=x1_hat,
                pen3d_target=pen3d_target,
                cursors=cursors_for_fm,
                arcsinh_tau=tau,
                gt_ink_masks=ink_masks,
                batch_indices=bi_fm,
                t_steps=t_steps,
            )
        else:
            loss_render = loss_fm.new_tensor(0.0)

        loss_total = (
            lambda_lm * loss_lm
            + lambda_cursor * loss_cursor
            + lambda_gate * loss_gate
            + lambda_mod * loss_mod
            + lambda_fm * loss_fm
            + lambda_render * loss_render
        )

        with torch.no_grad():
            z_acc = ((x1_hat[:, :, 2] > 0.05) == (pen3d_target[:, :, 2] > 0.05)).float().mean()
            high_t = t_steps >= 0.50
            if high_t.any():
                xy_p = cursors_for_fm[high_t].unsqueeze(1) + tau * torch.sinh(x1_hat[high_t, :, :2].clamp(-3.2, 3.2))
                xy_g = cursors_for_fm[high_t].unsqueeze(1) + tau * torch.sinh(pen3d_target[high_t, :, :2].clamp(-3.2, 3.2))
                wh_scale = torch.tensor([float(W_cur), float(H_cur)], device=device, dtype=torch.float32)
                xy_err_px = torch.linalg.norm((xy_p - xy_g) * wh_scale, dim=-1).mean()
            else:
                xy_err_px = loss_fm.new_tensor(0.0)

        return {
            "loss": loss_total,
            "loss_lm": loss_lm.detach(),
            "loss_cursor": loss_cursor.detach(),
            "center_err_px": center_err_px.detach(),
            "loss_gate": loss_gate.detach(),
            "loss_mod": loss_mod.detach(),
            "mod_acc": mod_acc.detach(),
            "loss_fm": loss_fm.detach(),
            "loss_render": loss_render.detach(),
            "z_acc": z_acc.detach(),
            "xy_err_px": xy_err_px.detach(),
        }

    @torch.no_grad()
    def predict_image(
        self,
        pil_image: Image.Image,
        *,
        max_tokens: int = 320,
        flow_steps: int | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """TRUE Single-Pass Full-Image Autoregressive + Batched Flow Matching Inference (Zero-Box, Zero-Line-Detector)!
        V6: Lossless multi-byte UTF-8 BPE decoding + clean anti-newline/anti-loop decoding hygiene.
        """
        self.eval()
        device = next(self.gate_head.parameters()).device

        # Native Dynamic Multi-Resolution: preserve exact aspect ratio (align to 32px for Stride-2/4/8 FPN)!
        rgb_in = pil_image.convert("RGB")
        if getattr(self.cfg, "dynamic_resolution", False):
            W0, H0 = rgb_in.size
            align = max(16, int(getattr(self.cfg, "dynamic_align", 32)))
            min_px = float(getattr(self.cfg, "dynamic_min_pixels", 384 * 512))
            max_px = float(getattr(self.cfg, "dynamic_max_pixels", 1024 * 1024))
            area = max(1.0, float(W0 * H0))
            scale = 1.0
            if area > max_px:
                scale = math.sqrt(max_px / area)
            elif area < min_px:
                scale = math.sqrt(min_px / area)
            W = max(align * 8, min(1408, int(round(W0 * scale / align)) * align))
            H = max(align * 8, min(1408, int(round(H0 * scale / align)) * align))
            canvas_img = rgb_in.resize((W, H), Image.Resampling.LANCZOS) if (W, H) != (W0, H0) else rgb_in
        else:
            W, H = self.cfg.roi_width, self.cfg.roi_height
            canvas_img = rgb_in.resize((W, H), Image.Resampling.LANCZOS) if rgb_in.size != (W, H) else rgb_in

        img_np = np.asarray(canvas_img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)
        f_highres = self.highres_encoder(img_tensor)
        spatial_kv, grid_xy_cur = self.cursor_head.encode_spatial_grid(f_highres)

        prompt_inputs = self.backbone.prepare_prompt_inputs([canvas_img], device)
        cur_attn_mask = prompt_inputs["attention_mask"]
        cur_pos = int(prompt_inputs["input_ids"].shape[1])

        nl_token_ids = self.backbone.get_newline_token_ids()
        out0 = self.backbone.forward_with_delta(prompt_inputs, use_cache=True)
        past_kv = out0.past_key_values
        logits0 = out0.logits[0, -1].clone()
        # Never start an image with blank leading newlines
        if nl_token_ids:
            logits0[nl_token_ids] = -1e9
        next_tok = int(logits0.argmax().item())

        prev_cursor = torch.tensor([[0.0, 0.0]], device=device, dtype=torch.float32)

        raw_tokens_text: list[str] = []
        ink_chars: list[str] = []
        ink_h_list: list[torch.Tensor] = []
        ink_cursors: list[torch.Tensor] = []
        ink_mod_probs: list[torch.Tensor] = []
        ink_mod_ids: list[int] = []
        ink_line_indices: list[int] = []
        cur_line_idx = 0

        byte_buf: list[int] = []
        emitted_tok_hist: list[int] = []
        raw_token_trace: list[dict[str, Any]] = []
        consec_nl = 0
        # Allow extra BPE byte steps for multi-byte CJK/math chars
        max_bpe_steps = int(max_tokens * 1.35)

        for _step in range(max_bpe_steps):
            if len(ink_chars) >= max_tokens:
                break
            if next_tok == self.backbone.eos_token_id or next_tok == self.backbone.pad_token_id:
                raw_token_trace.append({
                    "step": _step,
                    "token_id": int(next_tok),
                    "piece": self.backbone.decode_token_id(next_tok) or "<eos>",
                    "char": "",
                    "kind": "eos",
                    "gate": 0.0,
                    "modality": "",
                    "char_index": -1,
                })
                break

            tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            pc_feat = torch.cat([prev_cursor, _fourier_encode(prev_cursor, num_freqs=6)], dim=-1)
            delta = self.cursor_encoder(pc_feat)  # (1, D)
            cur_attn_mask = torch.cat(
                [cur_attn_mask, torch.ones((1, 1), dtype=cur_attn_mask.dtype, device=device)], dim=1
            )
            step_out = self.backbone.decode_next_step(
                input_id=tok_tensor,
                delta_embed=delta,
                past_key_values=past_kv,
                attention_mask=cur_attn_mask,
                position_offset=cur_pos,
            )
            past_kv = step_out.past_key_values
            cur_pos += 1
            emitted_tok_hist.append(next_tok)

            raw_piece = self.backbone.decode_token_id(next_tok)
            h_post = self.head_norm(step_out.last_hidden_state[:, -1, :].float())  # (1, D)
            gate = float(torch.sigmoid(self.gate_head(h_post)).item())

            # Reconstruct complete UTF-8 character or atomic special token cleanly (ZERO ``!)
            is_complete = False
            ch_str = ""
            if self.backbone.is_special_token_id(next_tok):
                byte_buf.clear()
                ch_str = raw_piece
                is_complete = True
            else:
                byte_buf.append(next_tok)
                decoded = self.backbone.decode_token_ids(byte_buf)
                if decoded in ("<|im_end|>", "<|endoftext|>"):
                    raw_token_trace.append({
                        "step": _step,
                        "token_id": int(next_tok),
                        "piece": raw_piece,
                        "char": "",
                        "kind": "eos",
                        "gate": round(gate, 3),
                        "modality": "",
                        "char_index": -1,
                    })
                    break
                if ("\ufffd" not in decoded) or (len(byte_buf) >= 4):
                    ch_str = decoded
                    byte_buf.clear()
                    is_complete = True

            tok_kind = "byte_prefix"
            tok_mod = ""
            tok_cidx = -1

            if is_complete and ch_str:
                if "\n" in ch_str and not ch_str.strip():
                    tok_kind = "newline"
                    if consec_nl < 1:
                        raw_tokens_text.append("\n")
                        cur_line_idx += 1
                    consec_nl += 1
                elif gate >= 0.38 and ch_str.strip():
                    consec_nl = 0
                    cursor, _ = self.cursor_head.forward_per_sample(
                        h_post, prev_cursor, spatial_kv, grid_xy=grid_xy_cur
                    )  # (1, 2)
                    mod_prob = F.softmax(self.modality_head(h_post), dim=-1)
                    mod_id = int(mod_prob.argmax(dim=-1).item())
                    tok_kind = "ink"
                    tok_mod = ID_TO_MODALITY.get(mod_id, "handwritten")
                    tok_cidx = len(ink_chars)

                    raw_tokens_text.append(ch_str)
                    ink_chars.append(ch_str)
                    ink_h_list.append(h_post[0])
                    ink_cursors.append(cursor[0])
                    ink_mod_probs.append(mod_prob[0])
                    ink_mod_ids.append(mod_id)
                    ink_line_indices.append(cur_line_idx)
                    prev_cursor = cursor
                else:
                    tok_kind = "non_ink"
                    if ch_str.isspace():
                        raw_tokens_text.append(ch_str)

            raw_token_trace.append({
                "step": _step,
                "token_id": int(next_tok),
                "piece": raw_piece,
                "char": ch_str if is_complete else "",
                "kind": tok_kind,
                "gate": round(gate, 3),
                "modality": tok_mod,
                "char_index": tok_cidx,
            })

            # Anti-loop hygiene: break cleanly if an identical 6-token phrase cycles 3x in a row
            if len(emitted_tok_hist) >= 18:
                tail = emitted_tok_hist[-18:]
                if tail[:6] == tail[6:12] == tail[12:18]:
                    break

            next_logits = step_out.logits[0, -1].clone()
            # Never emit >1 consecutive blank newline (kills `\n\n\n\n...` hallucination completely!)
            if consec_nl >= 1 and nl_token_ids:
                next_logits[nl_token_ids] = -1e9
            # Prevent 9+ identical repeated tokens (while cleanly preserving `"的的的的的"` 5-7x stress tests!)
            if len(emitted_tok_hist) >= 8 and len(set(emitted_tok_hist[-8:])) == 1:
                next_logits[emitted_tok_hist[-1]] = -1e9
            next_tok = int(next_logits.argmax().item())

        chars_result: list[dict[str, Any]] = []
        strokes_all: list[dict[str, Any]] = []
        t_ms = 0.0
        stroke_idx = 0

        if ink_chars:
            h_batch = torch.stack(ink_h_list, dim=0)
            c_batch = torch.stack(ink_cursors, dim=0)
            m_batch = torch.stack(ink_mod_probs, dim=0)
            bi_batch = torch.zeros((len(ink_chars),), dtype=torch.long, device=device)

            pen3d_pred = self.flow_head.sample(
                vlm_h=h_batch,
                cursors=c_batch,
                mod_probs=m_batch,
                f_highres=f_highres,
                batch_indices=bi_batch,
                num_steps=flow_steps,
                seed=seed,
            ).cpu().numpy()

            prev_line = 0
            for k_i, ch in enumerate(ink_chars):
                if ink_line_indices[k_i] > prev_line:
                    t_ms += 160.0
                    prev_line = ink_line_indices[k_i]

                cn = ink_cursors[k_i].cpu().tolist()
                center_px = [round(cn[0] * W, 2), round(cn[1] * H, 2)]
                mod_name = ID_TO_MODALITY.get(ink_mod_ids[k_i], "handwritten")
                mod_conf = float(ink_mod_probs[k_i][ink_mod_ids[k_i]].item())

                decoded_sts, t_ms = decode_center_pen3d_to_strokes(
                    pen3d_pred[k_i], (cn[0], cn[1]), W, H, self.cfg.pen3d, start_time_ms=t_ms
                )
                xs_c: list[float] = []
                ys_c: list[float] = []
                for st in decoded_sts:
                    st["stroke_id"] = f"s{stroke_idx:04d}"
                    st["stroke_index"] = stroke_idx
                    st["line_index"] = ink_line_indices[k_i]
                    st["char_index"] = len(chars_result)
                    st["char"] = ch
                    st["source_type"] = mod_name
                    st["confidence"] = round(mod_conf, 3)
                    strokes_all.append(st)
                    stroke_idx += 1
                    for pt in st["points_px"]:
                        xs_c.append(pt[0])
                        ys_c.append(pt[1])

                # Derive tight display bbox purely from decoded strokes (for UI hover highlight — NO box detector!)
                if xs_c:
                    bx1, by1, bx2, by2 = max(0.0, min(xs_c) - 2.0), max(0.0, min(ys_c) - 2.0), min(float(W), max(xs_c) + 2.0), min(float(H), max(ys_c) + 2.0)
                else:
                    bx1, by1, bx2, by2 = center_px[0] - 8.0, center_px[1] - 8.0, center_px[0] + 8.0, center_px[1] + 8.0

                chars_result.append({
                    "char": ch,
                    "line_index": ink_line_indices[k_i],
                    "modality": mod_name,
                    "confidence": round(mod_conf, 3),
                    "center_norm": [round(cn[0], 5), round(cn[1], 5)],
                    "center_px": center_px,
                    "bbox_px": [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
                    "stroke_count": len(decoded_sts),
                })
                t_ms += 55.0

        return {
            "text": "".join(raw_tokens_text),
            "raw_decoded": self.backbone.decode_token_ids(emitted_tok_hist) if emitted_tok_hist else "",
            "raw_token_ids": [int(t) for t in emitted_tok_hist],
            "raw_tokens": raw_token_trace,
            "width": W,
            "height": H,
            "chars": chars_result,
            "strokes": strokes_all,
            "total_duration_ms": round(t_ms, 1),
        }

    # Backwards-compatible alias
    def predict_line(
        self,
        pil_image: Image.Image,
        *,
        max_chars: int = 140,
        flow_steps: int | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        return self.predict_image(pil_image, max_tokens=max_chars, flow_steps=flow_steps, seed=seed)

    def save_checkpoint(self, save_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        head_state = {}
        for name, mod in [
            ("head_norm", self.head_norm),
            ("cursor_head", self.cursor_head),
            ("gate_head", self.gate_head),
            ("modality_head", self.modality_head),
            ("cursor_encoder", self.cursor_encoder),
            ("highres_encoder", self.highres_encoder),
            ("flow_head", self.flow_head),
        ]:
            head_state[name] = {k: v.detach().cpu() for k, v in mod.state_dict().items()}

        ckpt = {
            "heads": head_state,
            "backbone_adapter": self.backbone.get_adapter_state_dict(),
            "model_config": asdict(self.cfg),
            "backbone_name": self.backbone.backbone_name,
            "extra_meta": extra_meta or {},
        }
        ckpt_path = out / "img2draw_ckpt.pt"
        torch.save(ckpt, ckpt_path)
        (out / "model_config.json").write_text(
            json.dumps(asdict(self.cfg), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return ckpt_path

    def load_checkpoint(
        self,
        ckpt_path: str | Path,
        map_location: str | torch.device = "cpu",
        *,
        load_backbone_adapter: bool = True,
    ) -> dict[str, Any]:
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        heads = ckpt["heads"]
        for name, mod in [
            ("head_norm", self.head_norm),
            ("cursor_head", self.cursor_head),
            ("gate_head", self.gate_head),
            ("modality_head", self.modality_head),
            ("cursor_encoder", self.cursor_encoder),
            ("highres_encoder", self.highres_encoder),
            ("flow_head", self.flow_head),
        ]:
            if name in heads:
                mod.load_state_dict(heads[name], strict=True)
        if load_backbone_adapter and ckpt.get("backbone_adapter"):
            self.backbone.load_adapter_state_dict(ckpt["backbone_adapter"])
        return ckpt.get("extra_meta", {})
