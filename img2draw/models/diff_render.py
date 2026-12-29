"""Zero-Box Differentiable PyTorch Capsule-SDF Stroke Rasterizer (matching auto-draw's brush.py).

Inverts center-relative `arcsinh` coordinates back into global image `[0, 1]^2` space, derives a tight
local evaluation crop purely from the ground-truth trajectory's own extent (ZERO bbox detector!),
and backpropagates direct 2D pixel ink alignment loss (Soft-Dice + L1) straight into Flow Matching!
Works uniformly from tiny 22px exam characters up to 400px giant/wide-span strokes!
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def differentiable_char_render_loss(
    x1_hat: torch.Tensor,          # (N, M, 4) denoised arcsinh pen3d predictions
    pen3d_target: torch.Tensor,    # (N, M, 4) target arcsinh pen3d (used ONLY to bound evaluation patch!)
    cursors: torch.Tensor,         # (N, 2) in [0, 1]
    arcsinh_tau: float,
    gt_ink_masks: torch.Tensor,    # (B, H, W) in [0, 1]
    batch_indices: torch.Tensor,   # (N,)
    t_steps: torch.Tensor,         # (N,) only supervise mid/high-t clean steps
    crop_size: int = 32,
    t_min: float = 0.50,
    max_chars_per_step: int = 48,
) -> torch.Tensor:
    """Render each character's predicted pen-down segments into an adaptive `crop_size x crop_size` local patch
    and compute differentiable Soft-Dice + L1 loss against the cropped ground-truth ink mask!
    """
    mask_t = t_steps >= t_min
    if not torch.any(mask_t):
        return x1_hat.new_tensor(0.0)

    sel = torch.nonzero(mask_t, as_tuple=False).squeeze(-1)[:max_chars_per_step]
    pred = x1_hat[sel]          # (K, M, 4)
    gt = pen3d_target[sel]      # (K, M, 4)
    cur = cursors[sel]          # (K, 2)
    b_idx = batch_indices[sel]  # (K,)
    K = pred.shape[0]
    device = pred.device

    # 1. Exact inverse arcsinh -> global [0, 1]^2 coordinates for pred (differentiable!) and gt (detached extent)
    xy_pred_g = cur.unsqueeze(1) + arcsinh_tau * torch.sinh(pred[:, :, 0:2].clamp(-3.2, 3.2))  # (K, M, 2)
    with torch.no_grad():
        xy_gt_g = cur.unsqueeze(1) + arcsinh_tau * torch.sinh(gt[:, :, 0:2].clamp(-3.2, 3.2))
        x_min = xy_gt_g[:, :, 0].min(dim=1).values
        x_max = xy_gt_g[:, :, 0].max(dim=1).values
        y_min = xy_gt_g[:, :, 1].min(dim=1).values
        y_max = xy_gt_g[:, :, 1].max(dim=1).values
        span_x = (x_max - x_min).clamp(min=0.012)
        span_y = (y_max - y_min).clamp(min=0.012)
        pad_x = torch.clamp(span_x * 0.14, min=0.005, max=0.03)
        pad_y = torch.clamp(span_y * 0.14, min=0.005, max=0.03)
        bx1 = (x_min - pad_x).clamp(0.0, 0.98)
        by1 = (y_min - pad_y).clamp(0.0, 0.98)
        bx2 = torch.maximum(bx1 + 0.012, (x_max + pad_x).clamp(max=1.0))
        by2 = torch.maximum(by1 + 0.012, (y_max + pad_y).clamp(max=1.0))
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        hx = (0.5 * (bx2 - bx1)).clamp(min=0.006)
        hy = (0.5 * (by2 - by1)).clamp(min=0.006)

    # 2. Crop GT ink mask inside this adaptive patch -> (K, S, S)
    S = crop_size
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, S, device=device),
        torch.linspace(-1.0, 1.0, S, device=device),
        indexing="ij",
    )
    grid_x = (cx.view(K, 1, 1) + gx.unsqueeze(0) * hx.view(K, 1, 1)) * 2.0 - 1.0
    grid_y = (cy.view(K, 1, 1) + gy.unsqueeze(0) * hy.view(K, 1, 1)) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (K, S, S, 2)

    gt_crops = torch.zeros((K, S, S), device=device, dtype=torch.float32)
    for b in torch.unique(b_idx):
        m = b_idx == b
        g_b = grid[m]
        src = gt_ink_masks[b:b + 1].unsqueeze(1).expand(g_b.shape[0], -1, -1, -1)
        gt_crops[m] = F.grid_sample(src, g_b, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(1)

    # 3. Map predicted global points into patch local [-1, 1]^2 and rasterize capsules
    lx_pred = (xy_pred_g[:, ::2, 0] - cx.unsqueeze(1)) / hx.unsqueeze(1)
    ly_pred = (xy_pred_g[:, ::2, 1] - cy.unsqueeze(1)) / hy.unsqueeze(1)
    pts_xy = torch.stack([lx_pred, ly_pred], dim=-1)  # (K, M2, 2)
    z_sub = pred[:, ::2, 2]                           # (K, M2)

    p0 = pts_xy[:, :-1, :]
    p1 = pts_xy[:, 1:, :]
    z_mid = 0.5 * (z_sub[:, :-1] + z_sub[:, 1:])

    seg_active = torch.sigmoid((z_mid - 0.05) * 16.0)
    radius = (0.042 + 0.082 * torch.clamp(z_mid, 0.0, 1.0)).unsqueeze(-1)

    pix = torch.stack([gx, gy], dim=-1).reshape(1, 1, S * S, 2)
    ab = p1 - p0
    ab_len2 = (ab * ab).sum(dim=-1, keepdim=True).clamp(min=1e-5)
    ap = pix - p0.unsqueeze(2)
    proj = ((ap * ab.unsqueeze(2)).sum(dim=-1) / ab_len2).clamp(0.0, 1.0)
    closest = p0.unsqueeze(2) + proj.unsqueeze(-1) * ab.unsqueeze(2)
    dist = torch.sqrt(((pix - closest) ** 2).sum(dim=-1) + 1e-6)

    sharpness = 28.0
    seg_alpha = torch.sigmoid((radius - dist) * sharpness) * seg_active.unsqueeze(-1)
    pred_alpha = (1.0 - torch.prod(1.0 - seg_alpha.clamp(0.0, 0.995), dim=1)).reshape(K, S, S)

    inter = (pred_alpha * gt_crops).sum(dim=(1, 2))
    denom = pred_alpha.sum(dim=(1, 2)) + gt_crops.sum(dim=(1, 2)) + 1e-4
    dice_loss = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
    l1_loss = F.l1_loss(pred_alpha, gt_crops)
    return dice_loss + 0.5 * l1_loss
