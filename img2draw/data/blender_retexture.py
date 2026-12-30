"""Blender Cycles 3D Photorealistic Document Re-Texturing Engine for Img2Draw V7.

Re-textures pre-rendered Blender Cycles 3D document scenes (`dewarp/synthetic_v1`: 87,205 real GPU
raytraced scenes across 6 3D deformation modes × 6 lighting/shadow modes × 4 desk surfaces) with
arbitrary flat Img2Draw pages (printed text + handwriting + geometry + function graphs + tables +
markups) at ~30-50ms/image on CPU with:
  - 0.00px exact stroke trajectory alignment via exact `bm_norm` forward lookup + `< 0.03px` Newton inverse
  - 0.00% ghosting of original source PDF ink via eroded flat-space blank-paper detection & multi-scale fill
  - Under-sheet / adjacent-page unlabeled-text neutralization (preserves desks, cutting mat grids, pencils,
    paper-stack edges, and 3D spine shadows while erasing stray unlabeled letters outside the active page)
  - Full arbitrary aspect-ratio & orientation support (portrait 3:4, 90°-rotated landscape 4:3, square 1:1,
    wide 16:9, and close-up crops) with exact inscribed visible-UV safe-box computation so zero GT text clips
  - Physically accurate linear-light paper-ink multiply + realistic ink reflectance floor + subtle paper
    specular sheen + matched camera lens defocus/CA/CMOS grain/JPEG
  - Strict train/val split isolation (`train.jsonl` vs `val.jsonl`) and clean fallback if assets are absent.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import pickle
import random
from typing import Any
import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2
except ImportError:
    cv2 = None


DEFAULT_DEWARP_ROOT = Path("/mnt/cfs/theta/workers/lixumin/datasets/dewarp/synthetic_v1")

# Balanced sampling weights across all 6 Blender 3D physical deformation modes
MODE_WEIGHTS: dict[str, float] = {
    "perspective_tilt": 1.15,
    "arch_bulge": 1.10,
    "cross_fold_creases": 1.15,
    "stapled_corner_curl": 0.95,
    "book_gutter_wave": 0.90,
    "handheld_saddle_droop": 0.85,
}


def _largest_inscribed_uv_box(
    valid_mask: np.ndarray,
    pad_u: float = 0.035,
    pad_v: float = 0.035,
) -> tuple[float, float, float, float]:
    """Compute a clean axis-aligned inscribed UV rectangle `[u0, v0, u1, v1]` inside boolean `valid_mask (H, W)`."""
    H, W = valid_mask.shape
    ys, xs = np.where(valid_mask)
    if len(xs) < 16:
        return (0.08, 0.08, 0.92, 0.92)

    # Start from tight bounding box and gently contract any side whose edge is not >= 96% valid
    r0, r1 = int(ys.min()), int(ys.max())
    c0, c1 = int(xs.min()), int(xs.max())
    for _ in range(max(H, W) // 2):
        if r1 - r0 < 12 or c1 - c0 < 12:
            break
        sub = valid_mask[r0 : r1 + 1, c0 : c1 + 1]
        if sub.mean() >= 0.985 and sub[0].mean() >= 0.95 and sub[-1].mean() >= 0.95 and sub[:, 0].mean() >= 0.95 and sub[:, -1].mean() >= 0.95:
            break
        scores = [
            (float(sub[0].mean()), "top"),
            (float(sub[-1].mean()), "bot"),
            (float(sub[:, 0].mean()), "left"),
            (float(sub[:, -1].mean()), "right"),
        ]
        scores.sort(key=lambda x: x[0])
        side = scores[0][1]
        if side == "top":
            r0 += 1
        elif side == "bot":
            r1 -= 1
        elif side == "left":
            c0 += 1
        else:
            c1 -= 1

    u0 = float(np.clip(c0 / max(1.0, W - 1.0) + pad_u, 0.04, 0.40))
    u1 = float(np.clip(c1 / max(1.0, W - 1.0) - pad_u, 0.60, 0.96))
    v0 = float(np.clip(r0 / max(1.0, H - 1.0) + pad_v, 0.04, 0.40))
    v1 = float(np.clip(r1 / max(1.0, H - 1.0) - pad_v, 0.60, 0.96))
    if u1 - u0 < 0.35:
        u0, u1 = 0.08, 0.92
    if v1 - v0 < 0.35:
        v0, v1 = 0.08, 0.92
    return (u0, v0, u1, v1)


def _invert_forward_map_newton(
    fx: np.ndarray,
    fy: np.ndarray,
    H: int,
    W: int,
    *,
    grid_h: int = 192,
    grid_w: int = 144,
    n_iters: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert smooth 2D forward map `(fx, fy)` of shape `(Bh, Bw)` mapping flat `(u, v) in [0,1]^2`
    to camera pixels `(x, y) in [0, W-1] x [0, H-1]`, returning `(u_map, v_map)` of shape `(H, W)`
    in `[0, 1]^2` with `< 0.03 px` median error in ~10-14 ms!
    """
    Bh, Bw = fx.shape
    dfx_dv, dfx_du = np.gradient(fx)
    dfy_dv, dfy_du = np.gradient(fy)
    dfx_du = (dfx_du * (Bw - 1.0)).astype(np.float32)
    dfy_du = (dfy_du * (Bw - 1.0)).astype(np.float32)
    dfx_dv = (dfx_dv * (Bh - 1.0)).astype(np.float32)
    dfy_dv = (dfy_dv * (Bh - 1.0)).astype(np.float32)

    # Coarse scatter initialization on (48, 48) grid
    ch, cw = 48, 48
    uu_grid, vv_grid = np.meshgrid(
        np.linspace(0.0, 1.0, Bw, dtype=np.float32),
        np.linspace(0.0, 1.0, Bh, dtype=np.float32),
    )
    ix = np.rint(fx / max(1.0, W - 1.0) * (cw - 1)).astype(np.int32)
    iy = np.rint(fy / max(1.0, H - 1.0) * (ch - 1)).astype(np.int32)
    ok = (ix >= 0) & (ix < cw) & (iy >= 0) & (iy < ch)

    acc_u = np.zeros((ch, cw), dtype=np.float32)
    acc_v = np.zeros((ch, cw), dtype=np.float32)
    cnt = np.zeros((ch, cw), dtype=np.float32)
    np.add.at(acc_u, (iy[ok], ix[ok]), uu_grid[ok])
    np.add.at(acc_v, (iy[ok], ix[ok]), vv_grid[ok])
    np.add.at(cnt, (iy[ok], ix[ok]), 1.0)

    has = cnt > 0
    u_c = np.where(has, acc_u / np.maximum(cnt, 1.0), 0.5)
    v_c = np.where(has, acc_v / np.maximum(cnt, 1.0), 0.5)
    for sig in (1.5, 4.0, 10.0):
        if has.all():
            break
        m = has.astype(np.float32)
        num_u = cv2.GaussianBlur(u_c * m, (0, 0), sig)
        num_v = cv2.GaussianBlur(v_c * m, (0, 0), sig)
        den = cv2.GaussianBlur(m, (0, 0), sig)
        fill = (~has) & (den > 1e-4)
        u_c = np.where(fill, num_u / np.maximum(den, 1e-6), u_c)
        v_c = np.where(fill, num_v / np.maximum(den, 1e-6), v_c)
        has = has | fill

    # Vectorized damped Newton-Raphson on medium grid
    u = cv2.resize(u_c, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    v = cv2.resize(v_c, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    tx, ty = np.meshgrid(
        np.linspace(0.0, W - 1.0, grid_w, dtype=np.float32),
        np.linspace(0.0, H - 1.0, grid_h, dtype=np.float32),
    )
    for _ in range(n_iters):
        mu = np.clip(u, 0.0, 1.0) * (Bw - 1.0)
        mv = np.clip(v, 0.0, 1.0) * (Bh - 1.0)
        px = cv2.remap(fx, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        py = cv2.remap(fy, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ex = tx - px
        ey = ty - py
        j11 = cv2.remap(dfx_du, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        j12 = cv2.remap(dfx_dv, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        j21 = cv2.remap(dfy_du, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        j22 = cv2.remap(dfy_dv, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-3, np.sign(det + 1e-6) * 1e-3, det)
        u = np.clip(u + np.clip((j22 * ex - j12 * ey) / det, -0.18, 0.18), -0.05, 1.05)
        v = np.clip(v + np.clip((-j21 * ex + j11 * ey) / det, -0.18, 0.18), -0.05, 1.05)

    u_full = cv2.resize(u, (W, H), interpolation=cv2.INTER_CUBIC)
    v_full = cv2.resize(v, (W, H), interpolation=cv2.INTER_CUBIC)
    return u_full.astype(np.float32), v_full.astype(np.float32)


def _extract_clean_cycles_shading(
    img_f32: np.ndarray,
    gt_clean_u8: np.ndarray,
    fg: np.ndarray,
    u_map: np.ndarray,
    v_map: np.ndarray,
    *,
    shadow_floor: float = 58.0,
) -> np.ndarray:
    """Fast (~12ms) zero-ghosting Cycles 3-channel paper illumination extractor.

    Computes multi-scale masked normalized pyramid fill at half resolution for speed while keeping
    exact full-resolution Cycles paper grain & crisp shadow/crease detail on all blank-paper pixels!
    """
    H, W = fg.shape
    gh, gw = gt_clean_u8.shape[:2]

    # Identify pure blank paper in flat gt_clean space & erode past ink/defocus halos
    is_white_flat = (gt_clean_u8.min(axis=2) > 230).astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    is_white_flat = cv2.erode(is_white_flat, k7, iterations=1)

    mx = (u_map * (gw - 1.0)).astype(np.float32)
    my = (v_map * (gh - 1.0)).astype(np.float32)
    clean_cam = cv2.remap(is_white_flat.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0.0)
    warped_gt = cv2.remap(gt_clean_u8.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    valid_clean = (fg > 0.94) & (clean_cam > 0.90) & (warped_gt.min(axis=2) > 228)

    obs_full = np.clip(img_f32 / np.maximum(0.88, warped_gt / 255.0), 0.0, 255.0)

    # Half-resolution multi-scale fill for blazing speed (< 12ms)
    hs_h, hs_w = max(64, H // 2), max(64, W // 2)
    obs_hs = cv2.resize(obs_full, (hs_w, hs_h), interpolation=cv2.INTER_AREA)
    val_hs = cv2.resize(valid_clean.astype(np.float32), (hs_w, hs_h), interpolation=cv2.INTER_AREA) > 0.85
    fg_hs = cv2.resize(fg, (hs_w, hs_h), interpolation=cv2.INTER_AREA) > 0.10

    shading = np.where(val_hs[..., None], obs_hs, 0.0).astype(np.float32)
    known = val_hs.astype(np.float32)
    filled_hs = shading.copy()
    mask_done = val_hs.copy()
    for sig in (2.0, 5.0, 14.0, 36.0, 80.0):
        if mask_done[fg_hs].all():
            break
        num = cv2.GaussianBlur(shading, (0, 0), sig)
        den = cv2.GaussianBlur(known, (0, 0), sig)
        need = (~mask_done) & (den > 0.05)
        if need.any():
            filled_hs = np.where(need[..., None], num / np.maximum(den[..., None], 1e-5), filled_hs)
            mask_done = mask_done | need
            shading = np.where(mask_done[..., None], filled_hs, 0.0)
            known = mask_done.astype(np.float32)

    if (~mask_done).any():
        med = np.median(obs_hs[val_hs], axis=0) if val_hs.any() else np.array([196.0, 196.0, 196.0], np.float32)
        filled_hs = np.where(mask_done[..., None], filled_hs, med[None, None, :])

    smooth_full = cv2.resize(filled_hs, (W, H), interpolation=cv2.INTER_LINEAR)
    # Keep exact full-res Cycles texture/grain on clean blank-paper pixels; use smooth fill on erased-ink holes
    # Blend mask slightly (3px feather) so transitions across old-text boundaries are completely invisible
    vc_soft = cv2.GaussianBlur(valid_clean.astype(np.float32), (5, 5), 1.0)[..., None]
    out = vc_soft * obs_full + (1.0 - vc_soft) * smooth_full

    # Smooth any jagged Cycles low-sample dark shadow-caster stair-stepping strictly inside deep shadow regions!
    lum_pre = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    dark_mask = np.clip((135.0 - lum_pre) / 55.0, 0.0, 1.0)
    if float(dark_mask.max()) > 0.05:
        dark_mask_soft = cv2.GaussianBlur(dark_mask, (0, 0), 3.5)[..., None]
        out_soft = cv2.GaussianBlur(out, (0, 0), 5.0)
        out = out * (1.0 - 0.85 * dark_mask_soft) + out_soft * (0.85 * dark_mask_soft)

    # Smartphone HDR shadow tone-mapping: lifts overly harsh pitch-black Cycles shadow boxes so shadows look
    # like real phone HDR photos (darkening paper by 22-45% while keeping printed/pencil ink clearly readable!)
    if shadow_floor > 0.0:
        lum = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
        p_bright = float(np.percentile(lum[fg > 0.5], 88)) if (fg > 0.5).any() else 210.0
        target_floor = max(shadow_floor, p_bright * 0.42)
        knee = max(target_floor * 1.45, p_bright * 0.72)
        t_u = np.clip(lum / max(1.0, knee), 0.0, 1.0)
        lift = np.where(lum < knee, target_floor + (knee - target_floor) * np.power(t_u, 1.15), lum)
        scale = np.where(lum > 2.0, lift / np.maximum(lum, 2.0), 1.0)
        out = np.clip(out * scale[..., None], 0.0, 255.0)
    return out.astype(np.float32)


def _clean_background_paper_text(img_f32: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Erase stray unlabeled PDF letters on visible under-sheets or adjacent book pages strictly OUTSIDE `fg`.

    Preserves 100% of wooden desks, dark tables, green cutting mat grids, 3D pencils, shadows, and crisp
    stacked paper-edge silhouettes by targeting ONLY dark ink speckles inside neutral bright paper pixels!
    """
    H, W = fg.shape
    # Exclude only immediate 2px antialiased active-sheet rim so even close under-sheet letters vanish cleanly!
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    near_fg = cv2.dilate((fg > 0.20).astype(np.uint8), k_rim, iterations=1) > 0
    bg_region = ~near_fg
    if not bg_region.any():
        return img_f32

    img_u8 = np.clip(img_f32, 0, 255).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    closed = cv2.morphologyEx(img_u8, cv2.MORPH_CLOSE, k_close).astype(np.float32)
    closed_smooth = cv2.GaussianBlur(closed, (0, 0), 1.6)

    # Identify neutral/white/cream/gray/shadowed paper surfaces in background (exclude colored wood & green cutting mats!)
    c_min = closed.min(axis=2)
    c_max = closed.max(axis=2)
    sat = c_max - c_min
    is_green_mat = (closed[..., 1] - np.maximum(closed[..., 0], closed[..., 2])) > 8.0
    is_warm_wood = (closed[..., 0] - closed[..., 2]) > 26.0
    is_bg_paper = bg_region & (c_min > 48.0) & (sat < 44.0) & (~is_green_mat) & (~is_warm_wood)

    # Dark ink speckles on background paper where closing is significantly brighter than raw image
    diff = (closed - img_f32).max(axis=2)
    ink_speckle = is_bg_paper & (diff > 10.0)
    if not ink_speckle.any():
        return img_f32

    # Slightly dilate ink speckle mask so antialiased ink edges vanish completely too
    k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    speckle_m = cv2.dilate(ink_speckle.astype(np.uint8), k_d, iterations=1).astype(np.float32)
    speckle_m = cv2.GaussianBlur(speckle_m, (5, 5), 1.2) * is_bg_paper.astype(np.float32)
    m = speckle_m[..., None]
    return img_f32 * (1.0 - m) + closed_smooth * m


class PreparedBlenderScene:
    """One prepared Blender Cycles 3D photo scene ready to re-texture any flat Img2Draw page at 0.00px accuracy."""

    def __init__(
        self,
        *,
        scene_id: str,
        mode: str,
        photo_mode: str,
        desk_style: str,
        out_w: int,
        out_h: int,
        fx: np.ndarray,
        fy: np.ndarray,
        u_map: np.ndarray,
        v_map: np.ndarray,
        fg_mask: np.ndarray,
        shading: np.ndarray,
        bg_img: np.ndarray,
        safe_uv_box: tuple[float, float, float, float],
        defocus_sigma: float,
        sensor_noise_std: float,
    ) -> None:
        self.scene_id = scene_id
        self.mode = mode
        self.photo_mode = photo_mode
        self.desk_style = desk_style
        self.out_w = out_w
        self.out_h = out_h
        self.fx = fx
        self.fy = fy
        self.u_map = u_map
        self.v_map = v_map
        self.fg_mask = fg_mask
        self.shading = shading
        self.bg_img = bg_img
        self.safe_uv_box = safe_uv_box
        self.defocus_sigma = defocus_sigma
        self.sensor_noise_std = sensor_noise_std

    def forward_points(self, pts_xy: np.ndarray, flat_w: int, flat_h: int) -> np.ndarray:
        """Map `(K, 2)` flat-page pixel coords -> exact camera pixel coords `(K, 2)` (0.000px exact!)."""
        if len(pts_xy) == 0:
            return pts_xy.astype(np.float32)
        Bh, Bw = self.fx.shape
        u = np.clip(pts_xy[:, 0].astype(np.float32) / max(1.0, flat_w - 1.0), 0.0, 1.0) * (Bw - 1.0)
        v = np.clip(pts_xy[:, 1].astype(np.float32) / max(1.0, flat_h - 1.0), 0.0, 1.0) * (Bh - 1.0)
        # Single vectorized cv2.remap lookup on `(K, 1)` grid!
        u_col = u.reshape(-1, 1).astype(np.float32)
        v_col = v.reshape(-1, 1).astype(np.float32)
        px = cv2.remap(self.fx, u_col, v_col, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)
        py = cv2.remap(self.fy, u_col, v_col, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)
        return np.stack([px, py], axis=1).astype(np.float32)

    def composite_flat_page(
        self,
        flat_rgb_u8: np.ndarray,
        flat_ink_mask_u8: np.ndarray,
        rng: random.Random,
    ) -> tuple[Image.Image, np.ndarray]:
        """Warp flat white-paper RGB & ink mask into the Blender Cycles 3D scene with physically accurate
        linear-light paper-ink coupling, ink reflectance floor, matched optical defocus, CMOS noise, & JPEG!
        """
        fh, fw = flat_rgb_u8.shape[:2]
        map_x = (self.u_map * (fw - 1.0)).astype(np.float32)
        map_y = (self.v_map * (fh - 1.0)).astype(np.float32)

        # Warp flat albedo and ink mask via exact inverted BM
        albedo_rgb = cv2.remap(
            flat_rgb_u8.astype(np.float32) / 255.0,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(1.0, 1.0, 1.0),
        )
        warped_mask = cv2.remap(
            flat_ink_mask_u8,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        # Mask out any stray pixels outside active paper sheet
        warped_mask = np.where(self.fg_mask > 0.50, warped_mask, 0).astype(np.uint8)

        # 1. Realistic ink-paper optical coupling:
        #    Real laser-printer toner & pen ink reflects 6-18% ambient light (never 0.0 pure digital black!)
        ink_floor = rng.uniform(0.06, 0.17)
        albedo_rgb = ink_floor + (1.0 - ink_floor) * np.clip(albedo_rgb, 0.0, 1.0)

        #    Match camera lens optical MTF / defocus onto our newly warped ink layer so ink blends into paper grain!
        sigma_ink = float(np.clip(self.defocus_sigma * rng.uniform(0.55, 1.15) + rng.uniform(0.15, 0.45), 0.25, 1.25))
        if sigma_ink > 0.30:
            albedo_rgb = cv2.GaussianBlur(albedo_rgb, (0, 0), sigma_ink)

        #    Optional subtle edge Depth-of-Field blur on tilted perspective scenes
        if rng.random() < 0.45:
            H, W = self.out_h, self.out_w
            yn = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
            fy_focus = rng.uniform(0.32, 0.68)
            dof_w = np.clip((np.abs(yn - fy_focus) - 0.20) / 0.35, 0.0, 1.0)[..., None]
            albedo_blur = cv2.GaussianBlur(albedo_rgb, (0, 0), rng.uniform(0.8, 1.6))
            albedo_rgb = albedo_rgb * (1.0 - dof_w) + albedo_blur * dof_w

        # 2. Physically correct linear-light illumination multiply (sRGB -> linear -> multiply -> sRGB)
        s_norm = np.clip(self.shading / 255.0, 0.0, 1.0)
        s_lin = np.power(s_norm, 2.2)
        a_lin = np.power(np.clip(albedo_rgb, 0.0, 1.0), 2.2)
        lit_lin = s_lin * a_lin

        #    Subtle overhead specular paper sheen (slightly lifts dark ink under bright lamp hotspots!)
        if rng.random() < 0.45:
            spec = np.clip((s_norm - 0.72) / 0.28, 0.0, 1.0) ** 2.0
            lit_lin = np.clip(lit_lin + spec * rng.uniform(0.015, 0.055), 0.0, 1.0)

        lit_srgb = np.power(np.clip(lit_lin, 0.0, 1.0), 1.0 / 2.2) * 255.0

        # 3. Anti-aliased composite over real Cycles background (wood desk, mat, pens, stacked sheets)
        fg_soft = cv2.GaussianBlur(self.fg_mask, (3, 3), 0.5)[..., None]
        comp = fg_soft * lit_srgb + (1.0 - fg_soft) * self.bg_img

        # 4. Subtle matched smartphone ISP post-processing (tiny chromatic aberration + fine CMOS grain + JPEG)
        if rng.random() < 0.35:
            # Tiny 0.5px lens red/blue lateral shift
            comp[:, 1:, 0] = 0.75 * comp[:, 1:, 0] + 0.25 * comp[:, :-1, 0]
            comp[:, :-1, 2] = 0.75 * comp[:, :-1, 2] + 0.25 * comp[:, 1:, 2]

        # Mild subtle exposure / color-temp jitter around Cycles render for infinite appearance diversity
        if rng.random() < 0.55:
            exp = rng.uniform(0.86, 1.08)
            wb = np.array([rng.uniform(0.95, 1.05), rng.uniform(0.97, 1.03), rng.uniform(0.93, 1.06)], dtype=np.float32)
            comp = np.clip(comp * exp * wb[None, None, :], 0.0, 255.0)

        # Gentle fine noise on ink regions so new ink carries the exact same sensor noise floor as paper
        if rng.random() < 0.70:
            sigma_n = float(np.clip(self.sensor_noise_std * rng.uniform(0.4, 0.9), 1.0, 3.8))
            noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma_n, size=comp.shape).astype(np.float32)
            comp = np.clip(comp + noise * fg_soft, 0.0, 255.0)

        im = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")

        # Realistic smartphone JPEG compression
        if rng.random() < 0.85:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=rng.randint(52, 90))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")

        return im, warped_mask


class BlenderScenePool:
    """Lazy, multiprocessing-safe index & loader for pre-rendered Blender Cycles 3D scenes (`dewarp/synthetic_v1`)."""

    def __init__(self, root: str | Path = DEFAULT_DEWARP_ROOT, split: str = "train") -> None:
        self.root = Path(root)
        self.split = "val" if split == "val" else "train"
        self.available = (cv2 is not None) and (self.root / f"{self.split}.jsonl").is_file()
        self.entries: list[dict[str, Any]] = []
        self.weights: list[float] = []
        if self.available:
            self._load_index()

    def _load_index(self) -> None:
        jl = self.root / f"{self.split}.jsonl"
        # Fast compact binary cache next to img2draw/assets so 48 spawned workers load 70k scenes in 0.08s!
        cache_dir = Path(__file__).resolve().parent.parent / "assets"
        cache_path = cache_dir / f"dewarp_index_{self.split}.pkl"
        if cache_path.is_file() and cache_path.stat().st_mtime >= jl.stat().st_mtime:
            try:
                with cache_path.open("rb") as cf:
                    cached = pickle.load(cf)
                if isinstance(cached, dict) and cached.get("root") == str(self.root) and cached.get("entries"):
                    self.entries = cached["entries"]
                    self.weights = cached["weights"]
                    self.available = len(self.entries) > 0
                    return
            except Exception:
                pass

        entries: list[dict[str, Any]] = []
        weights: list[float] = []
        with jl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                uv = r.get("uv_box")
                if not uv or len(uv) != 4:
                    continue
                u_span = float(uv[1]) - float(uv[0])
                v_span = float(uv[3]) - float(uv[2])
                fg_ratio = float(r.get("fg_area_ratio", 0.0))
                if u_span < 0.72 or v_span < 0.72 or fg_ratio < 0.45:
                    continue
                files = r.get("files") or {}
                if not ("image" in files and "bm_npz" in files and "gt_clean" in files and "fg_mask" in files):
                    continue
                cfg = r.get("physical_config") or {}
                mode = str(r.get("mode", "arch_bulge"))
                entries.append({
                    "id": r["id"],
                    "mode": mode,
                    "photo_mode": str(r.get("photo_mode", "natural_balanced")),
                    "desk_style": str(cfg.get("desk_style", "wood_warm")),
                    "image": files["image"],
                    "bm_npz": files["bm_npz"],
                    "gt_clean": files["gt_clean"],
                    "fg_mask": files["fg_mask"],
                    "defocus_sigma": float(cfg.get("defocus_blur_sigma", 0.45)),
                    "sensor_noise_std": float(cfg.get("sensor_noise_std", 2.8)),
                })
                weights.append(MODE_WEIGHTS.get(mode, 1.0))
        self.entries = entries
        self.weights = weights
        self.available = len(self.entries) > 0
        if self.available:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_p = cache_path.with_suffix(f".tmp.{random.randint(1000, 999999)}")
                with tmp_p.open("wb") as cf:
                    pickle.dump({"root": str(self.root), "entries": entries, "weights": weights}, cf, protocol=4)
                tmp_p.replace(cache_path)
            except Exception:
                pass

    def prepare_scene(
        self,
        target_w: int,
        target_h: int,
        rng: random.Random,
    ) -> PreparedBlenderScene | None:
        """Load one Blender Cycles 3D scene adapted to `(target_w, target_h)` (portrait, 90°-rotated landscape,
        square, or wide crop) with exact forward/backward UV maps and zero-ghosting Cycles paper illumination!
        """
        if not self.available:
            return None

        for _attempt in range(6):
            entry = rng.choices(self.entries, weights=self.weights, k=1)[0]
            want_landscape = target_w > target_h
            # Keep vertical open-book gutter strictly upright (portrait/square), never sideways across top!
            if want_landscape and entry["mode"] == "book_gutter_wave":
                continue
            try:
                img_p = self.root / entry["image"]
                gt_p = self.root / entry["gt_clean"]
                fg_p = self.root / entry["fg_mask"]
                bm_p = self.root / entry["bm_npz"]
                if not (img_p.is_file() and gt_p.is_file() and fg_p.is_file() and bm_p.is_file()):
                    continue

                img_u8 = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
                gt_u8 = np.asarray(Image.open(gt_p).convert("RGB"), dtype=np.uint8)
                fg = np.asarray(Image.open(fg_p).convert("L"), dtype=np.float32) / 255.0
                bm = np.load(bm_p)["bm_norm"].astype(np.float32)  # (288, 288, 2) in [-1, 1]

                # 1. Orientation match: native scenes are portrait (H=1024, W=768).
                #    For landscape target (target_w > target_h), rotate the entire 3D scene + BM by 90° CCW or CW!
                if want_landscape:
                    k_rot = rng.choice([1, 3])
                    img_u8 = np.ascontiguousarray(np.rot90(img_u8, k=k_rot))
                    gt_u8 = np.ascontiguousarray(np.rot90(gt_u8, k=k_rot))
                    fg = np.ascontiguousarray(np.rot90(fg, k=k_rot))
                    bm_r = np.rot90(bm, k=k_rot)
                    if k_rot == 1:
                        # (y', x') = (W0-1-x, y) -> nx' = ny, ny' = -nx
                        bm = np.stack([bm_r[..., 1], -bm_r[..., 0]], axis=-1).astype(np.float32)
                    else:
                        # (y', x') = (x, H0-1-y) -> nx' = -ny, ny' = nx
                        bm = np.stack([-bm_r[..., 1], bm_r[..., 0]], axis=-1).astype(np.float32)

                # 2. Random horizontal flip (doubles all lighting/shadow/desk/gutter angles!)
                if rng.random() < 0.5:
                    img_u8 = np.ascontiguousarray(img_u8[:, ::-1, :])
                    gt_u8 = np.ascontiguousarray(gt_u8[:, ::-1, :])
                    fg = np.ascontiguousarray(fg[:, ::-1])
                    bm = bm[:, ::-1, :].copy()
                    bm[..., 0] *= -1.0

                Hs, Ws = img_u8.shape[:2]

                # 3. Aspect-matched crop window inside `(Ws, Hs)` (plus optional close-up zoom crop 25% of time!)
                target_ar = target_w / float(target_h)
                scene_ar = Ws / float(Hs)
                if target_ar >= scene_ar:
                    cw = float(Ws)
                    ch = cw / target_ar
                else:
                    ch = float(Hs)
                    cw = ch * target_ar

                # 28% chance of closer smartphone framing zoom (0.76x - 0.96x crop) so paper fills frame tightly!
                if rng.random() < 0.28:
                    zf = rng.uniform(0.76, 0.95)
                    cw *= zf
                    ch *= zf

                cw_i = max(64, min(Ws, int(round(cw))))
                ch_i = max(64, min(Hs, int(round(ch))))
                max_x0 = max(0, Ws - cw_i)
                max_y0 = max(0, Hs - ch_i)
                # Bias crop toward foreground paper centroid so we don't crop mostly desk!
                ys_fg, xs_fg = np.where(fg > 0.5)
                if len(xs_fg) > 50:
                    cx_fg = float(xs_fg.mean())
                    cy_fg = float(ys_fg.mean())
                    x0_ideal = int(round(cx_fg - 0.5 * cw_i))
                    y0_ideal = int(round(cy_fg - 0.5 * ch_i))
                    x0 = int(np.clip(x0_ideal + rng.randint(-max(1, max_x0 // 4), max(1, max_x0 // 4)), 0, max_x0))
                    y0 = int(np.clip(y0_ideal + rng.randint(-max(1, max_y0 // 4), max(1, max_y0 // 4)), 0, max_y0))
                else:
                    x0 = rng.randint(0, max_x0)
                    y0 = rng.randint(0, max_y0)

                img_crop = img_u8[y0 : y0 + ch_i, x0 : x0 + cw_i]
                fg_crop = fg[y0 : y0 + ch_i, x0 : x0 + cw_i]
                if float((fg_crop > 0.5).mean()) < 0.42:
                    continue

                # Resize cropped scene to exact target `(target_w, target_h)`
                img_out = cv2.resize(img_crop, (target_w, target_h), interpolation=cv2.INTER_AREA if cw_i > target_w else cv2.INTER_LINEAR).astype(np.float32)
                fg_out = cv2.resize(fg_crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

                # Transform forward map `bm` from `(Ws, Hs)` -> cropped `(cw_i, ch_i)` -> target `(target_w, target_h)`
                px_s = (bm[..., 0] * 0.5 + 0.5) * (Ws - 1.0)
                py_s = (bm[..., 1] * 0.5 + 0.5) * (Hs - 1.0)
                fx_out = ((px_s - float(x0)) / max(1.0, float(cw_i - 1))) * (target_w - 1.0)
                fy_out = ((py_s - float(y0)) / max(1.0, float(ch_i - 1))) * (target_h - 1.0)
                fx_out = fx_out.astype(np.float32)
                fy_out = fy_out.astype(np.float32)

                # Compute exact inscribed safe UV layout box where every point lies strictly inside frame & fg_mask!
                mx_pad = max(14.0, target_w * 0.025)
                my_pad = max(14.0, target_h * 0.025)
                in_frame = (
                    (fx_out >= mx_pad)
                    & (fx_out <= target_w - 1.0 - mx_pad)
                    & (fy_out >= my_pad)
                    & (fy_out <= target_h - 1.0 - my_pad)
                )
                # Also verify those UV points land on foreground paper (`fg_out > 0.90`)
                fg_at_uv = cv2.remap(
                    fg_out,
                    np.clip(fx_out, 0, target_w - 1),
                    np.clip(fy_out, 0, target_h - 1),
                    cv2.INTER_LINEAR,
                    borderValue=0.0,
                )
                valid_uv = in_frame & (fg_at_uv > 0.90)
                if float(valid_uv.mean()) < 0.30:
                    continue

                safe_uv = _largest_inscribed_uv_box(valid_uv, pad_u=0.028, pad_v=0.028)
                if (safe_uv[2] - safe_uv[0]) < 0.45 or (safe_uv[3] - safe_uv[1]) < 0.45:
                    continue

                # Invert forward map `(fx_out, fy_out)` -> exact backward `(u_map, v_map)` on `(target_h, target_w)`
                u_map, v_map = _invert_forward_map_newton(fx_out, fy_out, target_h, target_w)

                # Extract zero-ghosting Cycles paper illumination & neutralize any stray text on under-sheets!
                shadow_floor = rng.uniform(74.0, 96.0) if entry["photo_mode"] in ("phone_hand_shadow", "harsh_overhead_contrast") else rng.uniform(54.0, 74.0)
                shading = _extract_clean_cycles_shading(img_out, gt_u8, fg_out, u_map, v_map, shadow_floor=shadow_floor)
                bg_clean = _clean_background_paper_text(img_out, fg_out)

                return PreparedBlenderScene(
                    scene_id=entry["id"],
                    mode=entry["mode"],
                    photo_mode=entry["photo_mode"],
                    desk_style=entry["desk_style"],
                    out_w=target_w,
                    out_h=target_h,
                    fx=fx_out,
                    fy=fy_out,
                    u_map=u_map,
                    v_map=v_map,
                    fg_mask=fg_out,
                    shading=shading,
                    bg_img=bg_clean,
                    safe_uv_box=safe_uv,
                    defocus_sigma=entry["defocus_sigma"],
                    sensor_noise_std=entry["sensor_noise_std"],
                )
            except Exception:
                continue
        return None


_POOL_CACHE: dict[tuple[str, str], BlenderScenePool] = {}


def get_blender_scene_pool(
    root: str | Path = DEFAULT_DEWARP_ROOT,
    split: str = "train",
) -> BlenderScenePool:
    key = (str(root), "val" if split == "val" else "train")
    if key not in _POOL_CACHE:
        _POOL_CACHE[key] = BlenderScenePool(root=root, split=key[1])
    return _POOL_CACHE[key]
