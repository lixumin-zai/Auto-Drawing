"""Vectorized NumPy pressure- & nib-angle-sensitive physical brush rasterizer & tight polygon extractor.

Supports:
- gel: crisp 0.5mm gel ink with clean pressure taper & sharp exit flick (no muddy airbrush halo!)
- fountain: directional calligraphy nib width modulating with stroke angle `sin(theta - nib_angle)`
- ballpoint: thinner rollerball line with subtle organic ink-flow wander & occasional thin spot
- pencil: graphite grain textured by paper valleys
- highlighter: flat chisel tip with dark end-pooling and non-compounding inner coverage
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageFilter

from .ir import PenPresetConfig, StrokeTrajectory


def hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = (hex_color or "#1c202a").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (0.11, 0.125, 0.165)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def rasterize_trajectories_to_layer(
    trajectories: list[StrokeTrajectory],
    pen: PenPresetConfig,
    width: int,
    height: int,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a layer's trajectories into `(rgba_float01[H,W,4], binary_mask_u8[H,W])`."""
    alpha_buf = np.zeros((height, width), dtype=np.float32)
    if not trajectories:
        rgba = np.zeros((height, width, 4), dtype=np.float32)
        return rgba, np.zeros((height, width), dtype=np.uint8)

    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    is_chisel = pen.flat_ratio < 0.7
    tip_rad = math.radians(pen.tip_angle_deg)
    cos_t, sin_t = math.cos(tip_rad), math.sin(tip_rad)
    inv_flat = 1.0 / max(0.15, pen.flat_ratio)
    xs_full = np.arange(width, dtype=np.float32) + 0.5
    ys_full = np.arange(height, dtype=np.float32) + 0.5

    for st in trajectories:
        pts = st.points_px
        if len(pts) < 2:
            continue
        base_r = max(0.48, st.base_width_px * 0.5)
        is_lig = st.pen_state == "ligature"
        stroke_op = pen.opacity * (0.40 if is_lig else rng.uniform(0.95, 1.02))

        # Ballpoint smooth flow wander + occasional rollerball thin dip
        n_segs = len(pts) - 1
        flow_curve = np.ones(n_segs, dtype=np.float32)
        if pen.pen_type == "ballpoint" and n_segs >= 4:
            knots = rng.uniform(0.74, 1.0, size=max(3, n_segs // 5 + 1))
            flow_curve = np.interp(np.linspace(0, 1, n_segs), np.linspace(0, 1, len(knots)), knots).astype(np.float32)
            if rng.random() < 0.20:
                dip_c = rng.uniform(0.18, 0.82)
                us = np.linspace(0, 1, n_segs)
                flow_curve *= (1.0 - 0.50 * np.exp(-((us - dip_c) / 0.05) ** 2)).astype(np.float32)

        for i in range(n_segs):
            x0, y0, p0 = pts[i][0], pts[i][1], pts[i][2]
            x1, y1, p1 = pts[i + 1][0], pts[i + 1][1], pts[i + 1][2]

            if pen.ink_skip_prob > 0.0 and not is_lig and p0 < 0.65 and rng.random() < pen.ink_skip_prob:
                continue

            dx = float(x1 - x0)
            dy = float(y1 - y0)

            # Fountain pen nib anisotropy modulates width with stroke angle
            nib_mult = 1.0
            if pen.pen_type == "fountain":
                ang = math.atan2(dy, dx)
                nib_mult = 0.52 + 0.82 * abs(math.sin(ang - tip_rad))

            if pen.pen_type == "highlighter":
                r0 = base_r * (0.94 + 0.10 * p0)
                r1 = base_r * (0.94 + 0.10 * p1)
            elif pen.pen_type == "ballpoint":
                r0 = base_r * (0.68 + 0.38 * p0)
                r1 = base_r * (0.68 + 0.38 * p1)
            else:
                r0 = base_r * nib_mult * (0.42 + 0.68 * p0)
                r1 = base_r * nib_mult * (0.42 + 0.68 * p1)

            rmax = max(r0, r1) + 1.3
            ix0 = max(0, int(math.floor(min(x0, x1) - rmax)))
            iy0 = max(0, int(math.floor(min(y0, y1) - rmax)))
            ix1 = min(width, int(math.ceil(max(x0, x1) + rmax)) + 1)
            iy1 = min(height, int(math.ceil(max(y0, y1) + rmax)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            xs = xs_full[ix0:ix1][None, :]
            ys = ys_full[iy0:iy1][:, None]

            seg_len2 = dx * dx + dy * dy
            if seg_len2 < 1e-6:
                t = np.zeros_like(xs + ys)
            else:
                t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / seg_len2, 0.0, 1.0)

            vx = xs - (x0 + t * dx)
            vy = ys - (y0 + t * dy)

            if is_chisel:
                ux = vx * cos_t + vy * sin_t
                uy = (-vx * sin_t + vy * cos_t) * inv_flat
                dist = np.sqrt(ux * ux + uy * uy)
            else:
                dist = np.sqrt(vx * vx + vy * vy)

            rad = r0 + t * (r1 - r0)
            # Crisp 0.95px antialiased ink edge (no fuzzy airbrush halo!)
            cov = np.clip((rad + 0.48 - dist) / 0.95, 0.0, 1.0)

            p_loc = p0 + t * (p1 - p0)
            if pen.pen_type == "highlighter":
                edge_pool = 1.18 if (i == 0 or i == n_segs - 1) else 1.0
                seg_a = cov * min(1.0, stroke_op * edge_pool)
                sub = alpha_buf[iy0:iy1, ix0:ix1]
                alpha_buf[iy0:iy1, ix0:ix1] = np.maximum(sub, seg_a)
            else:
                seg_a = cov * stroke_op * float(flow_curve[i]) * (0.72 + 0.28 * p_loc)
                sub = alpha_buf[iy0:iy1, ix0:ix1]
                # Realistic slight ink darkening at stroke crossings
                alpha_buf[iy0:iy1, ix0:ix1] = np.maximum(sub, seg_a) + 0.16 * np.minimum(sub, seg_a) * (1.0 - np.maximum(sub, seg_a))

    alpha_buf = np.clip(alpha_buf, 0.0, 1.0)

    if pen.grain > 0.01:
        nz_ys, nz_xs = np.nonzero(alpha_buf > 0.02)
        if nz_ys.size > 0:
            y_min, y_max = int(nz_ys.min()), int(nz_ys.max()) + 1
            x_min, x_max = int(nz_xs.min()), int(nz_xs.max()) + 1
            roi = alpha_buf[y_min:y_max, x_min:x_max]
            noise = rng.normal(loc=1.0 - pen.grain * 0.20, scale=pen.grain * 0.36, size=roi.shape).astype(np.float32)
            noise = np.clip(noise, 0.26 if pen.pen_type == "pencil" else 0.72, 1.06)
            alpha_buf[y_min:y_max, x_min:x_max] = np.clip(roi * noise, 0.0, 1.0)

    if pen.ink_bleed_px > 0.04:
        nz_ys, nz_xs = np.nonzero(alpha_buf > 0.02)
        if nz_ys.size > 0:
            pad = max(2, int(math.ceil(pen.ink_bleed_px * 3)))
            y_min = max(0, int(nz_ys.min()) - pad)
            y_max = min(height, int(nz_ys.max()) + pad + 1)
            x_min = max(0, int(nz_xs.min()) - pad)
            x_max = min(width, int(nz_xs.max()) + pad + 1)
            roi_u8 = (alpha_buf[y_min:y_max, x_min:x_max] * 255.0).astype(np.uint8)
            blurred = np.asarray(
                Image.fromarray(roi_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=pen.ink_bleed_px)),
                dtype=np.float32,
            ) / 255.0
            alpha_buf[y_min:y_max, x_min:x_max] = np.clip(
                0.86 * alpha_buf[y_min:y_max, x_min:x_max] + 0.14 * blurred, 0.0, 1.0
            )

    r, g, b = hex_to_rgb01(pen.color_hex)
    rgba = np.zeros((height, width, 4), dtype=np.float32)
    rgba[..., 0] = r
    rgba[..., 1] = g
    rgba[..., 2] = b
    rgba[..., 3] = alpha_buf

    mask_thresh = 0.08 if pen.pen_type == "highlighter" else 0.14
    mask_u8 = (alpha_buf >= mask_thresh).astype(np.uint8) * 255
    return rgba, mask_u8


def extract_tight_polygon_from_mask(mask_u8: np.ndarray, pad_px: float = 3.0) -> list[list[float]]:
    ys, xs = np.nonzero(mask_u8 > 0)
    if xs.size == 0:
        return []
    h, w = mask_u8.shape
    y_min, y_max = int(ys.min()), int(ys.max())
    if y_max - y_min <= 2 or int(xs.max()) - int(xs.min()) <= 2:
        x1 = max(0.0, float(xs.min()) - pad_px)
        y1 = max(0.0, float(y_min) - pad_px)
        x2 = min(float(w - 1), float(xs.max()) + pad_px)
        y2 = min(float(h - 1), float(y_max) + pad_px)
        return [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)], [round(x1, 1), round(y2, 1)]]

    pts_set: list[tuple[float, float]] = []
    step = max(1, (y_max - y_min) // 64)
    for row in range(y_min, y_max + 1, step):
        row_end = min(y_max + 1, row + step)
        ry, rx = np.nonzero(mask_u8[row:row_end, :] > 0)
        if rx.size > 0:
            mid_y = float(row + int(ry.mean()))
            pts_set.append((float(rx.min()), mid_y))
            pts_set.append((float(rx.max()), mid_y))
    top_xs = xs[ys == y_min]
    bot_xs = xs[ys == y_max]
    pts_set.extend([
        (float(top_xs.min()), float(y_min)),
        (float(top_xs.max()), float(y_min)),
        (float(bot_xs.min()), float(y_max)),
        (float(bot_xs.max()), float(y_max)),
    ])

    pts_sorted = sorted(set(pts_set))
    if len(pts_sorted) < 3:
        x1, x2 = float(xs.min()), float(xs.max())
        return [[x1, float(y_min)], [x2, float(y_min)], [x2, float(y_max)], [x1, float(y_max)]]

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts_sorted:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts_sorted):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        x1, x2 = float(xs.min()), float(xs.max())
        return [[x1, float(y_min)], [x2, float(y_min)], [x2, float(y_max)], [x1, float(y_max)]]

    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    padded: list[list[float]] = []
    for hx, hy in hull:
        vx, vy = hx - cx, hy - cy
        d = math.hypot(vx, vy) or 1.0
        px = max(0.0, min(float(w - 1), hx + (vx / d) * pad_px))
        py = max(0.0, min(float(h - 1), hy + (vy / d) * pad_px))
        padded.append([round(px, 1), round(py, 1)])
    return padded
