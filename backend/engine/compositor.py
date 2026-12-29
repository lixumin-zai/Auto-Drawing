"""Clean realistic paper generator, scene-aware optical compositor, and perspective homography warp."""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .brush import hex_to_rgb01
from .ir import CompositorConfig, PAPER_PRESETS, PenPresetConfig, StrokeTrajectory


def generate_paper_image(
    width: int,
    height: int,
    preset: str = "lined_paper",
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> Image.Image:
    """Generate clean, realistic A4 exam/notebook paper (free of blotchy synthetic parchment noise!)."""
    cfg = PAPER_PRESETS.get(preset, PAPER_PRESETS["blank_white"])
    p = params or {}
    if preset == "transparent" or cfg.get("bg") is None:
        return Image.new("RGBA", (width, height), (0, 0, 0, 0))

    r, g, b = hex_to_rgb01(str(p.get("bg") or cfg["bg"]))
    rng = np.random.default_rng((seed + 1337) & 0xFFFFFFFF)
    arr = np.empty((height, width, 3), dtype=np.float32)
    arr[..., 0] = r
    arr[..., 1] = g
    arr[..., 2] = b

    # Subtle authentic paper micro-tooth (no large blotchy clumps!)
    grain = float(p.get("grain", cfg.get("grain", 0.009)))
    if grain > 0:
        fine = rng.normal(0.0, grain, size=(height, width, 1)).astype(np.float32)
        arr = np.clip(arr + fine, 0.0, 1.0)

    # Gentle natural desk-lamp / daylight directional falloff + soft vignette
    vig = float(p.get("vignette", cfg.get("vignette", 0.0)))
    if vig > 0:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xn = (xx / max(1, width - 1) - 0.45) * 2.0
        yn = (yy / max(1, height - 1) - 0.35) * 2.0
        dist2 = xn * xn + yn * yn
        arr = np.clip(arr * (1.0 - vig * dist2[..., None] * 0.28), 0.0, 1.0)

    img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    if preset == "lined_paper":
        line_spacing = int(p.get("line_spacing_px", max(46, int(height / 24))))
        top_margin = int(p.get("top_margin_px", int(line_spacing * 2.2)))
        line_rgb = tuple(int(c * 255) for c in hex_to_rgb01(str(cfg.get("line_color", "#bed2e4"))))
        margin_rgb = tuple(int(c * 255) for c in hex_to_rgb01(str(cfg.get("margin_color", "#e5a6a6"))))
        for y in range(top_margin, height - line_spacing // 2, line_spacing):
            draw.line([(0, y), (width, y)], fill=line_rgb, width=1)
        margin_x = int(width * 0.11)
        draw.line([(margin_x, 0), (margin_x, height)], fill=margin_rgb, width=2)

    elif preset == "grid_paper":
        step = int(p.get("grid_size_px", max(32, int(min(width, height) / 28))))
        grid_rgb = tuple(int(c * 255) for c in hex_to_rgb01(str(cfg.get("grid_color", "#d2e2e0"))))
        for x in range(step, width, step):
            draw.line([(x, 0), (x, height)], fill=grid_rgb, width=1)
        for y in range(step, height, step):
            draw.line([(0, y), (width, y)], fill=grid_rgb, width=1)

    elif preset == "mi_grid":
        cell = int(p.get("cell_size_px", max(72, int(width / 12))))
        pad_x = max(24, (width % cell) // 2)
        pad_y = max(36, (height % cell) // 2)
        grid_rgb = tuple(int(c * 255) for c in hex_to_rgb01(str(cfg.get("grid_color", "#d88a8a"))))
        soft_rgb = tuple(min(255, int(c * 0.55 + 255 * 0.45)) for c in grid_rgb)
        cols = max(1, (width - 2 * pad_x) // cell)
        rows = max(1, (height - 2 * pad_y) // cell)
        for r_i in range(rows):
            for c_i in range(cols):
                x0 = pad_x + c_i * cell
                y0 = pad_y + r_i * cell
                x1, y1 = x0 + cell, y0 + cell
                xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
                draw.rectangle([x0, y0, x1, y1], outline=grid_rgb, width=2)
                for d in range(4, cell - 4, 10):
                    draw.line([(x0 + d, ym), (min(x1 - 2, x0 + d + 4), ym)], fill=soft_rgb, width=1)
                    draw.line([(xm, y0 + d), (xm, min(y1 - 2, y0 + d + 4))], fill=soft_rgb, width=1)
                    draw.line([(x0 + d, y0 + d), (min(x1 - 2, x0 + d + 4), min(y1 - 2, y0 + d + 4))], fill=soft_rgb, width=1)
                    draw.line([(x1 - d, y0 + d), (max(x0 + 2, x1 - d - 4), min(y1 - 2, y0 + d + 4))], fill=soft_rgb, width=1)

    return img


def estimate_illumination_field(base_rgb: np.ndarray) -> np.ndarray:
    h, w, _ = base_rgb.shape
    ds = max(1, min(h, w) // 96)
    small = Image.fromarray((np.clip(base_rgb, 0, 1) * 255).astype(np.uint8), mode="RGB").resize(
        (max(16, w // ds), max(16, h // ds)), resample=Image.Resampling.BILINEAR
    )
    paper = small.filter(ImageFilter.MaxFilter(size=5)).filter(ImageFilter.GaussianBlur(radius=4.5))
    field_img = paper.resize((w, h), resample=Image.Resampling.BILINEAR)
    field = np.asarray(field_img, dtype=np.float32) / 255.0
    return np.clip(field, 0.35, 1.0)


def estimate_psf_blur(base_rgb: np.ndarray) -> float:
    """Estimate mild camera softness from local Laplacian variance (conservative 0.08..0.48px so ink stays crisp)."""
    gray = 0.299 * base_rgb[..., 0] + 0.587 * base_rgb[..., 1] + 0.114 * base_rgb[..., 2]
    h, w = gray.shape
    sy0, sy1 = h // 6, max(h // 6 + 32, (5 * h) // 6)
    sx0, sx1 = w // 6, max(w // 6 + 32, (5 * w) // 6)
    patch = gray[sy0:sy1:2, sx0:sx1:2]
    if patch.shape[0] < 6 or patch.shape[1] < 6:
        return 0.12
    lap = (
        -4.0 * patch[1:-1, 1:-1]
        + patch[:-2, 1:-1]
        + patch[2:, 1:-1]
        + patch[1:-1, :-2]
        + patch[1:-1, 2:]
    )
    var = float(np.var(lap))
    if var >= 0.004:
        return 0.08
    if var <= 0.0004:
        return 0.45
    t = (math.log10(var) - math.log10(0.0004)) / (math.log10(0.004) - math.log10(0.0004))
    return round(0.45 - 0.37 * max(0.0, min(1.0, t)), 3)


def composite_ink_layers(
    base_image: Image.Image,
    rendered_layers: list[tuple[np.ndarray, PenPresetConfig]],
    config: CompositorConfig,
) -> tuple[Image.Image, Image.Image]:
    """Composite rendered RGBA ink layers onto base_image with crisp Beer-Lambert / Multiply ink absorption."""
    is_transparent_base = base_image.mode == "RGBA" and np.asarray(base_image)[..., 3].max() == 0
    w, h = base_image.size

    ink_rgb = np.zeros((h, w, 3), dtype=np.float32)
    ink_a = np.zeros((h, w), dtype=np.float32)
    for rgba, _pen in rendered_layers:
        la = np.clip(rgba[..., 3] * config.ink_strength, 0.0, 1.0)
        lrgb = rgba[..., :3]
        out_a = la + ink_a * (1.0 - la)
        denom = np.maximum(out_a, 1e-6)
        ink_rgb = (lrgb * la[..., None] + ink_rgb * (ink_a * (1.0 - la))[..., None]) / denom[..., None]
        ink_a = out_a

    pure_ink_u8 = np.zeros((h, w, 4), dtype=np.uint8)
    pure_ink_u8[..., :3] = np.clip(ink_rgb * 255.0, 0, 255).astype(np.uint8)
    pure_ink_u8[..., 3] = np.clip(ink_a * 255.0, 0, 255).astype(np.uint8)
    pure_ink_img = Image.fromarray(pure_ink_u8, mode="RGBA")

    if is_transparent_base:
        return pure_ink_img.copy(), pure_ink_img

    base_rgb = np.asarray(base_image.convert("RGB"), dtype=np.float32) / 255.0
    illum = estimate_illumination_field(base_rgb) if config.enable_illumination else np.ones_like(base_rgb)
    psf_px = config.psf_blur_px if config.psf_blur_px is not None else (
        estimate_psf_blur(base_rgb) if config.enable_psf_match else 0.0
    )

    paper_tex: np.ndarray | None = None
    if config.enable_paper_grain:
        blur_base = np.asarray(
            base_image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.5)),
            dtype=np.float32,
        ) / 255.0
        hp = (base_rgb - blur_base).mean(axis=-1)
        paper_tex = np.clip(1.0 + hp * 1.4, 0.82, 1.10)

    canvas = base_rgb.copy()
    for rgba, pen in rendered_layers:
        la = np.clip(rgba[..., 3] * config.ink_strength, 0.0, 1.0)
        nz_ys, nz_xs = np.nonzero(la > 0.005)
        if nz_ys.size == 0:
            continue
        pad = max(3, int(math.ceil(psf_px * 3)) + 2)
        y0 = max(0, int(nz_ys.min()) - pad)
        y1 = min(h, int(nz_ys.max()) + pad + 1)
        x0 = max(0, int(nz_xs.min()) - pad)
        x1 = min(w, int(nz_xs.max()) + pad + 1)

        roi_a = la[y0:y1, x0:x1]
        if psf_px > 0.14:
            roi_a_img = Image.fromarray((roi_a * 255.0).astype(np.uint8), mode="L").filter(
                ImageFilter.GaussianBlur(radius=psf_px)
            )
            roi_a = np.asarray(roi_a_img, dtype=np.float32) / 255.0

        if paper_tex is not None and pen.pen_type != "highlighter":
            roi_a = np.clip(roi_a * paper_tex[y0:y1, x0:x1], 0.0, 1.0)

        roi_ink = rgba[y0:y1, x0:x1, :3]
        roi_illum = illum[y0:y1, x0:x1]
        roi_bg = canvas[y0:y1, x0:x1]
        a3 = roi_a[..., None]

        if pen.blend_mode == "multiply":
            if pen.pen_type == "highlighter":
                lit_dye = np.clip(roi_ink * (0.25 + 0.75 * roi_illum), 0.0, 1.0)
                canvas[y0:y1, x0:x1] = np.clip(roi_bg * ((1.0 - a3) + a3 * lit_dye), 0.0, 1.0)
            else:
                # Crisp physical Beer-Lambert ink absorption preserving rich ink contrast
                lit_ink = roi_ink * roi_illum
                bg_rel = np.clip(roi_bg / np.maximum(roi_illum, 0.25), 0.0, 1.05)
                absorbed = roi_bg * (1.0 - a3) + (lit_ink * (0.25 + 0.75 * bg_rel)) * a3
                canvas[y0:y1, x0:x1] = np.clip(absorbed, 0.0, 1.0)
        else:
            canvas[y0:y1, x0:x1] = np.clip(roi_bg * (1.0 - a3) + roi_ink * a3, 0.0, 1.0)

    if config.photo_look == "photo":
        # Subtle real handheld phone lighting gradient + gentle shadow corner (zero pixel shift -> masks stay 100% locked!)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = xx / max(1, w - 1)
        yn = yy / max(1, h - 1)
        # Warm desk lamp from top-left + mild shadow toward bottom-right
        light = 1.03 - 0.13 * (0.55 * xn + 0.45 * yn)
        # Subtle warm-to-cool tint across illumination falloff
        tint = np.stack([
            light * (1.015 - 0.02 * xn),
            light,
            light * (0.985 + 0.02 * yn),
        ], axis=-1)
        rng_cam = np.random.default_rng(7919)
        sensor_noise = rng_cam.normal(0.0, 0.007, size=canvas.shape).astype(np.float32)
        canvas = np.clip(canvas * tint + sensor_noise, 0.0, 1.0)
    elif config.photo_look == "scan":
        # High-contrast bright scanner / CamScanner look
        canvas = np.clip((canvas - 0.06) / 0.88, 0.0, 1.0)

    comp_img = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    return comp_img, pure_ink_img


def solve_homography(
    src_quad: list[tuple[float, float]],
    dst_quad: list[tuple[float, float]],
) -> np.ndarray:
    A = []
    b = []
    for (x, y), (u, v) in zip(src_quad, dst_quad):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)


def warp_trajectories_perspective(
    trajectories: list[StrokeTrajectory],
    src_bbox_px: tuple[float, float, float, float],
    dst_quad_px: list[tuple[float, float]],
    canvas_w: int,
    canvas_h: int,
) -> list[StrokeTrajectory]:
    if len(dst_quad_px) != 4:
        return trajectories
    x1, y1, x2, y2 = src_bbox_px
    src_quad = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    try:
        H = solve_homography(src_quad, dst_quad_px)
    except np.linalg.LinAlgError:
        return trajectories

    inv_w = 1000.0 / max(1, canvas_w)
    inv_h = 1000.0 / max(1, canvas_h)
    warped: list[StrokeTrajectory] = []
    for st in trajectories:
        new_px: list[list[float]] = []
        new_norm: list[list[float]] = []
        for pt in st.points_px:
            vec = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
            w_val = vec[2] if abs(vec[2]) > 1e-8 else 1.0
            nx, ny = float(vec[0] / w_val), float(vec[1] / w_val)
            new_px.append([round(nx, 2), round(ny, 2), pt[2], pt[3]])
            new_norm.append([round(nx * inv_w, 2), round(ny * inv_h, 2), pt[2], pt[3]])
        xs, ys = [p[0] for p in new_px], [p[1] for p in new_px]
        warped.append(
            st.model_copy(
                update={
                    "points_px": new_px,
                    "points_norm": new_norm,
                    "bbox_px": [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)],
                    "bbox_norm": [
                        round(min(xs) * inv_w, 2),
                        round(min(ys) * inv_h, 2),
                        round(max(xs) * inv_w, 2),
                        round(max(ys) * inv_h, 2),
                    ],
                }
            )
        )
    return warped
