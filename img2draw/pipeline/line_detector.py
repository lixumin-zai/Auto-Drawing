"""Adaptive multi-line text region detector for arbitrary mixed printed + handwritten images.

Handles light paper scans, phone photos with illumination gradients, and dark-mode tablet canvases!
Also cleanly detects when an input image is already a single-line crop (no over-splitting).
"""
from __future__ import annotations

from typing import Any
import numpy as np
from PIL import Image, ImageFilter


def estimate_background_rgb(img: Image.Image) -> tuple[int, int, int]:
    """Estimate dominant paper/canvas background RGB color from image border + median."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    border = np.concatenate([
        arr[0, :, :],
        arr[-1, :, :],
        arr[:, 0, :],
        arr[:, -1, :],
    ], axis=0)
    med = np.median(border, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def compute_foreground_ink_mask(img: Image.Image) -> np.ndarray:
    """Compute a clean illumination-invariant binary foreground ink mask `(H, W)` bool."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    bg_rgb = estimate_background_rgb(img)
    bg_luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    is_dark_bg = bg_luma < 110.0

    # Local illumination background via blurred downsampled estimate
    h, w = gray.shape
    ds = max(1, min(h, w) // 64)
    small = Image.fromarray(gray.astype(np.uint8), mode="L").resize(
        (max(8, w // ds), max(8, h // ds)), resample=Image.Resampling.BILINEAR
    )
    if is_dark_bg:
        bg_est = small.filter(ImageFilter.MinFilter(size=5)).filter(ImageFilter.GaussianBlur(radius=3.5))
    else:
        bg_est = small.filter(ImageFilter.MaxFilter(size=5)).filter(ImageFilter.GaussianBlur(radius=3.5))
    bg_full = np.asarray(bg_est.resize((w, h), resample=Image.Resampling.BILINEAR), dtype=np.float32)

    diff = (gray - bg_full) if is_dark_bg else (bg_full - gray)
    # Also detect colored ink (e.g. blue/red pen) whose chroma differs strongly from background
    bg_arr = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    color_dist = np.linalg.norm(rgb - bg_arr, axis=-1)

    thr = max(24.0, float(np.percentile(diff, 92)) * 0.42)
    mask = (diff > thr) | (color_dist > 52.0)
    return mask


def detect_text_lines(
    img: Image.Image,
    *,
    min_line_height: int = 12,
    pad_x: int = 16,
    pad_y: int = 12,
) -> list[tuple[int, int, int, int]]:
    """Detect ordered `[x1, y1, x2, y2]` text-line crops across an entire image (top-to-bottom).

    If the image already has a wide single-line aspect ratio (e.g. `H <= 140` and `W / H >= 2.2`),
    returns the full image directly as a single line.
    """
    w, h = img.size
    if h <= 145 and (w / max(1.0, h)) >= 2.2:
        return [(0, 0, w, h)]

    mask = compute_foreground_ink_mask(img)
    if int(mask.sum()) < 20:
        return [(0, 0, w, h)]

    # Remove single-pixel salt noise via horizontal projection threshold
    row_counts = mask.sum(axis=1)
    row_thr = max(3, int(w * 0.004))
    active_rows = row_counts >= row_thr

    # Close tiny vertical gaps (e.g. dots on i, top strokes of Chinese chars, underlines)
    gap_tol = max(4, int(h * 0.010))
    runs: list[tuple[int, int]] = []
    in_run = False
    y0 = 0
    for y in range(h):
        if active_rows[y] and not in_run:
            y0 = y
            in_run = True
        elif not active_rows[y] and in_run:
            runs.append((y0, y - 1))
            in_run = False
    if in_run:
        runs.append((y0, h - 1))

    # Merge nearby vertical runs belonging to the same text line
    merged: list[tuple[int, int]] = []
    for r0, r1 in runs:
        if merged and (r0 - merged[-1][1]) <= gap_tol:
            merged[-1] = (merged[-1][0], r1)
        else:
            merged.append((r0, r1))

    # Filter out thin divider rules and expand into clean tight line boxes
    boxes: list[tuple[int, int, int, int]] = []
    for r0, r1 in merged:
        lh = r1 - r0 + 1
        if lh < min_line_height:
            continue
        band = mask[r0:r1 + 1, :]
        col_counts = band.sum(axis=0)
        xs = np.where(col_counts >= 1)[0]
        if len(xs) < 4:
            continue
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(w, int(xs.max()) + 1 + pad_x)
        # Skip pure thin horizontal divider lines spanning full width with tiny height
        if lh <= 6 and (x1 - x0) > w * 0.65:
            continue
        y_top = max(0, r0 - pad_y)
        y_bot = min(h, r1 + 1 + pad_y)
        boxes.append((x0, y_top, x1, y_bot))

    if not boxes:
        return [(0, 0, w, h)]
    return boxes


def pad_crop_to_roi(
    crop: Image.Image,
    roi_width: int = 512,
    roi_height: int = 96,
    bg_rgb: tuple[int, int, int] | None = None,
) -> tuple[Image.Image, dict[str, float]]:
    """Resize `crop` preserving aspect ratio to fit cleanly inside `(roi_width, roi_height)` with
    natural paper background padding (left-aligned + vertically centered), returning mapping transform
    so predicted ROI coordinates map back to exact original crop pixel coordinates!
    """
    cw, ch = crop.size
    if bg_rgb is None:
        bg_rgb = estimate_background_rgb(crop)

    # Target active height ~74% of roi_height so ascenders/descenders match training distribution cleanly
    margin_x = 12
    avail_w = max(16, roi_width - margin_x * 2)
    avail_h = max(16, int(round(roi_height * 0.80)))

    scale = min(avail_w / max(1.0, cw), avail_h / max(1.0, ch))
    new_w = max(8, min(avail_w, int(round(cw * scale))))
    new_h = max(8, min(roi_height - 4, int(round(ch * scale))))
    resized = crop.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (roi_width, roi_height), bg_rgb)
    off_x = margin_x
    off_y = max(2, (roi_height - new_h) // 2)
    canvas.paste(resized, (off_x, off_y))

    transform = {
        "scale_x": new_w / max(1.0, cw),
        "scale_y": new_h / max(1.0, ch),
        "off_x": float(off_x),
        "off_y": float(off_y),
        "crop_w": float(cw),
        "crop_h": float(ch),
    }
    return canvas, transform
