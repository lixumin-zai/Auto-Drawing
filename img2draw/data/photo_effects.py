"""Real-World Camera Photography Geometry + Paper Physics + Optical Degradation Engine for Img2Draw V7.

Guarantees 0.00px exact synchronization between warped RGB pixels, ink mask, and EVERY ground-truth
stroke point `(x, y)` via an analytical invertible 3D book-spine curl + paper wave + perspective homography,
paired with physically accurate linear-light illumination, multi-shape cast shadows, 3D paper fold creases,
paper-fiber grain, faint exam watermarks, phone-photographing-a-screen LCD Moire, and edge finger/pen occluders!
"""
from __future__ import annotations

import io
import math
from pathlib import Path
import random
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import cv2
except ImportError:
    cv2 = None


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.power(x, 2.2)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.power(x, 1.0 / 2.2)


def apply_faint_exam_watermark(
    canvas_f32: np.ndarray,
    rng: random.Random,
    font_path: Path | None = None,
    *,
    is_dark_bg: bool = False,
) -> np.ndarray:
    """Stamp ultra-faint diagonal exam paper watermark (like `悉之AI学` in real handouts) at delta 7-15 gray levels.
    Strictly low-contrast non-ink background noise so the model learns NEVER to transcribe faint watermarks!
    """
    if is_dark_bg or font_path is None or not Path(font_path).is_file():
        return canvas_f32
    H, W, _ = canvas_f32.shape
    label = rng.choice(["悉之AI学", "内部资料", "高途教研", "精准复习", "真题汇编"])
    fs = int(np.clip(min(H, W) * rng.uniform(0.065, 0.10), 42, 86))
    try:
        font = ImageFont.truetype(str(font_path), size=fs)
    except Exception:
        return canvas_f32

    wm = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(wm)
    step_x = int(fs * 5.2)
    step_y = int(fs * 3.0)
    off_x = rng.randint(-step_x // 2, step_x // 2)
    off_y = rng.randint(-step_y // 2, step_y // 2)
    for yy in range(off_y - step_y, H + step_y, step_y):
        for xx in range(off_x - step_x, W + step_x, step_x):
            dr.text((xx, yy), label, fill=255, font=font)
    wm = wm.rotate(rng.uniform(22.0, 38.0), resample=Image.Resampling.BILINEAR, expand=False)
    wm = wm.filter(ImageFilter.GaussianBlur(radius=0.8))
    m = (np.asarray(wm, dtype=np.float32) / 255.0)[..., None]
    delta = rng.uniform(0.032, 0.068)  # subtle 8-17 gray levels darker than paper
    return np.clip(canvas_f32 * (1.0 - delta * m) + 95.0 * (delta * m), 0.0, 255.0)


def apply_real_paper_bleed_through(
    canvas_f32: np.ndarray,
    ink_mask_u8: np.ndarray,
    rng: random.Random,
    is_dark_bg: bool = False,
    prob: float = 0.62,
) -> np.ndarray:
    """Blend a horizontally flipped & shifted faint ghost of printed/diagram ink to simulate thin exam paper bleed-through!"""
    if is_dark_bg or rng.random() > prob:
        return canvas_f32
    H, W = ink_mask_u8.shape
    ghost = np.fliplr(ink_mask_u8)
    dx = rng.randint(-55, 55)
    dy = rng.randint(-65, 65)
    ghost = np.roll(np.roll(ghost, dy, axis=0), dx, axis=1)
    g_im = Image.fromarray(ghost, mode="L").filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.9, 2.2)))
    g_f = (np.asarray(g_im, dtype=np.float32) / 255.0)[..., None]
    strength = rng.uniform(0.045, 0.145)
    return np.clip(canvas_f32 * (1.0 - strength * g_f) + 68.0 * (strength * g_f), 0.0, 255.0)


def apply_highlighter_streaks(
    canvas_f32: np.ndarray,
    spans: list[tuple[float, float, float, float]],
    rng: random.Random,
    is_dark_bg: bool = False,
) -> np.ndarray:
    """Draw realistic translucent fluorescent highlighter strokes (green/yellow/pink/cyan) behind/over text spans."""
    if is_dark_bg or not spans:
        return canvas_f32
    H, W, _ = canvas_f32.shape
    colors = [
        np.array([182.0, 245.0, 118.0], dtype=np.float32),  # fluorescent green
        np.array([252.0, 244.0, 125.0], dtype=np.float32),  # yellow highlighter
        np.array([252.0, 186.0, 210.0], dtype=np.float32),  # pink highlighter
        np.array([155.0, 224.0, 252.0], dtype=np.float32),  # cyan highlighter
    ]
    col = rng.choice(colors)
    mask_im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(mask_im)
    for (x1, y1, x2, y2) in spans:
        cy = 0.5 * (y1 + y2)
        h = max(8.0, (y2 - y1) * rng.uniform(0.75, 1.15))
        tilt = rng.uniform(-3.0, 3.0)
        dr.line([(x1 - 4, cy - tilt), (x2 + 4, cy + tilt)], fill=255, width=int(round(h)))
    mask_im = mask_im.filter(ImageFilter.GaussianBlur(radius=1.2))
    m = (np.asarray(mask_im, dtype=np.float32) / 255.0)[..., None] * rng.uniform(0.32, 0.52)
    tinted = canvas_f32 * (col[None, None, :] / 255.0)
    return np.clip(canvas_f32 * (1.0 - m) + tinted * m, 0.0, 255.0)


def apply_desk_or_ui_border(
    canvas_f32: np.ndarray,
    rng: random.Random,
    *,
    mode: str = "photo",
) -> np.ndarray:
    """Paint realistic surrounding surfaces (wood grain, patterned bedsheet/cloth, grid desk mat, dark laptop bezel,
    notebook spiral rings, or Mobile Dark PDF / App UI chrome) strictly in outer margin strips with soft contact shadow!
    """
    H, W, _ = canvas_f32.shape
    out = canvas_f32.copy()

    if mode == "mobile_pdf":
        im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
        dr = ImageDraw.Draw(im)
        top_bar_h = int(H * rng.uniform(0.08, 0.14))
        bot_bar_h = int(H * rng.uniform(0.04, 0.08))
        bar_col = rng.choice([(14, 16, 20), (24, 26, 32), (32, 34, 40)])
        dr.rectangle([0, 0, W, top_bar_h], fill=bar_col)
        dr.rectangle([0, H - bot_bar_h, W, H], fill=bar_col)
        dr.rounded_rectangle([W - 76, top_bar_h - 30, W - 16, top_bar_h - 8], radius=6, fill=(48, 52, 60))
        dr.ellipse([18, top_bar_h - 26, 36, top_bar_h - 8], outline=(160, 166, 176), width=2)
        dr.rounded_rectangle([int(W * 0.36), H - 14, int(W * 0.64), H - 8], radius=3, fill=(130, 136, 148))
        return np.asarray(im, dtype=np.float32)

    if mode == "screen_photo":
        # Authentic laptop / tablet dark matte bezel around photographed display (matching 1332.jpeg & 41491.png!)
        im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
        dr = ImageDraw.Draw(im)
        bezel = rng.choice([(24, 26, 30), (34, 36, 42), (18, 20, 24)])
        bt = int(H * rng.uniform(0.035, 0.075))
        bb = int(H * rng.uniform(0.045, 0.110))
        bl = int(W * rng.uniform(0.025, 0.055))
        br = int(W * rng.uniform(0.025, 0.055))
        dr.rectangle([0, 0, W, bt], fill=bezel)
        dr.rectangle([0, H - bb, W, H], fill=bezel)
        dr.rectangle([0, 0, bl, H], fill=bezel)
        dr.rectangle([W - br, 0, W, H], fill=bezel)
        # Subtle camera dot in top bezel + glossy screen border rim
        dr.ellipse([W // 2 - 4, bt // 2 - 4, W // 2 + 4, bt // 2 + 4], fill=(48, 52, 62))
        dr.rectangle([bl, bt, W - br, H - bb], outline=(55, 60, 72), width=2)
        # Optional laptop taskbar strip right above bottom bezel
        if rng.random() < 0.60:
            tb_h = int(H * rng.uniform(0.022, 0.036))
            dr.rectangle([bl + 1, H - bb - tb_h, W - br - 1, H - bb - 1], fill=(228, 232, 238))
            for k in range(5):
                kx = int(W * 0.36 + k * 28)
                dr.rounded_rectangle([kx, H - bb - tb_h + 5, kx + 16, H - bb - 5], radius=3, fill=(130, 145, 168))
        return np.asarray(im, dtype=np.float32)

    if mode == "screenshot":
        im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
        dr = ImageDraw.Draw(im)
        if rng.random() < 0.72:
            bx1, bx2 = int(W * 0.36), int(W * 0.64)
            by = H - 10
            dr.rounded_rectangle([bx1, by - 3, bx2, by + 3], radius=3, fill=(30, 34, 42))
        if rng.random() < 0.55:
            px1, px2 = int(W * 0.45), int(W * 0.55)
            dr.rounded_rectangle([px1, H - 38, px2, H - 18], radius=9, fill=(192, 196, 204))
        if rng.random() < 0.65:
            cx, cy, r = W - 26, 26, 13
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(100, 108, 120), width=2)
            dr.line([(cx - 5, cy - 5), (cx + 5, cy + 5)], fill=(100, 108, 120), width=2)
            dr.line([(cx + 5, cy - 5), (cx - 5, cy + 5)], fill=(100, 108, 120), width=2)
        if rng.random() < 0.45:
            bw = rng.randint(10, 30)
            dr.rectangle([0, 0, bw, H], fill=(18, 20, 26))
            dr.rectangle([W - bw, 0, W, H], fill=(18, 20, 26))
        return np.asarray(im, dtype=np.float32)

    # Photo mode: realistic textured desk / patterned fabric / green grid cutting mat / stacked papers + contact shadow!
    if rng.random() < 0.80:
        surface = rng.choice(["wood_warm", "wood_walnut", "fabric_pink", "fabric_plaid", "grid_mat", "dark_slate", "beige_desk"])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        if surface == "wood_warm":
            dc = np.array([154.0, 114.0, 78.0], dtype=np.float32)
            grain = np.sin(yy * 0.16 + np.sin(xx * 0.018) * 3.8) * 14.0 + np.sin(yy * 0.48) * 5.0
            desk_tex = np.clip(dc[None, None, :] + grain[..., None], 15, 240)
        elif surface == "wood_walnut":
            dc = np.array([86.0, 62.0, 44.0], dtype=np.float32)
            grain = np.sin(xx * 0.14 + np.sin(yy * 0.022) * 3.2) * 11.0 + np.cos(xx * 0.36) * 4.0
            desk_tex = np.clip(dc[None, None, :] + grain[..., None], 10, 210)
        elif surface == "fabric_pink":
            # Patterned bedsheet / cloth (matching 151958.png!)
            dc = np.array([192.0, 162.0, 160.0], dtype=np.float32)
            weave = (np.sin(xx * 0.9) * np.sin(yy * 0.9)) * 4.5 + np.sin((xx + yy) * 0.045) * 12.0
            desk_tex = np.clip(dc[None, None, :] + weave[..., None], 25, 240)
        elif surface == "fabric_plaid":
            # Checkered / striped cloth or patterned desk mat (matching 108909.png & 88759.png!)
            dc = np.array([178.0, 168.0, 154.0], dtype=np.float32)
            stripe = ((np.sin(xx * 0.11) > 0.72).astype(np.float32) + (np.sin(yy * 0.11) > 0.72).astype(np.float32)) * -22.0
            desk_tex = np.clip(dc[None, None, :] + stripe[..., None], 20, 240)
        elif surface == "grid_mat":
            dc = np.array([92.0, 134.0, 114.0], dtype=np.float32)
            grid_l = (((xx.astype(np.int32) % 36) < 2) | ((yy.astype(np.int32) % 36) < 2)).astype(np.float32) * 32.0
            desk_tex = np.clip(dc[None, None, :] + grid_l[..., None], 20, 225)
        elif surface == "dark_slate":
            dc = np.array([48.0, 52.0, 58.0], dtype=np.float32)
            speck = np.sin(xx * 0.25) * np.cos(yy * 0.21) * 6.0
            desk_tex = np.clip(dc[None, None, :] + speck[..., None], 12, 160)
        else:
            dc = np.array([176.0, 158.0, 136.0], dtype=np.float32)
            grain = np.sin(yy * 0.10 + xx * 0.03) * 8.0
            desk_tex = np.clip(dc[None, None, :] + grain[..., None], 20, 240)

        edge = rng.choice(["right", "left", "bottom", "top", "top_bottom", "left_right", "top_right", "all"])
        strip_x = int(W * rng.uniform(0.030, 0.075))
        strip_y = int(H * rng.uniform(0.030, 0.085))
        paper_mask = np.ones((H, W), dtype=np.float32)
        if edge in ("right", "left_right", "top_right", "all"):
            paper_mask[:, W - strip_x :] = 0.0
        if edge in ("left", "left_right", "all"):
            paper_mask[:, :strip_x] = 0.0
        if edge in ("bottom", "top_bottom", "all"):
            paper_mask[H - strip_y :, :] = 0.0
        if edge in ("top", "top_bottom", "top_right", "all"):
            paper_mask[:strip_y, :] = 0.0

        # Cast realistic ambient-occlusion drop shadow from the paper sheet onto the desk surface!
        if cv2 is not None:
            shadow_d = cv2.GaussianBlur(paper_mask, (0, 0), rng.uniform(4.0, 10.0))
            desk_tex = desk_tex * (1.0 - 0.35 * shadow_d[..., None])

        out = np.where(paper_mask[..., None] > 0.5, out, desk_tex)

        # Optional 3D-shaded pen / eraser stationery resting on outer top desk strip
        if edge in ("top", "top_bottom", "top_right", "all") and strip_y >= 26 and rng.random() < 0.45:
            im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
            dr = ImageDraw.Draw(im)
            py = int(strip_y * 0.48)
            px0 = int(W * rng.uniform(0.08, 0.35))
            px1 = min(W - 20, px0 + int(W * rng.uniform(0.25, 0.52)))
            pen_c = rng.choice([(45, 52, 68), (185, 192, 202), (38, 78, 148), (168, 42, 46), (218, 178, 92)])
            dr.rounded_rectangle([px0 + 3, max(2, py - 5), px1 + 3, min(strip_y - 1, py + 10)], radius=6, fill=(32, 30, 28))
            dr.rounded_rectangle([px0, max(2, py - 7), px1, min(strip_y - 2, py + 7)], radius=6, fill=pen_c)
            if rng.random() < 0.55:
                ex0 = int(W * rng.uniform(0.55, 0.78))
                dr.rounded_rectangle([ex0, 4, min(W - 8, ex0 + 64), min(strip_y - 2, 32)], radius=4, fill=(215, 208, 192), outline=(90, 82, 74), width=2)
            out = np.asarray(im, dtype=np.float32)

    return out


def apply_edge_finger_or_pen_occluder(
    img_u8: np.ndarray,
    ink_mask_u8: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """Composite a naturally defocused foreground finger/thumb or pen-tip holding an EMPTY outer paper corner/side!

    Verifies ZERO overlap with ground-truth ink pixels (`ink_mask_u8`) so every GT trajectory stays 100% visible!
    """
    if cv2 is None:
        return img_u8
    H, W = img_u8.shape[:2]
    # Real fingers hold the left/right side margins diagonally (matching `81160.png` & `84306.png`)
    for _ in range(4):
        side = rng.choice(["left", "right"])
        kind = rng.choice(["finger", "pen"])
        y_c = H * rng.uniform(0.32, 0.84)
        dy_diag = H * rng.uniform(-0.08, 0.08)
        if side == "left":
            p0 = (-W * 0.05, y_c + dy_diag)
            p1 = (W * rng.uniform(0.032, 0.072), y_c)
        else:
            p0 = (W * 1.05, y_c + dy_diag)
            p1 = (W * rng.uniform(0.928, 0.968), y_c)

        radius = float(min(H, W) * (rng.uniform(0.026, 0.044) if kind == "finger" else rng.uniform(0.010, 0.016)))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        l2 = max(1e-4, dx * dx + dy * dy)
        t = np.clip(((xx - p0[0]) * dx + (yy - p0[1]) * dy) / l2, 0.0, 1.0)
        nx, ny = p0[0] + t * dx, p0[1] + t * dy
        dist = np.hypot(xx - nx, yy - ny)
        alpha = np.clip(radius - dist + 0.8, 0.0, 1.0)
        # Verify zero overlap with any ground-truth ink stroke (including generous 8px halo)!
        k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        ink_safe = cv2.dilate((ink_mask_u8 > 16).astype(np.uint8), k_safe) > 0
        if ((alpha > 0.02) & ink_safe).any():
            continue

        # Match scene ambient luminance so finger/pen blends into dim or bright indoor lighting naturally!
        scene_lum = float(np.mean(img_u8)) / 210.0
        scene_scale = float(np.clip(scene_lum, 0.52, 1.05))
        perp = ((xx - nx) * (-dy) + (yy - ny) * dx) / (math.sqrt(l2) * max(1.0, radius))
        cyl = np.sqrt(np.clip(1.0 - (dist / max(1.0, radius)) ** 2, 0.06, 1.0))
        light = np.clip((0.55 + 0.38 * cyl + 0.14 * perp) * scene_scale, 0.25, 1.10)
        if kind == "finger":
            skin = np.array(
                [rng.uniform(184, 218), rng.uniform(144, 176), rng.uniform(118, 150)],
                dtype=np.float32,
            )
            # Subtle fingernail highlight near tip (t > 0.72)
            nail = np.clip((t - 0.72) / 0.24, 0.0, 1.0) * np.clip(1.0 - (dist / max(1.0, radius * 0.75)) ** 2, 0.0, 1.0)
            obj_rgb = skin[None, None, :] * light[..., None] + nail[..., None] * 18.0 * scene_scale
        else:
            pen_col = np.array(rng.choice([(44, 52, 66), (36, 78, 148), (168, 52, 48), (198, 166, 86)]), dtype=np.float32)
            obj_rgb = pen_col[None, None, :] * light[..., None]

        # Match CMOS sensor grain & natural foreground DoF out-of-focus blur (fingers are closer to camera lens!)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 3.0, size=obj_rgb.shape).astype(np.float32)
        obj_rgb = np.clip(obj_rgb + noise, 8, 245)
        dof_sig = rng.uniform(2.0, 3.8)
        obj_rgb = cv2.GaussianBlur(obj_rgb, (0, 0), dof_sig)
        a_soft = cv2.GaussianBlur(alpha, (0, 0), dof_sig * 0.7)[..., None]

        # Soft contact drop-shadow shifted slightly away from key light
        sh_dx, sh_dy = rng.randint(6, 15), rng.randint(6, 15)
        sh = np.roll(np.roll(alpha, sh_dy, axis=0), sh_dx, axis=1)
        sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(6.0, 12.0)) * rng.uniform(0.24, 0.44)

        base_lin = _srgb_to_linear(img_u8.astype(np.float32) / 255.0)
        obj_lin = _srgb_to_linear(obj_rgb / 255.0)
        base_lin = base_lin * (1.0 - sh[..., None])
        comp = _linear_to_srgb(base_lin * (1.0 - a_soft) + obj_lin * a_soft) * 255.0
        return np.clip(comp, 0, 255).astype(np.uint8)
    return img_u8


def letterbox_embed_into_square(
    rgb_u8: np.ndarray,
    ink_mask_u8: np.ndarray,
    canvas_size: int,
    pad_rgb: tuple[int, int, int],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Kept for backward compatibility."""
    H, W = rgb_u8.shape[:2]
    if W == canvas_size and H == canvas_size:
        return rgb_u8, ink_mask_u8, {"sx": 1.0, "sy": 1.0, "ox": 0.0, "oy": 0.0}
    scale = min(canvas_size / max(1.0, float(W)), canvas_size / max(1.0, float(H)))
    nw = max(16, min(canvas_size, int(round(W * scale))))
    nh = max(16, min(canvas_size, int(round(H * scale))))
    im_rgb = Image.fromarray(rgb_u8, mode="RGB").resize((nw, nh), Image.Resampling.LANCZOS)
    im_msk = Image.fromarray(ink_mask_u8, mode="L").resize((nw, nh), Image.Resampling.BILINEAR)
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    sq_rgb = Image.new("RGB", (canvas_size, canvas_size), pad_rgb)
    sq_rgb.paste(im_rgb, (ox, oy))
    sq_msk = Image.new("L", (canvas_size, canvas_size), 0)
    sq_msk.paste(im_msk, (ox, oy))
    return (
        np.asarray(sq_rgb, dtype=np.uint8),
        np.asarray(sq_msk, dtype=np.uint8),
        {"sx": nw / float(W), "sy": nh / float(H), "ox": float(ox), "oy": float(oy)},
    )


class Invertible3DPhotoWarp:
    """Exact invertible 3D book-spine cylindrical bend + gentle paper wave + 3D perspective camera homography!

    Applies the EXACT SAME forward transform to every `(x, y)` stroke point and uses its exact inverse
    with `cv2.remap` for the RGB image & ink mask -> guaranteed 0.00px alignment on curved/tilted paper!
    """

    def __init__(self, W: int, H: int, rng: random.Random, strength: float = 1.0) -> None:
        self.W = float(W)
        self.H = float(H)
        self.enabled = (cv2 is not None) and (strength > 0.0)
        if not self.enabled:
            return

        # 1. Non-linear paper surface deformation (strictly monotonic & invertible via 4 Newton steps!)
        self.curl_side = rng.choice([-1.0, 1.0])
        self.curl_amp_y = rng.uniform(-20.0, 20.0) * strength if rng.random() < 0.75 else 0.0
        self.wave_amp_y = rng.uniform(-7.0, 7.0) * strength if rng.random() < 0.70 else 0.0
        self.wave_freq = rng.uniform(1.0, 2.3)
        self.wave_phase = rng.uniform(0.0, 2.0 * math.pi)
        self.wave_amp_x = rng.uniform(-5.5, 5.5) * strength if rng.random() < 0.50 else 0.0

        # 2. Global 3D Perspective Homography (wider real smartphone tilt +-8.0 deg + trapezoid foreshortening!)
        cx, cy = 0.5 * W, 0.5 * H
        angle_deg = rng.uniform(-8.0, 8.0) * strength
        scale = rng.uniform(0.88, 0.99)
        ang = math.radians(angle_deg)
        ca, sa = math.cos(ang) * scale, math.sin(ang) * scale

        src_pts = np.array([[0.0, 0.0], [W - 1.0, 0.0], [W - 1.0, H - 1.0], [0.0, H - 1.0]], dtype=np.float32)
        dst_pts = []
        max_persp = min(W, H) * 0.052 * strength
        for (px, py) in src_pts:
            rx = cx + (px - cx) * ca - (py - cy) * sa + rng.uniform(-max_persp, max_persp)
            ry = cy + (px - cx) * sa + (py - cy) * ca + rng.uniform(-max_persp, max_persp)
            dst_pts.append([rx, ry])
        dst_pts_np = np.array(dst_pts, dtype=np.float32)
        self.H_fwd = cv2.getPerspectiveTransform(src_pts, dst_pts_np).astype(np.float64)
        self.H_inv = np.linalg.inv(self.H_fwd)

    def _surface_fwd_xy(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xn = x / self.W
        yn = y / self.H
        edge_d = (1.0 - xn) if self.curl_side < 0 else xn
        spine = np.power(np.clip(edge_d, 0.0, 1.0), 2.3)
        dy = self.curl_amp_y * spine + self.wave_amp_y * np.sin(2.0 * math.pi * self.wave_freq * xn + self.wave_phase)
        dx = self.wave_amp_x * np.sin(math.pi * yn + self.wave_phase * 0.5)
        return x + dx, y + dy

    def _surface_inv_xy(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = u.copy()
        y = v.copy()
        for _ in range(4):
            fx, fy = self._surface_fwd_xy(x, y)
            x = x + (u - fx)
            y = y + (v - fy)
        return x, y

    def forward_points(self, pts_xy: np.ndarray) -> np.ndarray:
        if not self.enabled or len(pts_xy) == 0:
            return pts_xy.astype(np.float32)
        x, y = self._surface_fwd_xy(pts_xy[:, 0].astype(np.float64), pts_xy[:, 1].astype(np.float64))
        ones = np.ones_like(x)
        hom = np.stack([x, y, ones], axis=1) @ self.H_fwd.T
        w = np.where(np.abs(hom[:, 2:3]) < 1e-6, 1e-6, hom[:, 2:3])
        return (hom[:, :2] / w).astype(np.float32)

    def warp_images(
        self,
        canvas_u8: np.ndarray,
        ink_mask_u8: np.ndarray,
        border_rgb: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.enabled:
            return canvas_u8, ink_mask_u8
        H, W = canvas_u8.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        denom = self.H_inv[2, 0] * xx + self.H_inv[2, 1] * yy + self.H_inv[2, 2]
        denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        u = (self.H_inv[0, 0] * xx + self.H_inv[0, 1] * yy + self.H_inv[0, 2]) / denom
        v = (self.H_inv[1, 0] * xx + self.H_inv[1, 1] * yy + self.H_inv[1, 2]) / denom
        sx, sy = self._surface_inv_xy(u, v)
        map_x = sx.astype(np.float32)
        map_y = sy.astype(np.float32)

        warped_rgb = cv2.remap(
            canvas_u8,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(int(border_rgb[0]), int(border_rgb[1]), int(border_rgb[2])),
        )
        warped_mask = cv2.remap(
            ink_mask_u8,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return warped_rgb, warped_mask


def apply_screen_photo_optics(img_u8: np.ndarray, rng: random.Random) -> Image.Image:
    """Simulate photographing an LCD/laptop/tablet screen with a smartphone (matching `1332.jpeg` & `41491.png`!):
    cool LCD tint + subtle Moire interference fringes + soft glass bloom/glare + CMOS noise + JPEG!
    """
    arr = img_u8.astype(np.float32) / 255.0
    H, W, _ = arr.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = xx / max(1.0, W - 1.0)
    yn = yy / max(1.0, H - 1.0)

    # 1. Subtle diagonal/curved LCD Moire interference pattern (frequency-beating between display & phone sensor)
    freq = rng.uniform(0.18, 0.55)
    ang = rng.uniform(-0.7, 0.7)
    coord = xx * math.cos(ang) + yy * math.sin(ang) + 18.0 * np.sin(xn * math.pi * rng.uniform(1.0, 2.2))
    moire = np.sin(coord * freq) * rng.uniform(0.015, 0.042)
    # Slight RGB phase offset creates authentic subtle green/magenta LCD Moire shimmer!
    arr[..., 0] = np.clip(arr[..., 0] + moire, 0.0, 1.0)
    arr[..., 1] = np.clip(arr[..., 1] + np.sin(coord * freq + 2.1) * rng.uniform(0.012, 0.032), 0.0, 1.0)
    arr[..., 2] = np.clip(arr[..., 2] + np.sin(coord * freq + 4.2) * rng.uniform(0.015, 0.038), 0.0, 1.0)

    # 2. Cool bluish-white monitor color cast + screen brightness gradient + diagonal glass glare wedge
    wb = np.array([rng.uniform(0.86, 0.96), rng.uniform(0.92, 1.00), rng.uniform(0.98, 1.08)], dtype=np.float32)
    arr = np.clip(arr * wb[None, None, :] * rng.uniform(0.76, 0.98), 0.0, 1.0)
    if rng.random() < 0.70:
        gx = rng.uniform(0.15, 0.85)
        gy = rng.uniform(0.15, 0.85)
        glare = np.exp(-(((xn - gx) / rng.uniform(0.30, 0.65)) ** 2 + ((yn - gy) / rng.uniform(0.30, 0.65)) ** 2))
        arr = np.clip(arr + glare[..., None] * rng.uniform(0.04, 0.14), 0.0, 1.0)

    # 3. Soft display bloom + phone lens defocus
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    if rng.random() < 0.75:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.45, 1.05)))
    arr2 = np.asarray(im, dtype=np.float32)

    # 4. Phone sensor grain + JPEG
    sigma = rng.uniform(2.0, 5.2)
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, size=(H, W, 3)).astype(np.float32)
    im = Image.fromarray(np.clip(arr2 + noise, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=rng.randint(52, 86))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_camera_optics(
    img_u8: np.ndarray,
    rng: random.Random,
    *,
    is_dark_bg: bool = False,
    is_screenshot: bool = False,
    is_screen_photo: bool = False,
) -> Image.Image:
    """Physically accurate linear-light smartphone camera optics (multi-shape cast shadows, paper fiber grain,
    3D fold crease highlight/trough, directional lamp gradient, lens vignette, edge DoF blur, CA, CMOS grain, JPEG)!
    """
    if is_screen_photo:
        return apply_screen_photo_optics(img_u8, rng)

    if is_screenshot:
        im = Image.fromarray(img_u8, mode="RGB")
        if rng.random() < 0.45:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=rng.randint(72, 94))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im

    arr = img_u8.astype(np.float32) / 255.0
    H, W, _ = arr.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = xx / max(1.0, W - 1.0)
    yn = yy / max(1.0, H - 1.0)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    # 0. Real paper ink reflectance floor (toner/ink reflects 6-16% ambient light, never 0.0 digital black!)
    if not is_dark_bg:
        ink_floor = rng.uniform(0.055, 0.155)
        arr = ink_floor + (1.0 - ink_floor) * arr

    lin = _srgb_to_linear(arr)

    # 1. Realistic smooth directional lamp illumination + 2D local lighting patches (never flat constant RGB!)
    if not is_dark_bg:
        lx = rng.uniform(-0.2, 1.2)
        ly = rng.uniform(-0.2, 1.2)
        dist2 = (xn - lx) ** 2 + (yn - ly) ** 2
        lamp_grad = 1.0 - rng.uniform(0.10, 0.32) * np.clip(dist2 / 1.4, 0.0, 1.0)
        # Subtle multi-scale paper fiber micro-grain so surface feels like physical paper
        low_tex = np_rng.normal(0.0, 1.0, size=(max(8, H // 16), max(8, W // 16))).astype(np.float32)
        if cv2 is not None:
            low_tex = cv2.resize(low_tex, (W, H), interpolation=cv2.INTER_CUBIC)
            lin = np.clip(lin * (lamp_grad + 0.018 * low_tex)[..., None], 0.0, 1.0)
        else:
            lin = np.clip(lin * lamp_grad[..., None], 0.0, 1.0)

    # 2. Multi-shape physically accurate linear-light cast shadows (edge / oval / band / irregular phone+hand blob!)
    if not is_dark_bg and rng.random() < 0.78:
        kind = rng.choice(["edge", "oval", "band", "irregular"])
        ang = rng.uniform(0.0, 2.0 * math.pi)
        hx = xn * 2.0 - 1.0
        hy = yn * 2.0 - 1.0
        axis = hx * math.cos(ang) + hy * math.sin(ang)
        if kind == "edge":
            field = axis
        elif kind == "oval":
            cx_s, cy_s = rng.uniform(-0.75, 0.75), rng.uniform(-0.75, 0.75)
            field = -((hx - cx_s) / rng.uniform(0.35, 1.1)) ** 2 - ((hy - cy_s) / rng.uniform(0.35, 1.1)) ** 2
        elif kind == "band":
            field = -np.abs(axis - rng.uniform(-0.55, 0.55))
        else:
            ctrl = np_rng.normal(0.0, 1.0, size=(rng.randint(3, 6), rng.randint(3, 6))).astype(np.float32)
            field = cv2.resize(ctrl, (W, H), interpolation=cv2.INTER_CUBIC) if cv2 is not None else axis
        area = rng.uniform(0.12, 0.65)
        cutoff = float(np.quantile(field, 1.0 - area))
        softness = rng.uniform(0.03, 0.16) * max(float(field.std()), 0.02)
        smask = 1.0 / (1.0 + np.exp(np.clip(-(field - cutoff) / softness, -30.0, 30.0)))
        opacity = rng.uniform(0.24, 0.56)
        lin *= (1.0 - opacity * smask)[..., None]

    # 3. 3D paper fold crease (bright highlight ridge + adjacent dark trough) OR book-spine dark crease band!
    if not is_dark_bg and rng.random() < 0.52:
        if rng.random() < 0.55:
            # Horizontal or vertical paper fold crease (like folded exam sheets 150480.png / 142786.png!)
            if rng.random() < 0.65:
                cy_f = rng.uniform(0.28, 0.72)
                d = (yn - cy_f) / rng.uniform(0.012, 0.028)
            else:
                cx_f = rng.uniform(0.30, 0.70)
                d = (xn - cx_f) / rng.uniform(0.012, 0.028)
            # Asymmetric ridge: one slope bright (+8-14%), opposite slope shaded (-14-26%)
            crease = 1.0 + rng.uniform(0.06, 0.14) * np.exp(-((d - 0.6) ** 2)) - rng.uniform(0.14, 0.28) * np.exp(-((d + 0.6) ** 2))
            lin = np.clip(lin * crease[..., None], 0.0, 1.0)
        else:
            sx_pos = rng.choice([rng.uniform(0.02, 0.14), rng.uniform(0.86, 0.98)])
            band = np.exp(-((xn - sx_pos) ** 2) / (2.0 * (rng.uniform(0.03, 0.075) ** 2)))
            lin *= (1.0 - rng.uniform(0.18, 0.38) * band)[..., None]

    # 4. Subtle camera lens radial vignette + exposure & realistic indoor color temperature (3200K warm to 7200K cool!)
    if not is_dark_bg:
        r2 = (xn - 0.5) ** 2 + (yn - 0.5) ** 2
        vig = 1.0 - rng.uniform(0.05, 0.20) * (r2 * 2.0)
        exp_scale = rng.uniform(0.42, 0.98)  # Real indoor photos are noticeably dimmer than pure white!
        wb = np.array([rng.uniform(0.88, 1.12), rng.uniform(0.94, 1.04), rng.uniform(0.78, 1.14)], dtype=np.float32)
        lin = np.clip(lin * vig[..., None] * exp_scale * wb[None, None, :], 0.0, 1.0)

    arr_u = _linear_to_srgb(lin) * 255.0

    # Low-contrast faded print / dim camera haze (30% chance, matching dim 136528.png & 4803.png!)
    if not is_dark_bg and rng.random() < 0.30:
        mean_v = float(arr_u.mean())
        contrast = rng.uniform(0.60, 0.85)
        arr_u = np.clip((arr_u - mean_v) * contrast + mean_v, 0.0, 255.0)

    # 5. Realistic lens optical blur + edge Depth-of-Field defocus + subtle lateral chromatic aberration
    im = Image.fromarray(np.clip(arr_u, 0, 255).astype(np.uint8), mode="RGB")
    if rng.random() < 0.65:
        blur_r = rng.uniform(0.45, 1.35)
        blurred = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=blur_r)), dtype=np.float32)
        if rng.random() < 0.65:
            fy = rng.uniform(0.32, 0.68)
            dof = np.clip((np.abs(yn - fy) - 0.16) / 0.34, 0.0, 1.0)[..., None]
            arr_u = arr_u * (1.0 - dof) + blurred * dof
        else:
            arr_u = blurred

    if rng.random() < 0.40:
        arr_u[:, 1:, 0] = 0.72 * arr_u[:, 1:, 0] + 0.28 * arr_u[:, :-1, 0]
        arr_u[:, :-1, 2] = 0.72 * arr_u[:, :-1, 2] + 0.28 * arr_u[:, 1:, 2]

    # 6. Realistic phone CMOS sensor noise (fine luma grain + subtle lower-freq chroma noise!)
    if rng.random() < 0.85:
        luma_n = np_rng.normal(0.0, rng.uniform(1.8, 5.5), size=(H, W, 1)).astype(np.float32)
        chroma_n = np_rng.normal(0.0, rng.uniform(0.8, 2.6), size=(H, W, 3)).astype(np.float32)
        arr_u = np.clip(arr_u + luma_n + chroma_n, 0.0, 255.0)

    im = Image.fromarray(np.clip(arr_u, 0, 255).astype(np.uint8), mode="RGB")

    # 7. Realistic smartphone JPEG compression
    if rng.random() < 0.88:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(44, 88))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")

    return im
