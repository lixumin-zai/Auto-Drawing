"""Full-Image End-to-End Mixed Printed + Handwritten Synthetic Dataset Generator (Zero-Box, Zero-Line-Detector).

Generates `768 x 768` full-canvas training & validation images covering FOUR balanced real-world regimes:
1. 35% Full Multi-Line Exam / Worksheet Pages (4-7 lines, 35-90 chars, mixed printed + handwritten, `\n` breaks)
2. 30% Medium Multi-Line Paragraphs / Notes (2-4 lines, 12-45 chars, balanced full CJK + math + English vocab)
3. 20% Single-Line & Repeated-Char Stress Images (1 line, 3-20 chars, varied vertical positions & aspect padding)
4. 15% Giant / Wide-Span Characters & Titles (1-2 lines, 1-8 chars, `font_size = 75-210px`, strokes up to 380px wide!)

Stores ONLY pure trajectory supervision (NO character bounding boxes!):
- `chars`: list of single-char tokens including `"\n"` for line breaks
- `is_ink`: `(L,)` float32 (1.0 for inked chars, 0.0 for `"\n"`)
- `centers`: `(L, 2)` 2D trajectory center `(cx, cy) in [0, 1]^2`
- `modalities`: `(L,)` int64 (`0=printed`, `1=handwritten`)
- `pen3d`: `(L, 128, 4)` center-relative `arcsinh` normalized-progress trajectories `[u_x, u_y, z, dt_norm]`
- `ink_mask`: `(768, 768)` uint8 union foreground ink alpha
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..config import MODALITY_TO_ID, PROJECT_ROOT, Pen3DConfig
from .corpus import (
    DIGITS_OPS,
    EXAM_CJK_POOL,
    FULL_CJK_POOL,
    GENERAL_LINES,
    LATIN_POOL,
    REPEATED_STRESS_LINES,
    sample_full_page_spec,
    sample_line_spec,
)
from .pen3d import encode_char_strokes_to_center_pen3d
from .printed_strokes import get_printed_compiler

_BACKEND_DIR = str(PROJECT_ROOT / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from engine.brush import rasterize_trajectories_to_layer  # noqa: E402
from engine.ir import (  # noqa: E402
    PenPresetConfig,
    StrokeTrajectory,
    resolve_pen_preset,
    resolve_writer_profile,
)
from engine.perturbation import chaikin_smooth, resample_polyline  # noqa: E402
from engine.stroke_lib import get_stroke_library  # noqa: E402


BG_THEMES: list[dict[str, Any]] = [
    {"name": "white_scan", "bg": (250, 250, 248), "dark": False, "grain": 2.8, "ruled": False},
    {"name": "warm_exam", "bg": (246, 242, 232), "dark": False, "grain": 5.0, "ruled": False},
    {"name": "cool_paper", "bg": (239, 243, 248), "dark": False, "grain": 4.2, "ruled": False},
    {"name": "lined_note", "bg": (249, 247, 240), "dark": False, "grain": 3.8, "ruled": True},
    {"name": "dim_photo", "bg": (220, 216, 206), "dark": False, "grain": 7.0, "ruled": False},
    {"name": "tablet_dark", "bg": (26, 30, 38), "dark": True, "grain": 1.5, "ruled": False},
]

PRINTED_COLORS_LIGHT = [(24, 26, 32), (34, 38, 46), (48, 52, 60)]
PRINTED_COLORS_DARK = [(232, 236, 244), (214, 222, 235)]
HW_PENS_LIGHT = ["gel_black", "gel_blue", "fountain_black", "ballpoint_blue", "gel_red", "pencil_gray"]
HW_COLORS_DARK = ["#f1f5f9", "#60a5fa", "#fbbf24", "#f87171"]
HAND_PROFILES = ["student_neat", "student_fast", "teacher_red", "pencil_sketch"] + [
    f"hand_{k}" for k in ("neat", "neatest", "neat_round", "neat_slant", "neat_slim", "cursive", "hurried", "upright")
]


def _make_background(w: int, h: int, theme: dict[str, Any], rng: random.Random, ruled_ys: list[int] | None = None) -> Image.Image:
    base_rgb = np.array(theme["bg"], dtype=np.float32)
    base_rgb = np.clip(base_rgb + np.array([rng.uniform(-6, 6) for _ in range(3)], dtype=np.float32), 8, 254)
    arr = np.broadcast_to(base_rgb, (h, w, 3)).copy()

    if rng.random() < 0.72:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx / max(1, w - 1)) - 0.5
        yn = (yy / max(1, h - 1)) - 0.5
        gx = rng.uniform(-0.14, 0.14)
        gy = rng.uniform(-0.10, 0.10)
        illum = np.clip(1.0 + gx * xn + gy * yn, 0.78, 1.12)
        arr = np.clip(arr * illum[..., None], 0, 255)

    g = float(theme["grain"])
    if g > 0:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, g, size=(h, w, 1)).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255)

    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if theme.get("ruled") and ruled_ys and rng.random() < 0.75:
        draw = ImageDraw.Draw(img)
        col = (60, 72, 92) if theme.get("dark") else (196, 212, 230)
        for y_l in ruled_ys:
            if 8 < y_l < h - 8:
                draw.line([(20, y_l), (w - 20, y_l)], fill=col, width=1)
    return img


def _clean_2d_stroke(pts_2d: list[tuple[float, float]], eps: float = 0.25) -> list[tuple[float, float]]:
    if len(pts_2d) <= 2:
        return pts_2d
    out = [pts_2d[0]]
    for i in range(1, len(pts_2d)):
        if math.hypot(pts_2d[i][0] - out[-1][0], pts_2d[i][1] - out[-1][1]) >= eps or i == len(pts_2d) - 1:
            out.append(pts_2d[i])
    return out


def _render_handwritten_char(
    ch: str,
    x_cursor: float,
    baseline_y: float,
    font_size_px: float,
    profile_id: str,
    pen: PenPresetConfig,
    rng: random.Random,
    start_time_ms: float,
    aspect_override: float | None = None,
) -> dict[str, Any] | None:
    if ch.isspace():
        return None
    stroke_lib = get_stroke_library()
    profile = resolve_writer_profile(profile_id)
    glyph = stroke_lib.sample_glyph(ch, neural_hand=profile.neural_hand, hershey_font=profile.hershey_font, rng=rng)
    if not glyph.strokes:
        return None

    scale = font_size_px * profile.scale_mult * rng.uniform(0.93, 1.07)
    aspect = aspect_override if aspect_override is not None else rng.uniform(0.94, 1.06)
    slant_rad = math.radians(profile.slant_deg + rng.uniform(-2.0, 2.0))
    shear = math.tan(slant_rad)
    bob_y = rng.uniform(-0.04, 0.04) * font_size_px

    top_y = baseline_y - 0.80 * scale + bob_y
    strokes_out: list[dict[str, Any]] = []
    t_cur = float(start_time_ms)
    speed = max(200.0, profile.writing_speed_px_per_sec * rng.uniform(0.85, 1.15))

    all_x: list[float] = []
    all_y: list[float] = []

    for raw_st in glyph.strokes:
        if len(raw_st) < 2:
            continue
        pts_2d: list[tuple[float, float]] = []
        for gx, gy in raw_st:
            px = x_cursor + gx * scale * aspect + (0.80 - gy) * scale * shear
            py = top_y + gy * scale
            pts_2d.append((px, py))

        pts_2d = _clean_2d_stroke(pts_2d)
        if len(pts_2d) < 2:
            continue
        smoothed = chaikin_smooth(pts_2d, iterations=1)
        pts_2d = resample_polyline(smoothed, step_px=max(1.5, scale * 0.06))
        if len(pts_2d) < 2:
            continue

        pts_xyt: list[list[float]] = []
        n = len(pts_2d)
        for i, (px, py) in enumerate(pts_2d):
            u = i / max(1, n - 1)
            if i > 0:
                ds = math.hypot(px - pts_2d[i - 1][0], py - pts_2d[i - 1][1])
                t_cur += max(1.2, (ds / speed) * 1000.0)
            ramp_in = 0.72 + 0.28 * min(1.0, u / 0.12)
            ramp_out = 1.0 - 0.50 * (max(0.0, (u - 0.82) / 0.18) ** 1.4)
            p_val = float(np.clip(0.88 * ramp_in * ramp_out, 0.22, 1.0))
            pts_xyt.append([round(px, 2), round(py, 2), round(p_val, 3), round(t_cur, 1)])
            all_x.append(px)
            all_y.append(py)

        strokes_out.append({
            "pen_state": "down",
            "base_width_px": round(pen.base_width_px, 2),
            "start_time_ms": pts_xyt[0][3],
            "end_time_ms": pts_xyt[-1][3],
            "points": pts_xyt,
        })
        t_cur += rng.uniform(35.0, 65.0)

    if not strokes_out or not all_x:
        return None

    pad = max(1.5, pen.base_width_px * 0.7)
    bbox_px = (min(all_x) - pad, min(all_y) - pad, max(all_x) + pad, max(all_y) + pad)
    adv = max(glyph.advance * scale * aspect, (max(all_x) - x_cursor) + scale * 0.08)
    return {
        "char": ch,
        "bbox_px": bbox_px,
        "advance_px": max(scale * 0.25, adv),
        "strokes": strokes_out,
        "end_time_ms": t_cur,
    }


def _composite_alpha_rgb(
    canvas_f32: np.ndarray,
    alpha_u8: np.ndarray,
    paste_xy: tuple[int, int],
    color_rgb: tuple[int, int, int],
    is_dark_bg: bool,
) -> None:
    H, W, _ = canvas_f32.shape
    gh, gw = alpha_u8.shape
    x0, y0 = paste_xy
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    cw = min(gw - sx0, W - dx0)
    ch = min(gh - sy0, H - dy0)
    if cw <= 0 or ch <= 0:
        return
    a = (alpha_u8[sy0:sy0 + ch, sx0:sx0 + cw].astype(np.float32) / 255.0)[..., None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    roi = canvas_f32[dy0:dy0 + ch, dx0:dx0 + cw]
    if is_dark_bg:
        canvas_f32[dy0:dy0 + ch, dx0:dx0 + cw] = roi * (1.0 - a) + col * a
    else:
        canvas_f32[dy0:dy0 + ch, dx0:dx0 + cw] = roi * (1.0 - a) + (col * (roi / 255.0) * 0.25 + col * 0.75) * a


def _sample_wide_span_lines(rng: random.Random) -> list[list[tuple[str, str]]]:
    """Sample 1-2 lines of large / wide-span characters (1-7 chars) to train clip-free arcsinh Flow Matching!"""
    n_lines = 1 if rng.random() < 0.72 else 2
    lines: list[list[tuple[str, str]]] = []
    for _ in range(n_lines):
        n_ch = rng.randint(1, 5)
        mod = rng.choice(["printed", "handwritten", "mixed"])
        pool = FULL_CJK_POOL + "0123456789+-=×xyaAbB的"
        if mod == "mixed" and n_ch >= 2:
            k1 = max(1, n_ch // 2)
            s1 = "".join(rng.choice(pool) for _ in range(k1))
            s2 = "".join(rng.choice(pool) for _ in range(n_ch - k1))
            lines.append([(s1, "printed"), (s2, "handwritten")])
        else:
            m = "printed" if mod == "printed" else "handwritten"
            if rng.random() < 0.30:
                ch = rng.choice("一二三大中小的人水木012358x=")
                s = ch * rng.randint(2, 4)
            else:
                s = "".join(rng.choice(pool) for _ in range(n_ch))
            lines.append([(s, m)])
    return lines


def _sample_full_image_layout(rng: random.Random, canvas_size: int = 768) -> dict[str, Any]:
    """Sample one of 4 balanced full-image regimes:
    - 35% full_exam (4-7 lines, realistic exam/worksheet/mixed multi-line pages)
    - 30% medium_multi (2-4 lines, balanced vocab + math + prose)
    - 20% single_line (1 line, varied vertical placement & repeated-char stress tests)
    - 15% large_wide (1-2 lines, giant 75-200px / wide-span chars!)
    """
    r = rng.random()
    if r < 0.35:
        kind = "full_exam"
        if rng.random() < 0.35:
            lines = sample_full_page_spec(rng)
        else:
            n_lines = rng.randint(4, 6)
            lines = [sample_line_spec(rng) for _ in range(n_lines)]
        # Fit 4-7 lines cleanly inside 768x768
        max_chars_line = max(sum(len(t.replace(" ", "")) for t, _ in segs) for segs in lines)
        fs_w = (canvas_size - 84.0) / max(1.0, max_chars_line * 0.96)
        fs_h = (canvas_size - 96.0) / max(1.0, len(lines) * 2.15)
        fs = float(np.clip(min(fs_w, fs_h) * rng.uniform(0.84, 1.0), 22.0, 44.0))
        y_start = rng.uniform(36.0, 76.0)
        line_step = min(max(fs * 2.05, 62.0), (canvas_size - y_start - fs - 24.0) / max(1, len(lines) - 1))
        return {"kind": kind, "lines": lines, "font_size": fs, "y_start": y_start, "line_step": line_step, "wide_aspect": False}

    elif r < 0.65:
        kind = "medium_multi"
        n_lines = rng.randint(2, 4)
        lines = [sample_line_spec(rng) for _ in range(n_lines)]
        max_chars_line = max(sum(len(t.replace(" ", "")) for t, _ in segs) for segs in lines)
        fs_w = (canvas_size - 84.0) / max(1.0, max_chars_line * 0.96)
        fs_h = (canvas_size - 120.0) / max(1.0, len(lines) * 2.0)
        fs = float(np.clip(min(fs_w, fs_h) * rng.uniform(0.78, 1.0), 26.0, 68.0))
        block_h = fs * 1.4 + (len(lines) - 1) * max(fs * 1.9, 68.0)
        y_start = rng.uniform(36.0, max(44.0, canvas_size - block_h - 36.0))
        line_step = min(max(fs * 1.85, 66.0), (canvas_size - y_start - fs - 24.0) / max(1, len(lines) - 1))
        return {"kind": kind, "lines": lines, "font_size": fs, "y_start": y_start, "line_step": line_step, "wide_aspect": False}

    elif r < 0.85:
        kind = "single_line"
        lines = [sample_line_spec(rng)]
        n_ch = max(1, sum(len(t.replace(" ", "")) for t, _ in lines[0]))
        fs_w = (canvas_size - 72.0) / max(1.0, n_ch * 0.96)
        fs = float(np.clip(rng.uniform(max(24.0, fs_w * 0.65), max(30.0, fs_w)), 24.0, 88.0))
        y_start = rng.uniform(max(40.0, canvas_size * 0.18), max(60.0, canvas_size * 0.72 - fs))
        return {"kind": kind, "lines": lines, "font_size": fs, "y_start": y_start, "line_step": fs * 1.8, "wide_aspect": False}

    else:
        kind = "large_wide"
        lines = _sample_wide_span_lines(rng)
        max_ch = max(1, max(sum(len(t.replace(" ", "")) for t, _ in segs) for segs in lines))
        fs_w = (canvas_size - 80.0) / max(1.0, max_ch * 1.10)
        fs_h = (canvas_size - 100.0) / max(1.0, len(lines) * 1.45)
        fs = float(np.clip(min(fs_w, fs_h) * rng.uniform(0.75, 0.98), 72.0, 210.0))
        total_h = fs * 1.15 + (len(lines) - 1) * (fs * 1.35)
        y_start = rng.uniform(32.0, max(40.0, canvas_size - total_h - 32.0))
        line_step = fs * 1.35
        return {"kind": kind, "lines": lines, "font_size": fs, "y_start": y_start, "line_step": line_step, "wide_aspect": True}


# Worker-local state for fast multiprocessing generation
_WORKER_GEN: SyntheticDatasetGenerator | None = None
_WORKER_OUT_DIR: Path | None = None


def _init_worker(out_dir_str: str, canvas_size: int, pen3d_points: int, arcsinh_tau: float) -> None:
    global _WORKER_GEN, _WORKER_OUT_DIR
    _WORKER_OUT_DIR = Path(out_dir_str)
    _WORKER_GEN = SyntheticDatasetGenerator(
        roi_width=canvas_size,
        roi_height=canvas_size,
        pen3d_cfg=Pen3DConfig(num_points=pen3d_points, arcsinh_tau=arcsinh_tau),
    )


def _worker_generate_one(task: tuple[str, int, int]) -> dict[str, Any] | None:
    split, idx, seed = task
    assert _WORKER_GEN is not None and _WORKER_OUT_DIR is not None
    sample = _WORKER_GEN.generate_full_image_sample(seed=seed)
    tokens = sample["tokens"]
    if not tokens or sum(1 for t in tokens if t["is_ink"] > 0.5) == 0:
        return None

    sid = f"{split}_{idx:05d}"
    img_rel = f"{split}/images/{sid}.png"
    tgt_rel = f"{split}/targets/{sid}.npz"
    sample["image"].save(_WORKER_OUT_DIR / img_rel, format="PNG")

    centers = np.array([t["center_norm"] for t in tokens], dtype=np.float32)       # (L, 2)
    is_ink = np.array([t["is_ink"] for t in tokens], dtype=np.float32)             # (L,)
    modalities = np.array([t["modality_id"] for t in tokens], dtype=np.int64)      # (L,)
    pen3d = np.stack([t["pen3d"] for t in tokens], axis=0).astype(np.float32)      # (L, M, 4)
    np.savez_compressed(
        _WORKER_OUT_DIR / tgt_rel,
        centers=centers,
        is_ink=is_ink,
        modalities=modalities,
        pen3d=pen3d,
        ink_mask=sample["ink_mask"],
    )
    return {
        "id": sid,
        "kind": sample["kind"],
        "image": img_rel,
        "target": tgt_rel,
        "text": sample["text"],
        "chars": [t["char"] for t in tokens],
        "modalities": [t["modality"] for t in tokens if t["is_ink"] > 0.5],
        "width": sample["width"],
        "height": sample["height"],
        "theme": sample["theme"],
    }


class SyntheticDatasetGenerator:
    """Generates full-image (`768 x 768`) mixed printed + handwritten datasets with ZERO bounding box detection!"""

    def __init__(
        self,
        roi_width: int = 768,
        roi_height: int = 768,
        pen3d_cfg: Pen3DConfig | None = None,
    ) -> None:
        self.roi_width = roi_width
        self.roi_height = roi_height
        self.pen3d_cfg = pen3d_cfg or Pen3DConfig()
        self.printed_compiler = get_printed_compiler()
        self.cjk_fonts = self.printed_compiler.get_cjk_font_names()

    def generate_full_image_sample(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]] | None = None,
        *,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
        forced_font_size: float | None = None,
    ) -> dict[str, Any]:
        """Generate ONE full-canvas mixed printed + handwritten image (1 to 7 lines, tiny to giant wide-span)."""
        rng = random.Random(seed)
        W = int(canvas_width or self.roi_width)
        H = int(canvas_height or self.roi_height)

        if page_lines is None:
            layout = _sample_full_image_layout(rng, canvas_size=min(W, H))
            page_lines = layout["lines"]
            base_fs = layout["font_size"]
            y_start = layout["y_start"]
            line_step = layout["line_step"]
            kind = layout["kind"]
            wide_aspect = bool(layout["wide_aspect"])
        else:
            kind = "custom"
            n_lines = max(1, len(page_lines))
            max_ch = max(1, max(sum(len(t.replace(" ", "")) for t, _ in segs) for segs in page_lines))
            if forced_font_size is not None:
                base_fs = float(forced_font_size)
            else:
                fs_w = (W - 72.0) / max(1.0, max_ch * 0.96)
                fs_h = (H - 90.0) / max(1.0, n_lines * 2.0)
                base_fs = float(np.clip(min(fs_w, fs_h), 24.0, 56.0))
            y_start = 48.0 if n_lines > 1 else max(40.0, (H - base_fs) * 0.45)
            line_step = max(base_fs * 1.9, (H - 100.0) / max(1, n_lines))
            wide_aspect = False

        theme = rng.choice(BG_THEMES)
        is_dark = bool(theme["dark"])
        ruled_ys = [int(y_start + l_i * line_step + base_fs * 0.96) for l_i in range(len(page_lines))]
        bg_img = _make_background(W, H, theme, rng, ruled_ys=ruled_ys)
        canvas = np.asarray(bg_img, dtype=np.float32)

        alpha_printed = np.zeros((H, W), dtype=np.uint8)
        alpha_hw = np.zeros((H, W), dtype=np.uint8)

        printed_font = rng.choice(self.cjk_fonts)
        printed_col = rng.choice(PRINTED_COLORS_DARK if is_dark else PRINTED_COLORS_LIGHT)

        hw_profile = rng.choice(HAND_PROFILES)
        hw_pen_id = rng.choice(HW_PENS_LIGHT)
        hw_col_override = rng.choice(HW_COLORS_DARK) if is_dark else None
        hw_width_px = float(np.clip(base_fs * rng.uniform(0.045, 0.068), 1.6, 8.5))
        hw_pen = resolve_pen_preset(hw_pen_id, color_override=hw_col_override, width_override_px=hw_width_px)

        tokens_meta: list[dict[str, Any]] = []
        all_strokes_export: list[dict[str, Any]] = []
        hw_traj_objects: list[StrokeTrajectory] = []
        underline_spans: list[tuple[float, float, float]] = []

        t_cur = 0.0
        stroke_global_idx = 0
        non_empty_lines = 0
        empty_pen3d = np.zeros((self.pen3d_cfg.num_points, 4), dtype=np.float32)
        empty_pen3d[:, 2] = -1.0

        for l_idx, segs in enumerate(page_lines):
            y_cur = y_start + l_idx * line_step
            if y_cur + base_fs * 0.95 > H - 10:
                break

            # Slight natural per-line font size & left-margin variation (e.g. centered title on line 0 of exam!)
            font_size = base_fs * (rng.uniform(1.05, 1.18) if (kind == "full_exam" and l_idx == 0) else rng.uniform(0.95, 1.05))
            font_size = float(np.clip(font_size, 20.0, min(220.0, H - y_cur - 12.0)))
            x_margin = rng.uniform(24.0, 68.0)
            if kind == "full_exam" and l_idx == 0 and len(segs) == 1:
                est_w = len(segs[0][0]) * font_size * 0.95
                if est_w < W - 120:
                    x_margin = max(32.0, (W - est_w) * 0.5)
            x_cur = x_margin
            baseline_y = y_cur + font_size * 0.88
            printed_top_y = baseline_y - font_size * 0.88

            line_tokens: list[dict[str, Any]] = []
            for seg_idx, (seg_text, modality) in enumerate(segs):
                seg_start_x = x_cur
                for ch in seg_text:
                    if x_cur > W - max(24.0, font_size * 0.72):
                        break
                    if ch.isspace():
                        x_cur += font_size * 0.35
                        continue

                    if modality == "printed":
                        res = self.printed_compiler.render_printed_char(
                            ch,
                            printed_font,
                            int(round(font_size)),
                            (x_cur, printed_top_y),
                            start_time_ms=t_cur,
                        )
                        if res is None or not res["strokes"]:
                            x_cur += font_size * 0.45
                            continue
                        bx1, by1, bx2, by2 = res["bbox_px"]
                        if bx2 > W - 6 or by2 > H - 4:
                            if bx2 > W - 6:
                                break
                            continue

                        _composite_alpha_rgb(canvas, res["glyph_alpha"], res["paste_xy"], printed_col, is_dark)
                        px0, py0 = res["paste_xy"]
                        ga = res["glyph_alpha"]
                        sy0, sx0 = max(0, -py0), max(0, -px0)
                        dy0, dx0 = max(0, py0), max(0, px0)
                        ch_h, ch_w = min(ga.shape[0] - sy0, H - dy0), min(ga.shape[1] - sx0, W - dx0)
                        if ch_h > 0 and ch_w > 0:
                            alpha_printed[dy0:dy0 + ch_h, dx0:dx0 + ch_w] = np.maximum(
                                alpha_printed[dy0:dy0 + ch_h, dx0:dx0 + ch_w],
                                ga[sy0:sy0 + ch_h, sx0:sx0 + ch_w],
                            )

                        center_norm, pen3d = encode_char_strokes_to_center_pen3d(
                            res["strokes"], W, H, self.pen3d_cfg
                        )
                        color_hex = "#{:02x}{:02x}{:02x}".format(*printed_col)
                        char_idx_cur = len(tokens_meta) + len(line_tokens)
                        for st in res["strokes"]:
                            all_strokes_export.append({
                                "stroke_id": f"s{stroke_global_idx:04d}",
                                "stroke_index": stroke_global_idx,
                                "char_index": char_idx_cur,
                                "char": ch,
                                "source_type": "printed",
                                "pen_state": "down",
                                "color_hex": color_hex,
                                "base_width_px": st["base_width_px"],
                                "start_time_ms": st["start_time_ms"],
                                "end_time_ms": st["end_time_ms"],
                                "points_px": st["points"],
                            })
                            stroke_global_idx += 1

                        line_tokens.append({
                            "char": ch,
                            "is_ink": 1.0,
                            "modality": "printed",
                            "modality_id": MODALITY_TO_ID["printed"],
                            "center_norm": [round(center_norm[0], 5), round(center_norm[1], 5)],
                            "pen3d": pen3d,
                        })
                        t_cur = res["end_time_ms"] + 50.0
                        x_cur += res["advance_px"] + rng.uniform(0.0, font_size * 0.05)

                    else:
                        # In wide_aspect regime, occasionally stretch aspect up to 1.8x to exercise wide-span strokes!
                        asp = rng.uniform(1.15, 1.85) if (wide_aspect and rng.random() < 0.45) else None
                        res = _render_handwritten_char(
                            ch,
                            x_cur,
                            baseline_y,
                            font_size * rng.uniform(0.95, 1.08),
                            hw_profile,
                            hw_pen,
                            rng,
                            t_cur,
                            aspect_override=asp,
                        )
                        if res is None or not res["strokes"]:
                            x_cur += font_size * 0.45
                            continue
                        bx1, by1, bx2, by2 = res["bbox_px"]
                        if bx2 > W - 6 or by2 > H - 4 or by1 < 2 or bx1 < 2:
                            if bx2 > W - 6:
                                break
                            continue

                        center_norm, pen3d = encode_char_strokes_to_center_pen3d(
                            res["strokes"], W, H, self.pen3d_cfg
                        )
                        char_idx_cur = len(tokens_meta) + len(line_tokens)
                        for st in res["strokes"]:
                            hw_traj_objects.append(
                                StrokeTrajectory(
                                    stroke_id=f"s{stroke_global_idx:04d}",
                                    stroke_index=stroke_global_idx,
                                    layer_id="hw",
                                    semantic_role="handwritten",
                                    pen_state="down",
                                    char_index=char_idx_cur,
                                    char=ch,
                                    source=hw_profile,
                                    pen_preset=hw_pen.pen_id,
                                    color_hex=hw_pen.color_hex,
                                    base_width_px=st["base_width_px"],
                                    start_time_ms=st["start_time_ms"],
                                    end_time_ms=st["end_time_ms"],
                                    points_px=st["points"],
                                    points_norm=[
                                        [round(p[0] / W * 1000.0, 2), round(p[1] / H * 1000.0, 2), p[2], p[3]]
                                        for p in st["points"]
                                    ],
                                )
                            )
                            all_strokes_export.append({
                                "stroke_id": f"s{stroke_global_idx:04d}",
                                "stroke_index": stroke_global_idx,
                                "char_index": char_idx_cur,
                                "char": ch,
                                "source_type": "handwritten",
                                "pen_state": "down",
                                "color_hex": hw_pen.color_hex,
                                "base_width_px": st["base_width_px"],
                                "start_time_ms": st["start_time_ms"],
                                "end_time_ms": st["end_time_ms"],
                                "points_px": st["points"],
                            })
                            stroke_global_idx += 1

                        line_tokens.append({
                            "char": ch,
                            "is_ink": 1.0,
                            "modality": "handwritten",
                            "modality_id": MODALITY_TO_ID["handwritten"],
                            "center_norm": [round(center_norm[0], 5), round(center_norm[1], 5)],
                            "pen3d": pen3d,
                        })
                        t_cur = res["end_time_ms"] + 70.0
                        x_cur += res["advance_px"] + rng.uniform(0.0, font_size * 0.08)

                if modality == "handwritten" and len(segs) > 1 and x_cur > seg_start_x + 12 and rng.random() < 0.30:
                    underline_spans.append((seg_start_x - 4, min(W - 8, x_cur + 6), min(H - 6, baseline_y + 4)))

                if seg_idx < len(segs) - 1:
                    x_cur += font_size * rng.uniform(0.15, 0.32)

            if line_tokens:
                if non_empty_lines > 0:
                    # Emit clean `\n` separator token (is_ink=0) keeping cursor at previous char's center!
                    prev_c = tokens_meta[-1]["center_norm"]
                    tokens_meta.append({
                        "char": "\n",
                        "is_ink": 0.0,
                        "modality": "printed",
                        "modality_id": 0,
                        "center_norm": list(prev_c),
                        "pen3d": empty_pen3d,
                    })
                tokens_meta.extend(line_tokens)
                non_empty_lines += 1
                t_cur += 140.0

        if underline_spans:
            tmp_im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
            draw = ImageDraw.Draw(tmp_im)
            ul_col = (140, 148, 162) if is_dark else (80, 86, 98)
            for ux0, ux1, uy in underline_spans:
                draw.line([(ux0, uy), (ux1, uy)], fill=ul_col, width=1)
            canvas = np.asarray(tmp_im, dtype=np.float32)

        if hw_traj_objects:
            rgba_f, _ = rasterize_trajectories_to_layer(hw_traj_objects, hw_pen, W, H, seed=seed + 17)
            a = rgba_f[..., 3:4]
            rgb = rgba_f[..., :3] * 255.0
            if is_dark:
                canvas = canvas * (1.0 - a) + rgb * a
            else:
                canvas = canvas * (1.0 - a) + (rgb * 0.72 + (rgb * (canvas / 255.0)) * 0.28) * a
            alpha_hw = np.clip(rgba_f[..., 3] * 255.0, 0, 255).astype(np.uint8)

        img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
        if rng.random() < 0.20:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.65)))

        ink_mask = np.maximum(alpha_printed, alpha_hw)
        return {
            "image": img,
            "width": W,
            "height": H,
            "kind": kind,
            "ink_mask": ink_mask,
            "text": "".join(t["char"] for t in tokens_meta),
            "tokens": tokens_meta,
            "strokes": all_strokes_export,
            "total_duration_ms": round(t_cur, 1),
            "theme": theme["name"],
            "printed_font": printed_font,
            "hw_profile": hw_profile,
        }

    # Convenient API wrappers used by Web UI `/api/generate-and-predict`
    def generate_line_sample(
        self,
        seed: int,
        segments: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        rng = random.Random(seed)
        segs = segments if segments is not None else sample_line_spec(rng)
        return self.generate_full_image_sample(seed=seed, page_lines=[segs], canvas_width=self.roi_width, canvas_height=self.roi_height)

    def generate_full_page_sample(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]] | None = None,
        page_width: int = 768,
        page_height: int = 768,
    ) -> dict[str, Any]:
        rng = random.Random(seed)
        lines = page_lines if page_lines is not None else sample_full_page_spec(rng)
        res = self.generate_full_image_sample(seed=seed, page_lines=lines, canvas_width=page_width, canvas_height=page_height)
        # Include clean `chars` summary for held-out GT export
        res["chars"] = [
            {
                "char": t["char"],
                "modality": t["modality"],
                "center_norm": t["center_norm"],
            }
            for t in res["tokens"]
            if t["is_ink"] > 0.5
        ]
        return res

    def build_dataset_to_disk(
        self,
        out_dir: str | Path,
        *,
        num_train: int = 24000,
        num_val: int = 240,
        num_pages: int = 16,
        base_seed: int = 2026,
        num_workers: int = 32,
    ) -> dict[str, Any]:
        """Materialize train/val full-image samples and held-out exam pages onto disk in parallel."""
        t0 = time.time()
        out_path = Path(out_dir)
        for sub in ("train/images", "train/targets", "val/images", "val/targets", "full_pages"):
            (out_path / sub).mkdir(parents=True, exist_ok=True)

        workers = max(1, min(int(num_workers), mp.cpu_count()))
        canvas_size = self.roi_width

        def _write_split(split: str, count: int, seed_offset: int) -> list[dict[str, Any]]:
            tasks = [(split, i, base_seed + seed_offset + i) for i in range(count)]
            records: list[dict[str, Any]] = []
            manifest_path = out_path / f"{split}_manifest.jsonl"
            t_sp = time.time()

            if workers <= 1:
                _init_worker(str(out_path), canvas_size, self.pen3d_cfg.num_points, self.pen3d_cfg.arcsinh_tau)
                with manifest_path.open("w", encoding="utf-8") as mf:
                    for idx, task in enumerate(tasks):
                        rec = _worker_generate_one(task)
                        if rec is not None:
                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            records.append(rec)
                        if (idx + 1) % 500 == 0 or idx + 1 == count:
                            print(f"[DataGen] {split}: {idx + 1}/{count} ({time.time()-t_sp:.1f}s)", flush=True)
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(
                    processes=workers,
                    initializer=_init_worker,
                    initargs=(str(out_path), canvas_size, self.pen3d_cfg.num_points, self.pen3d_cfg.arcsinh_tau),
                ) as pool:
                    with manifest_path.open("w", encoding="utf-8") as mf:
                        done = 0
                        for rec in pool.imap(_worker_generate_one, tasks, chunksize=24):
                            done += 1
                            if rec is not None:
                                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                records.append(rec)
                            if done % 2000 == 0 or done == count:
                                rate = done / max(0.1, time.time() - t_sp)
                                print(
                                    f"[DataGen] {split}: {done}/{count} ({rate:.1f} imgs/s, {time.time()-t_sp:.1f}s)",
                                    flush=True,
                                )
            return records

        train_recs = _write_split("train", num_train, 0)
        val_recs = _write_split("val", num_val, 300_000)

        page_recs: list[dict[str, Any]] = []
        for p_idx in range(num_pages):
            pg = self.generate_full_page_sample(seed=base_seed + 700_000 + p_idx, page_width=canvas_size, page_height=canvas_size)
            pid = f"page_{p_idx:03d}"
            img_rel = f"full_pages/{pid}.png"
            gt_rel = f"full_pages/{pid}_gt.json"
            pg["image"].save(out_path / img_rel, format="PNG")
            gt_payload = {
                "page_id": pid,
                "image": img_rel,
                "width": pg["width"],
                "height": pg["height"],
                "text": pg["text"],
                "chars": pg["chars"],
                "strokes": pg["strokes"],
                "total_strokes": len(pg["strokes"]),
                "total_duration_ms": pg["total_duration_ms"],
            }
            (out_path / gt_rel).write_text(json.dumps(gt_payload, ensure_ascii=False), encoding="utf-8")
            page_recs.append({"id": pid, "image": img_rel, "gt": gt_rel, "text": pg["text"]})

        total_train_chars = sum(len(r["modalities"]) for r in train_recs)
        summary = {
            "num_train": len(train_recs),
            "total_train_ink_chars": total_train_chars,
            "num_val": len(val_recs),
            "num_pages": len(page_recs),
            "canvas_width": canvas_size,
            "canvas_height": canvas_size,
            "pen3d_points": self.pen3d_cfg.num_points,
            "pen3d_dim": 4,
            "arcsinh_tau": self.pen3d_cfg.arcsinh_tau,
            "zero_box": True,
            "zero_line_detector": True,
            "elapsed_sec": round(time.time() - t0, 1),
            "fonts": list(self.cjk_fonts),
            "pages": page_recs,
        }
        (out_path / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build Img2Draw V4 Full-Image Zero-Box mixed trajectory dataset.")
    parser.add_argument("--out-dir", type=str, default="img2draw/data_v4_fullpage")
    parser.add_argument("--num-train", type=int, default=24000)
    parser.add_argument("--num-val", type=int, default=240)
    parser.add_argument("--num-pages", type=int, default=16)
    parser.add_argument("--canvas-size", type=int, default=768)
    parser.add_argument("--pen3d-points", type=int, default=128)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    gen = SyntheticDatasetGenerator(
        roi_width=args.canvas_size,
        roi_height=args.canvas_size,
        pen3d_cfg=Pen3DConfig(num_points=args.pen3d_points),
    )
    summary = gen.build_dataset_to_disk(
        args.out_dir,
        num_train=args.num_train,
        num_val=args.num_val,
        num_pages=args.num_pages,
        base_seed=args.seed,
        num_workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
