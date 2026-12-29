"""Img2Draw V5 Real-Business + Rich Graphics & Markup Synthetic Dataset Generator (`896 x 896`).

Synthesizes 6 authentic K-12 business scenarios matching `/mnt/cfs/theta/workers/lixumin/datasets/classify/imgs`
with 0.00px exact synchronized trajectories for Printed Text + Handwritten Text + Geometry Diagrams +
Function Graphs + Tables + Teacher/Student Markup Symbols (圈/划线/波浪线/指向箭头/对勾/错叉/大括号/涂改):

1. 26% `real_exam_question`   : Dense small-print K-12 exam questions (20-38 chars/line) + student handwriting + rich markups
2. 22% `diagram_math_problem` : Geometry diagrams & Cartesian function/physics graphs + problem text + handwritten solution
3. 16% `notebook_handwriting` : Lined homework notebook (blue rules + red margin) + dense handwriting + red teacher markups
4. 14% `textbook_table_blank` : Textbook/workbook table (`<prim:poly>`+`<prim:line>`) + printed cells + handwritten fills + markups
5. 12% `digital_screenshot`   : Clean App/Tablet screenshot (colored header, diagram, options, UI chrome, optional stylus marks)
6. 10% `large_wide_and_vocab` : Giant/wide-span chars & long wavy/arrow spans + repeated-char stress + full 3,755 GB2312 booster

Every real-photo sample passes through `Invertible3DPhotoWarp` (book-spine curl + paper wave + 3D perspective)
warping RGB, ink mask, AND every ground-truth stroke coordinate `(x, y)` identically (0.00px alignment!),
followed by reverse-side bleed-through, fluorescent highlighter, desk edge, cast shadows, DoF blur, and JPEG!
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
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None

from ..config import MODALITY_TO_ID, PROJECT_ROOT, Pen3DConfig
from .corpus import (
    GB2312_L1_POOL,
    MARGIN_ANNOTATIONS,
    NOTEBOOK_PARAGRAPHS,
    REAL_EXAM_PROBLEMS,
    REPEATED_STRESS_LINES,
    TEXTBOOK_TABLE_SETS,
    sample_full_page_spec,
    sample_line_spec,
    sample_random_gb2312_line,
)
from .graphics_synth import (
    build_brace_markup,
    build_check_markup,
    build_circle_markup,
    build_cross_markup,
    build_function_graph,
    build_geometry_diagram,
    build_pointer_arrow,
    build_scribble_markup,
    build_table_grid,
    build_underline_markup,
    build_wavy_markup,
)
from .pen3d import encode_char_strokes_to_center_pen3d
from .photo_effects import (
    Invertible3DPhotoWarp,
    apply_camera_optics,
    apply_desk_or_ui_border,
    apply_highlighter_streaks,
    apply_real_paper_bleed_through,
)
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
    {"name": "white_exam", "bg": (246, 246, 244), "dark": False, "weight": 0.28},
    {"name": "warm_paper", "bg": (242, 236, 222), "dark": False, "weight": 0.22},
    {"name": "cool_exam", "bg": (232, 237, 244), "dark": False, "weight": 0.20},
    {"name": "dim_photo", "bg": (212, 208, 200), "dark": False, "weight": 0.14},
    {"name": "cream_book", "bg": (246, 241, 226), "dark": False, "weight": 0.10},
    {"name": "tablet_dark", "bg": (26, 30, 38), "dark": True, "weight": 0.06},
]


def _sample_bg_theme(rng: random.Random, *, allow_dark: bool = True) -> dict[str, Any]:
    pool = BG_THEMES if allow_dark else [t for t in BG_THEMES if not t["dark"]]
    weights = [float(t["weight"]) for t in pool]
    return rng.choices(pool, weights=weights, k=1)[0]

PRINTED_COLORS_LIGHT = [(26, 28, 34), (38, 42, 50), (52, 56, 66)]
PRINTED_COLORS_DARK = [(232, 236, 244), (214, 222, 235)]
HEADER_ACCENT_COLORS = [(34, 72, 178), (186, 48, 42), (24, 118, 86), (112, 52, 168)]
MARKUP_RED_COLORS = [(208, 38, 36), (186, 32, 46), (222, 56, 44)]
MARKUP_BLUE_COLORS = [(26, 78, 178), (32, 98, 198)]
MARKUP_DARK_COLORS = [(32, 36, 44), (62, 66, 74)]
HW_PENS_LIGHT = ["gel_black", "gel_blue", "fountain_black", "ballpoint_blue", "gel_red", "pencil_gray"]
HW_COLORS_DARK = ["#f1f5f9", "#60a5fa", "#fbbf24", "#f87171"]
HAND_PROFILES = ["student_neat", "student_fast", "teacher_red", "pencil_sketch"] + [
    f"hand_{k}" for k in ("neat", "neatest", "neat_round", "neat_slant", "neat_slim", "cursive", "hurried", "upright")
]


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
    aspect = aspect_override if aspect_override is not None else rng.uniform(0.93, 1.07)
    slant_rad = math.radians(profile.slant_deg + rng.uniform(-2.5, 2.5))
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
        pts_2d = [
            (x_cursor + gx * scale * aspect + (0.80 - gy) * scale * shear, top_y + gy * scale)
            for gx, gy in raw_st
        ]
        pts_2d = _clean_2d_stroke(pts_2d)
        if len(pts_2d) < 2:
            continue
        smoothed = chaikin_smooth(pts_2d, iterations=1)
        pts_2d = resample_polyline(smoothed, step_px=max(1.4, scale * 0.06))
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
        t_cur += rng.uniform(30.0, 60.0)

    if not strokes_out or not all_x:
        return None
    pad = max(1.5, pen.base_width_px * 0.7)
    bbox_px = (min(all_x) - pad, min(all_y) - pad, max(all_x) + pad, max(all_y) + pad)
    adv = max(glyph.advance * scale * aspect, (max(all_x) - x_cursor) + scale * 0.08)
    return {
        "char": ch,
        "bbox_px": bbox_px,
        "advance_px": max(scale * 0.24, adv),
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
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(gw - sx0, W - dx0), min(gh - sy0, H - dy0)
    if cw <= 0 or ch <= 0:
        return
    a = (alpha_u8[sy0:sy0 + ch, sx0:sx0 + cw].astype(np.float32) / 255.0)[..., None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    roi = canvas_f32[dy0:dy0 + ch, dx0:dx0 + cw]
    if is_dark_bg:
        canvas_f32[dy0:dy0 + ch, dx0:dx0 + cw] = roi * (1.0 - a) + col * a
    else:
        canvas_f32[dy0:dy0 + ch, dx0:dx0 + cw] = roi * (1.0 - a) + (col * (roi / 255.0) * 0.25 + col * 0.75) * a


def _draw_graphic_strokes_aa(
    canvas_f32: np.ndarray,
    ink_mask_u8: np.ndarray,
    strokes: list[dict[str, Any]],
    color_rgb: tuple[int, int, int],
    is_dark_bg: bool,
    opacity: float = 0.92,
) -> None:
    """Fast, razor-sharp antialiased rasterization of geometry, function curves, tables, and markups."""
    H, W = ink_mask_u8.shape
    alpha_buf = np.zeros((H, W), dtype=np.uint8)
    if cv2 is not None:
        for st in strokes:
            pts = st.get("points") or []
            if len(pts) < 2:
                continue
            w_px = max(1, int(round(float(st.get("base_width_px", 2.0)))))
            poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in pts], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(alpha_buf, [poly], isClosed=False, color=255, thickness=w_px, lineType=cv2.LINE_AA)
    else:
        im_a = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(im_a)
        for st in strokes:
            pts = [(p[0], p[1]) for p in (st.get("points") or [])]
            if len(pts) >= 2:
                w_px = max(1, int(round(float(st.get("base_width_px", 2.0)))))
                dr.line(pts, fill=255, width=w_px)
        alpha_buf = np.asarray(im_a, dtype=np.uint8)

    ink_mask_u8[:] = np.maximum(ink_mask_u8, alpha_buf)
    a = ((alpha_buf.astype(np.float32) / 255.0) * opacity)[..., None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    if is_dark_bg:
        canvas_f32[:] = canvas_f32 * (1.0 - a) + col * a
    else:
        canvas_f32[:] = canvas_f32 * (1.0 - a) + (col * (canvas_f32 / 255.0) * 0.22 + col * 0.78) * a


def _draw_text_span_onto_canvas(
    *,
    text: str,
    modality: str,
    x_start: float,
    baseline_y: float,
    max_x: float,
    font_size: float,
    printed_font: str,
    printed_col: tuple[int, int, int],
    hw_profile: str,
    hw_pen: PenPresetConfig,
    canvas: np.ndarray,
    alpha_printed: np.ndarray,
    hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
    printed_compiler: Any,
    is_dark: bool,
    rng: random.Random,
    t_cur: float,
    aspect_override: float | None = None,
) -> tuple[list[dict[str, Any]], float, float, int]:
    """Render one horizontal text span (printed or handwritten) and return `(raw_tokens, end_x, end_t_ms, consumed_chars)`."""
    H, W = alpha_printed.shape
    x_cur = float(x_start)
    out_tokens: list[dict[str, Any]] = []
    printed_top_y = baseline_y - font_size * 0.88
    consumed = 0

    for idx_ch, ch in enumerate(text):
        if x_cur > max_x - max(10.0, font_size * 0.65):
            break
        if ch.isspace():
            x_cur += font_size * 0.34
            consumed = idx_ch + 1
            continue

        if modality == "printed":
            res = printed_compiler.render_printed_char(
                ch, printed_font, int(round(font_size)), (x_cur, printed_top_y), start_time_ms=t_cur
            )
            if res is None or not res["strokes"]:
                x_cur += font_size * 0.42
                consumed = idx_ch + 1
                continue
            bx1, by1, bx2, by2 = res["bbox_px"]
            if bx2 > max_x or by2 > H - 4 or by1 < 2 or bx1 < 2:
                if bx2 > max_x:
                    break
                consumed = idx_ch + 1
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
            out_tokens.append({
                "char": ch,
                "is_ink": 1.0,
                "modality": "printed",
                "modality_id": MODALITY_TO_ID["printed"],
                "bbox_px": (bx1, by1, bx2, by2),
                "strokes": res["strokes"],
                "color_hex": "#{:02x}{:02x}{:02x}".format(*printed_col),
            })
            t_cur = res["end_time_ms"] + 42.0
            x_cur += res["advance_px"] + rng.uniform(0.0, font_size * 0.04)
            consumed = idx_ch + 1
        else:
            res = _render_handwritten_char(
                ch, x_cur, baseline_y, font_size * rng.uniform(0.95, 1.07),
                hw_profile, hw_pen, rng, t_cur, aspect_override=aspect_override,
            )
            if res is None or not res["strokes"]:
                x_cur += font_size * 0.42
                consumed = idx_ch + 1
                continue
            bx1, by1, bx2, by2 = res["bbox_px"]
            if bx2 > max_x or by2 > H - 4 or by1 < 2 or bx1 < 2:
                if bx2 > max_x:
                    break
                consumed = idx_ch + 1
                continue
            pen_key = f"{hw_pen.pen_id}_{hw_pen.color_hex}_{round(hw_pen.base_width_px, 1)}"
            if pen_key not in hw_batches:
                hw_batches[pen_key] = (hw_pen, [])
            traj_list = hw_batches[pen_key][1]
            for st in res["strokes"]:
                traj_list.append(
                    StrokeTrajectory(
                        stroke_id=f"s{len(traj_list):04d}",
                        stroke_index=len(traj_list),
                        layer_id="hw",
                        semantic_role="handwritten",
                        pen_state="down",
                        char_index=0,
                        char=ch,
                        source=hw_profile,
                        pen_preset=hw_pen.pen_id,
                        color_hex=hw_pen.color_hex,
                        base_width_px=st["base_width_px"],
                        start_time_ms=st["start_time_ms"],
                        end_time_ms=st["end_time_ms"],
                        points_px=st["points"],
                        points_norm=[],
                    )
                )
            out_tokens.append({
                "char": ch,
                "is_ink": 1.0,
                "modality": "handwritten",
                "modality_id": MODALITY_TO_ID["handwritten"],
                "bbox_px": (bx1, by1, bx2, by2),
                "strokes": res["strokes"],
                "color_hex": hw_pen.color_hex,
            })
            t_cur = res["end_time_ms"] + 60.0
            x_cur += res["advance_px"] + rng.uniform(0.0, font_size * 0.06)
            consumed = idx_ch + 1

    return out_tokens, x_cur, t_cur, consumed


def _draw_wrapped_text_paragraph(
    *,
    text: str,
    modality: str,
    x_start: float,
    y_cur: float,
    y_max: float,
    max_x: float,
    font_size: float,
    line_step: float,
    printed_font: str,
    printed_col: tuple[int, int, int],
    hw_profile: str,
    hw_pen: PenPresetConfig,
    canvas: np.ndarray,
    alpha_printed: np.ndarray,
    hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
    printed_compiler: Any,
    is_dark: bool,
    rng: random.Random,
    t_cur: float,
    max_wrap_lines: int = 3,
) -> tuple[list[list[dict[str, Any]]], float, float]:
    """Render a logical line with exact automatic line-wrapping so exam stems never clip mid-sentence."""
    rem = text
    drawn_lines: list[list[dict[str, Any]]] = []
    wraps = 0
    while rem and y_cur <= y_max and wraps < max_wrap_lines:
        toks, _, t_cur, consumed = _draw_text_span_onto_canvas(
            text=rem,
            modality=modality,
            x_start=x_start,
            baseline_y=y_cur + font_size * 0.90,
            max_x=max_x,
            font_size=font_size,
            printed_font=printed_font,
            printed_col=printed_col,
            hw_profile=hw_profile,
            hw_pen=hw_pen,
            canvas=canvas,
            alpha_printed=alpha_printed,
            hw_batches=hw_batches,
            printed_compiler=printed_compiler,
            is_dark=is_dark,
            rng=rng,
            t_cur=t_cur,
        )
        if toks:
            drawn_lines.append(toks)
        y_cur += line_step
        wraps += 1
        if consumed <= 0 or consumed >= len(rem):
            break
        rem = rem[consumed:].lstrip()
    return drawn_lines, y_cur, t_cur


def _span_bbox(tokens: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    boxes = [t["bbox_px"] for t in tokens if t.get("bbox_px")]
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _graphic_token_to_raw(g: dict[str, Any]) -> dict[str, Any]:
    all_x = [p[0] for st in g["strokes"] for p in st["points"]]
    all_y = [p[1] for st in g["strokes"] for p in st["points"]]
    bbox = (min(all_x), min(all_y), max(all_x), max(all_y)) if all_x else (0.0, 0.0, 1.0, 1.0)
    col = g["color_rgb"]
    return {
        "char": g["token"],
        "is_ink": 1.0,
        "modality": "symbol",
        "modality_id": MODALITY_TO_ID["symbol"],
        "bbox_px": bbox,
        "strokes": g["strokes"],
        "color_hex": "#{:02x}{:02x}{:02x}".format(*col),
    }


# Worker-local state for fast multiprocessing dataset generation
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

    centers = np.array([t["center_norm"] for t in tokens], dtype=np.float32)
    is_ink = np.array([t["is_ink"] for t in tokens], dtype=np.float32)
    modalities = np.array([t["modality_id"] for t in tokens], dtype=np.int64)
    pen3d = np.stack([t["pen3d"] for t in tokens], axis=0).astype(np.float32)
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
    """V5 Real-Business Sim2Real + Rich Geometry/Function/Markup Generator (`896 x 896`)."""

    def __init__(
        self,
        roi_width: int = 896,
        roi_height: int = 896,
        pen3d_cfg: Pen3DConfig | None = None,
    ) -> None:
        self.roi_width = roi_width
        self.roi_height = roi_height
        self.pen3d_cfg = pen3d_cfg or Pen3DConfig()
        self.printed_compiler = get_printed_compiler()
        self.cjk_fonts = self.printed_compiler.get_cjk_font_names()

    def _finalize_and_warp(
        self,
        *,
        canvas: np.ndarray,
        alpha_printed: np.ndarray,
        alpha_graphics: np.ndarray,
        hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
        raw_tokens: list[dict[str, Any]],
        highlighter_spans: list[tuple[float, float, float, float]],
        theme: dict[str, Any],
        kind: str,
        is_screenshot: bool,
        warp_strength: float,
        rng: random.Random,
        seed: int,
    ) -> dict[str, Any]:
        """Composite handwriting SDF brush + highlighter + bleed-through + desk/UI border +
        EXACT 0.00px Invertible 3D Warp of image, ink mask, AND every trajectory point!
        """
        H, W = alpha_printed.shape
        is_dark = bool(theme["dark"])
        alpha_hw = np.zeros((H, W), dtype=np.uint8)

        # 1. Highlighter streaks beneath ink (just like real fluorescent marker in 136528.png!)
        if highlighter_spans and not is_dark:
            canvas = apply_highlighter_streaks(canvas, highlighter_spans, rng, is_dark_bg=is_dark)

        # 2. Composite all handwritten SDF brush layers
        for idx_p, (_k, (pen_cfg, trajs)) in enumerate(hw_batches.items()):
            if not trajs:
                continue
            rgba_f, _ = rasterize_trajectories_to_layer(trajs, pen_cfg, W, H, seed=seed + 17 + idx_p * 13)
            a = rgba_f[..., 3:4]
            rgb = rgba_f[..., :3] * 255.0
            if is_dark:
                canvas = canvas * (1.0 - a) + rgb * a
            else:
                canvas = canvas * (1.0 - a) + (rgb * 0.72 + (rgb * (canvas / 255.0)) * 0.28) * a
            alpha_hw = np.maximum(alpha_hw, np.clip(rgba_f[..., 3] * 255.0, 0, 255).astype(np.uint8))

        ink_mask = np.maximum(np.maximum(alpha_printed, alpha_hw), alpha_graphics)

        # 3. Real thin-paper reverse-side bleed-through (photo mode)
        if not is_screenshot and not is_dark:
            canvas = apply_real_paper_bleed_through(canvas, alpha_printed, rng, is_dark_bg=is_dark)

        # 4. Outer desk / book-edge / App-UI bezel framing
        canvas = apply_desk_or_ui_border(canvas, rng, mode="screenshot" if is_screenshot else "photo")

        canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)

        # 5. EXACT Invertible 3D Book-Spine Curl + Paper Wave + Camera Perspective Homography!
        border_rgb = (18, 20, 26) if is_dark else rng.choice([(82, 64, 48), (118, 92, 68), (146, 140, 132), theme["bg"]])
        warper = Invertible3DPhotoWarp(W, H, rng, strength=0.0 if is_screenshot else warp_strength)
        warped_rgb, warped_mask = warper.warp_images(canvas_u8, ink_mask, border_rgb=border_rgb)

        # Transform EVERY stroke point through the EXACT same forward map -> 0.00px alignment!
        final_tokens: list[dict[str, Any]] = []
        all_strokes_export: list[dict[str, Any]] = []
        empty_pen3d = np.zeros((self.pen3d_cfg.num_points, 4), dtype=np.float32)
        empty_pen3d[:, 2] = -1.0
        stroke_global_idx = 0
        last_valid_center = [0.05, 0.05]

        for tok in raw_tokens:
            if tok["is_ink"] < 0.5:
                # Avoid leading or consecutive duplicate `\n`
                if final_tokens and final_tokens[-1]["is_ink"] > 0.5:
                    final_tokens.append({
                        "char": "\n",
                        "is_ink": 0.0,
                        "modality": "printed",
                        "modality_id": 0,
                        "center_norm": list(last_valid_center),
                        "pen3d": empty_pen3d,
                    })
                continue

            warped_sts: list[dict[str, Any]] = []
            in_bounds = False
            for st in tok["strokes"]:
                pts = st["points"]
                if len(pts) < 2:
                    continue
                xy = np.array([[p[0], p[1]] for p in pts], dtype=np.float32)
                wxy = warper.forward_points(xy)
                new_pts = []
                for k_p in range(len(pts)):
                    wx, wy = float(wxy[k_p, 0]), float(wxy[k_p, 1])
                    if 4.0 <= wx <= W - 4.0 and 4.0 <= wy <= H - 4.0:
                        in_bounds = True
                    new_pts.append([round(float(np.clip(wx, 1.0, W - 1.0)), 2), round(float(np.clip(wy, 1.0, H - 1.0)), 2), pts[k_p][2], pts[k_p][3]])
                warped_sts.append({
                    "pen_state": st.get("pen_state", "down"),
                    "base_width_px": st["base_width_px"],
                    "start_time_ms": st["start_time_ms"],
                    "end_time_ms": st["end_time_ms"],
                    "points": new_pts,
                })

            if not warped_sts or not in_bounds:
                continue

            center_norm, pen3d = encode_char_strokes_to_center_pen3d(warped_sts, W, H, self.pen3d_cfg)
            last_valid_center = [round(center_norm[0], 5), round(center_norm[1], 5)]
            char_idx_cur = sum(1 for t in final_tokens if t["is_ink"] > 0.5)
            for st in warped_sts:
                all_strokes_export.append({
                    "stroke_id": f"s{stroke_global_idx:04d}",
                    "stroke_index": stroke_global_idx,
                    "char_index": char_idx_cur,
                    "char": tok["char"],
                    "source_type": tok["modality"],
                    "pen_state": st["pen_state"],
                    "color_hex": tok.get("color_hex", "#1e293b"),
                    "base_width_px": st["base_width_px"],
                    "start_time_ms": st["start_time_ms"],
                    "end_time_ms": st["end_time_ms"],
                    "points_px": st["points"],
                })
                stroke_global_idx += 1

            final_tokens.append({
                "char": tok["char"],
                "is_ink": 1.0,
                "modality": tok["modality"],
                "modality_id": tok["modality_id"],
                "center_norm": list(last_valid_center),
                "pen3d": pen3d,
            })

        # Strip trailing `\n`
        while final_tokens and final_tokens[-1]["is_ink"] < 0.5:
            final_tokens.pop()

        # 6. Realistic camera optics (cast shadows, color temp, DoF blur, ISO noise, JPEG — zero pixel shift!)
        img_final = apply_camera_optics(warped_rgb, rng, is_dark_bg=is_dark, is_screenshot=is_screenshot)

        return {
            "image": img_final,
            "width": W,
            "height": H,
            "kind": kind,
            "ink_mask": warped_mask,
            "text": "".join(t["char"] for t in final_tokens),
            "tokens": final_tokens,
            "strokes": all_strokes_export,
            "total_duration_ms": round(all_strokes_export[-1]["end_time_ms"], 1) if all_strokes_export else 0.0,
            "theme": theme["name"],
        }

    def _add_markup_annotations(
        self,
        *,
        line_token_groups: list[list[dict[str, Any]]],
        canvas: np.ndarray,
        alpha_printed: np.ndarray,
        alpha_graphics: np.ndarray,
        hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
        is_dark: bool,
        rng: random.Random,
        t_cur: float,
        W: int,
        H: int,
        max_markups: int = 5,
    ) -> tuple[list[dict[str, Any]], float]:
        """Dynamically add rich teacher/student markups (圈/划线/波浪线/指向箭头+批注/对勾/错叉/大括号/涂改)
        anchored directly onto rendered text spans!
        """
        markup_tokens: list[dict[str, Any]] = []
        valid_groups = [g for g in line_token_groups if len(g) >= 2]
        if not valid_groups:
            return markup_tokens, t_cur

        red_col = (248, 113, 113) if is_dark else rng.choice(MARKUP_RED_COLORS)
        blue_col = (96, 165, 250) if is_dark else rng.choice(MARKUP_BLUE_COLORS)
        dark_col = (226, 232, 240) if is_dark else rng.choice(MARKUP_DARK_COLORS)

        n_marks = rng.randint(1, max_markups)
        chosen_types = rng.sample(
            ["circle", "wavy", "underline", "pointer_arrow", "check_cross", "brace", "scribble"],
            k=min(n_marks, 7),
        )
        t = float(t_cur)

        for mtype in chosen_types:
            grp = rng.choice(valid_groups)
            col = rng.choice([red_col, red_col, blue_col, dark_col])

            if mtype == "circle":
                # Circle 1-4 consecutive characters (e.g., option, keyword, or final answer!)
                k_len = min(len(grp), rng.randint(1, 4))
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb:
                    g, t = build_circle_markup(bb, col, rng, t, width_px=rng.uniform(2.0, 2.8))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "wavy":
                hi_w = max(1, min(14, len(grp)))
                k_len = rng.randint(min(3, hi_w), hi_w)
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb and (bb[2] - bb[0]) >= 36.0:
                    g, t = build_wavy_markup(bb[0], bb[2], min(H - 12.0, bb[3] + 5.0), col, rng, t, width_px=rng.uniform(1.8, 2.5))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "underline":
                hi_u = max(1, min(16, len(grp)))
                k_len = rng.randint(min(2, hi_u), hi_u)
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb and (bb[2] - bb[0]) >= 28.0:
                    g, t = build_underline_markup(
                        bb[0] - 2.0, bb[2] + 2.0, min(H - 12.0, bb[3] + 4.0),
                        col, rng, t, width_px=rng.uniform(1.8, 2.5), double=(rng.random() < 0.30),
                    )
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "pointer_arrow":
                # Point from a span to open whitespace (right margin or below) + write short red/blue margin note!
                k_len = min(len(grp), rng.randint(1, 3))
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb:
                    sx = 0.5 * (bb[0] + bb[2])
                    sy = bb[3] + 3.0
                    # Choose open target direction (right margin if space, else downward-right)
                    if bb[2] < W - 210.0:
                        ex = min(W - 140.0, bb[2] + rng.uniform(55.0, 120.0))
                        ey = float(np.clip(sy + rng.uniform(-25.0, 45.0), 60.0, H - 55.0))
                        sx = bb[2] + 4.0
                        sy = 0.5 * (bb[1] + bb[3])
                    else:
                        ex = float(np.clip(sx + rng.uniform(-70.0, 70.0), 80.0, W - 150.0))
                        ey = min(H - 48.0, sy + rng.uniform(38.0, 72.0))
                    g, t = build_pointer_arrow((sx, sy), (ex, ey), col, rng, t, width_px=rng.uniform(1.9, 2.6), curved=(rng.random() < 0.72))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))
                    # Optionally write a short handwritten teacher annotation right at the arrow tip!
                    if rng.random() < 0.65 and ex < W - 110.0:
                        note = rng.choice(MARGIN_ANNOTATIONS)
                        note_col_hex = "#{:02x}{:02x}{:02x}".format(*col)
                        note_pen = resolve_pen_preset("teacher_red", color_override=note_col_hex, width_override_px=2.0)
                        n_toks, _, t, _ = _draw_text_span_onto_canvas(
                            text=note, modality="handwritten", x_start=ex + 6.0, baseline_y=ey + 8.0,
                            max_x=W - 18.0, font_size=rng.uniform(20.0, 26.0),
                            printed_font=self.cjk_fonts[0], printed_col=col,
                            hw_profile="teacher_red", hw_pen=note_pen,
                            canvas=canvas, alpha_printed=alpha_printed, hw_batches=hw_batches,
                            printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t,
                        )
                        markup_tokens.extend(n_toks)

            elif mtype == "check_cross":
                bb = _span_bbox(grp)
                if bb:
                    cx_m = min(W - 38.0, bb[2] + rng.uniform(18.0, 48.0))
                    cy_m = 0.5 * (bb[1] + bb[3])
                    sz = rng.uniform(24.0, 42.0)
                    if rng.random() < 0.65:
                        g, t = build_check_markup(cx_m, cy_m, sz, red_col, rng, t, width_px=rng.uniform(2.4, 3.2))
                    else:
                        g, t = build_cross_markup(cx_m, cy_m, sz, red_col, rng, t, width_px=rng.uniform(2.2, 3.0))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], red_col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "brace" and len(valid_groups) >= 2:
                # Curly brace grouping two adjacent lines on left or right
                idx_g = rng.randint(0, len(valid_groups) - 2)
                b1 = _span_bbox(valid_groups[idx_g])
                b2 = _span_bbox(valid_groups[idx_g + 1])
                if b1 and b2 and 25.0 <= (b2[3] - b1[1]) <= 220.0:
                    if rng.random() < 0.5 and min(b1[0], b2[0]) > 36.0:
                        bx = min(b1[0], b2[0]) - 14.0
                        facing = "left"
                    else:
                        bx = min(W - 28.0, max(b1[2], b2[2]) + 16.0)
                        facing = "right"
                    g, t = build_brace_markup(bx, b1[1], b2[3], col, rng, t, facing=facing, width_px=rng.uniform(1.9, 2.5))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "scribble":
                k_len = min(len(grp), rng.randint(1, 4))
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb:
                    g, t = build_scribble_markup(bb, dark_col, rng, t, width_px=rng.uniform(2.0, 2.8))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], dark_col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

        return markup_tokens, t

    def generate_full_image_sample(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]] | None = None,
        *,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
        forced_kind: str | None = None,
    ) -> dict[str, Any]:
        """Generate ONE V5 real-business full image with synchronized text + geometry/function/markup trajectories!"""
        rng = random.Random(seed)
        W = int(canvas_width or self.roi_width)
        H = int(canvas_height or self.roi_height)

        # If custom `page_lines` passed (e.g. Web UI live demo or held-out standard exam), render cleanly!
        if page_lines is not None:
            return self._generate_custom_lines_page(seed, page_lines, W, H, rng)

        if forced_kind is None:
            r = rng.random()
            if r < 0.26:
                kind = "real_exam_question"
            elif r < 0.48:
                kind = "diagram_math_problem"
            elif r < 0.64:
                kind = "notebook_handwriting"
            elif r < 0.78:
                kind = "textbook_table_blank"
            elif r < 0.90:
                kind = "digital_screenshot"
            else:
                kind = "large_wide_and_vocab"
        else:
            kind = forced_kind

        is_screenshot = kind == "digital_screenshot"
        if is_screenshot:
            theme = {"name": "digital_white", "bg": (253, 253, 255), "dark": False}
        else:
            theme = _sample_bg_theme(rng, allow_dark=(kind not in ("notebook_handwriting", "textbook_table_blank")))
        is_dark = bool(theme["dark"])

        base_rgb = np.array(theme["bg"], dtype=np.float32)
        if not is_screenshot:
            base_rgb = np.clip(base_rgb + np.array([rng.uniform(-5, 5) for _ in range(3)], dtype=np.float32), 10, 254)
        canvas = np.broadcast_to(base_rgb, (H, W, 3)).copy()
        alpha_printed = np.zeros((H, W), dtype=np.uint8)
        alpha_graphics = np.zeros((H, W), dtype=np.uint8)
        hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]] = {}
        highlighter_spans: list[tuple[float, float, float, float]] = []

        printed_font = rng.choice(self.cjk_fonts)
        printed_col = rng.choice(PRINTED_COLORS_DARK if is_dark else PRINTED_COLORS_LIGHT)
        hw_profile = rng.choice(HAND_PROFILES)
        hw_pen_id = rng.choice(HW_PENS_LIGHT)
        hw_col_override = rng.choice(HW_COLORS_DARK) if is_dark else None

        raw_tokens: list[dict[str, Any]] = []
        line_groups: list[list[dict[str, Any]]] = []
        t_cur = 0.0
        nl_tok = {"char": "\n", "is_ink": 0.0, "modality": "printed", "modality_id": 0, "strokes": []}

        def _append_line(toks: list[dict[str, Any]], *, for_markup: bool = True) -> None:
            if not toks:
                return
            if raw_tokens and raw_tokens[-1]["is_ink"] > 0.5:
                raw_tokens.append(nl_tok)
            raw_tokens.extend(toks)
            if for_markup:
                line_groups.append(toks)

        # ======================================================================
        # REGIME 1: REAL EXAM QUESTION (Dense small print + student work + rich markups!)
        # ======================================================================
        if kind == "real_exam_question":
            prob = rng.choice(REAL_EXAM_PROBLEMS)
            stem_lines = list(prob["stem"])
            hw_lines = list(prob["hw"])
            # 45% mix in fresh 3,755-GB2312 random sentences so Qwen3.5-2B covers ALL 3,755 chars!
            if rng.random() < 0.45:
                stem_lines = [sample_random_gb2312_line(rng, 18, 30) for _ in range(rng.randint(2, 3))]
                hw_lines = [sample_random_gb2312_line(rng, 10, 18) for _ in range(rng.randint(1, 2))]

            fs_p = rng.uniform(19.0, 26.0)  # Dense small exam print (24-38 chars/line on 896px!)
            fs_h = fs_p * rng.uniform(1.05, 1.28)
            hw_pen = resolve_pen_preset(hw_pen_id, color_override=hw_col_override, width_override_px=float(np.clip(fs_h * 0.062, 1.6, 3.0)))

            x_left = rng.uniform(42.0, 76.0)
            x_right = W - rng.uniform(44.0, 78.0)
            y_cur = rng.uniform(48.0, 105.0)
            p_step = fs_p * rng.uniform(1.52, 1.85)

            for s_line in stem_lines:
                if y_cur > H * 0.56:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=H * 0.58,
                    max_x=x_right, font_size=fs_p, line_step=p_step,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)
                    if toks and rng.random() < 0.22:
                        k_hl = min(len(toks), rng.randint(3, 8))
                        bb_hl = _span_bbox(toks[:k_hl])
                        if bb_hl:
                            highlighter_spans.append(bb_hl)

            # Optional compact geometry or function diagram in the middle!
            if rng.random() < 0.42 and y_cur < H - 300:
                diag_w = rng.uniform(220.0, 300.0)
                diag_h = rng.uniform(175.0, 225.0)
                dx0 = rng.uniform(x_left + 20.0, max(x_left + 25.0, x_right - diag_w - 20.0))
                diag_box = (dx0, y_cur + 8.0, dx0 + diag_w, y_cur + 8.0 + diag_h)
                if rng.random() < 0.52:
                    g_list, lbls, t_cur = build_geometry_diagram(diag_box, rng, t_cur, is_handwritten=False, color_rgb=printed_col)
                else:
                    g_list, lbls, t_cur = build_function_graph(diag_box, rng, t_cur, is_handwritten=False, axis_color=printed_col, curve_color=printed_col)
                diag_toks = []
                for g in g_list:
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], g["color_rgb"], is_dark)
                    diag_toks.append(_graphic_token_to_raw(g))
                for lb in lbls:
                    lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                        text=lb["text"], modality=lb["modality"], x_start=lb["xy"][0], baseline_y=lb["xy"][1] + lb["font_size"] * 0.85,
                        max_x=W - 14.0, font_size=lb["font_size"], printed_font=printed_font, printed_col=lb["color_rgb"],
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    )
                    diag_toks.extend(lt)
                _append_line(diag_toks, for_markup=False)
                y_cur += diag_h + 24.0

            y_cur += rng.uniform(14.0, 30.0)
            h_step = fs_h * rng.uniform(1.62, 1.98)
            for h_line in hw_lines:
                if y_cur > H - 75:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=h_line, modality="handwritten", x_start=x_left + rng.uniform(0.0, 24.0),
                    y_cur=y_cur, y_max=H - 68, max_x=x_right, font_size=fs_h, line_step=h_step,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            # Rich teacher/student markups anchored ONLY on text lines!
            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, W=W, H=H, max_markups=4,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.55, 1.0)

        # ======================================================================
        # REGIME 2: DIAGRAM MATH/PHYSICS PROBLEM (Prominent Geometry OR Function Plot + Text + Markups!)
        # ======================================================================
        elif kind == "diagram_math_problem":
            fs_p = rng.uniform(21.0, 27.0)
            fs_h = fs_p * rng.uniform(1.02, 1.24)
            hw_pen = resolve_pen_preset(hw_pen_id, color_override=hw_col_override, width_override_px=float(np.clip(fs_h * 0.06, 1.6, 3.0)))
            x_left, x_right = rng.uniform(44.0, 70.0), W - rng.uniform(44.0, 70.0)
            y_cur = rng.uniform(48.0, 76.0)

            prob = rng.choice(REAL_EXAM_PROBLEMS[:6])
            for s_line in prob["stem"][:2]:
                if y_cur > 220.0:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=220.0,
                    max_x=x_right, font_size=fs_p, line_step=fs_p * 1.62,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            # Large centerpiece Geometry Figure OR Function Plot!
            is_hw_diag = rng.random() < 0.35
            diag_col = (224, 232, 244) if is_dark else (rng.choice(MARKUP_BLUE_COLORS) if is_hw_diag else printed_col)
            curve_col = (96, 165, 250) if is_dark else (rng.choice(MARKUP_RED_COLORS + MARKUP_BLUE_COLORS) if rng.random() < 0.45 else diag_col)
            diag_h = rng.uniform(260.0, 330.0)
            diag_w = rng.uniform(330.0, 470.0)
            dx0 = rng.uniform(x_left + 20.0, max(x_left + 30.0, x_right - diag_w - 20.0))
            diag_box = (dx0, y_cur + 10.0, dx0 + diag_w, y_cur + 10.0 + diag_h)

            if rng.random() < 0.48:
                g_list, lbls, t_cur = build_geometry_diagram(diag_box, rng, t_cur, is_handwritten=is_hw_diag, color_rgb=diag_col)
            else:
                g_list, lbls, t_cur = build_function_graph(diag_box, rng, t_cur, is_handwritten=is_hw_diag, axis_color=diag_col, curve_color=curve_col)

            diag_toks = []
            for g in g_list:
                _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], g["color_rgb"], is_dark)
                diag_toks.append(_graphic_token_to_raw(g))
            for lb in lbls:
                lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=lb["text"], modality=lb["modality"], x_start=lb["xy"][0], baseline_y=lb["xy"][1] + lb["font_size"] * 0.85,
                    max_x=W - 16.0, font_size=lb["font_size"], printed_font=printed_font, printed_col=lb["color_rgb"],
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                )
                diag_toks.extend(lt)
            _append_line(diag_toks, for_markup=False)
            y_cur += diag_h + 28.0

            # Handwritten student derivation beneath the diagram
            for h_line in prob["hw"][:2]:
                if y_cur > H - 72:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=h_line, modality="handwritten", x_start=x_left + 12.0, y_cur=y_cur, y_max=H - 68,
                    max_x=x_right, font_size=fs_h, line_step=fs_h * 1.72,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, W=W, H=H, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.45, 0.95)

        # ======================================================================
        # REGIME 3: LINED NOTEBOOK HANDWRITING (Blue rules + red margin + dense handwriting + markups!)
        # ======================================================================
        elif kind == "notebook_handwriting":
            fs_h = rng.uniform(26.0, 35.0)
            line_step = fs_h * rng.uniform(1.85, 2.22)
            y_start = rng.uniform(68.0, 118.0)
            x_left = rng.uniform(62.0, 94.0)
            x_right = W - rng.uniform(48.0, 80.0)

            # Draw realistic notebook blue/green horizontal lines + red top/left margin rules!
            nb_im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
            dr_nb = ImageDraw.Draw(nb_im)
            rule_col = rng.choice([(172, 198, 224), (168, 208, 192), (186, 196, 210)])
            for ry in np.arange(y_start + fs_h * 0.96, H - 36, line_step):
                dr_nb.line([(28, int(ry)), (W - 28, int(ry))], fill=rule_col, width=1)
            if rng.random() < 0.7:
                dr_nb.line([(int(x_left - 14), 24), (int(x_left - 14), H - 24)], fill=(224, 152, 152), width=1)
                dr_nb.line([(28, int(y_start - 14)), (W - 28, int(y_start - 14))], fill=(214, 148, 148), width=2)
            canvas = np.asarray(nb_im, dtype=np.float32)

            hw_pen = resolve_pen_preset(rng.choice(["gel_blue", "ballpoint_blue", "gel_black", "fountain_black"]), width_override_px=float(np.clip(fs_h * 0.058, 1.8, 3.0)))
            if rng.random() < 0.52:
                nb_lines = list(rng.choice(NOTEBOOK_PARAGRAPHS))
            else:
                nb_lines = [sample_random_gb2312_line(rng, 14, 22) for _ in range(rng.randint(4, 6))]

            y_cur = y_start
            for nl in nb_lines:
                if y_cur + fs_h > H - 64:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=nl, modality="handwritten", x_start=x_left + rng.uniform(-4.0, 10.0),
                    y_cur=y_cur, y_max=H - 64, max_x=x_right, font_size=fs_h, line_step=line_step,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                rng=rng, t_cur=t_cur, W=W, H=H, max_markups=4,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.60, 1.05)

        # ======================================================================
        # REGIME 4: TEXTBOOK TABLE & FILL-IN-THE-BLANK (matching 87153.png!)
        # ======================================================================
        elif kind == "textbook_table_blank":
            headers, rows = rng.choice(TEXTBOOK_TABLE_SETS)
            n_rows = len(rows) + 1
            x1_t, x2_t = rng.uniform(54.0, 82.0), W - rng.uniform(54.0, 82.0)
            y1_t = rng.uniform(92.0, 148.0)
            row_h = rng.uniform(96.0, 122.0)
            y2_t = min(H - 90.0, y1_t + row_h * n_rows)
            row_h = (y2_t - y1_t) / n_rows

            tw = x2_t - x1_t
            c1 = x1_t + tw * 0.34
            c2 = x1_t + tw * 0.70
            col_xs = [c1, c2]
            row_ys = [y1_t + row_h * r_i for r_i in range(1, n_rows)]

            # Tinted colored header strip (like 87153.png warm terracotta/blue header!)
            hdr_tint = rng.choice([(228, 196, 178), (192, 214, 236), (198, 226, 206)])
            canvas[int(y1_t) : int(y1_t + row_h), int(x1_t) : int(x2_t)] = np.array(hdr_tint, dtype=np.float32)

            grid_col = (96, 98, 108)
            g_tbl, t_cur = build_table_grid(x1_t, y1_t, x2_t, y2_t, col_xs, row_ys, grid_col, t_cur, width_px=1.6)
            tbl_toks = []
            for g in g_tbl:
                _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], grid_col, False)
                tbl_toks.append(_graphic_token_to_raw(g))
            _append_line(tbl_toks, for_markup=False)

            fs_p = rng.uniform(21.0, 26.0)
            fs_h = fs_p * 1.12
            hw_pen = resolve_pen_preset(rng.choice(["gel_black", "gel_blue", "pencil_gray"]), width_override_px=2.1)
            cell_bounds = [(x1_t + 10, c1 - 8), (c1 + 10, c2 - 8), (c2 + 10, x2_t - 8)]

            # Header row (printed)
            hdr_toks = []
            for col_i, h_txt in enumerate(headers):
                lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=h_txt, modality="printed", x_start=cell_bounds[col_i][0] + 12, baseline_y=y1_t + row_h * 0.62,
                    max_x=cell_bounds[col_i][1], font_size=fs_p + 2, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                )
                hdr_toks.extend(lt)
            _append_line(hdr_toks, for_markup=True)

            # Data rows: col 0 & 1 printed, col 2 handwritten answer!
            for r_i, (v0, v1, v2) in enumerate(rows):
                ry_base = y1_t + (r_i + 1) * row_h + row_h * 0.62
                row_toks = []
                for col_i, (val, mod) in enumerate([(v0, "printed"), (v1, "printed"), (v2, "handwritten")]):
                    lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                        text=val, modality=mod, x_start=cell_bounds[col_i][0], baseline_y=ry_base,
                        max_x=cell_bounds[col_i][1], font_size=fs_h if mod == "handwritten" else fs_p,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    )
                    row_toks.extend(lt)
                _append_line(row_toks, for_markup=True)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                rng=rng, t_cur=t_cur, W=W, H=H, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.45, 0.90)

        # ======================================================================
        # REGIME 5: DIGITAL APP / TABLET SCREENSHOT (matching 10512.jpeg!)
        # ======================================================================
        elif kind == "digital_screenshot":
            prob = rng.choice(REAL_EXAM_PROBLEMS)
            accent_col = rng.choice(HEADER_ACCENT_COLORS)
            fs_p = rng.uniform(21.0, 27.0)
            hw_pen = resolve_pen_preset(rng.choice(["gel_red", "gel_blue"]), width_override_px=2.4)
            x_left, x_right = 64.0, W - 64.0
            y_cur = 62.0

            # Colored section header line
            hdr = rng.choice(["变式四：平面向量共线定理的推论", "典例精讲：二次函数与几何综合", "高频易错题专项训练", "考点突破：受力分析与图像"])
            toks_h, _, t_cur, _ = _draw_text_span_onto_canvas(
                text=hdr, modality="printed", x_start=x_left, baseline_y=y_cur + fs_p * 0.9,
                max_x=x_right, font_size=fs_p + 2, printed_font=printed_font, printed_col=accent_col,
                hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
            )
            _append_line(toks_h, for_markup=True)
            y_cur += fs_p * 1.95

            for s_line in prob["stem"][:3]:
                if y_cur > H - 340:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=H - 335,
                    max_x=x_right, font_size=fs_p, line_step=fs_p * 1.68,
                    printed_font=printed_font, printed_col=(28, 30, 36),
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            # Crisp vector geometry or function plot below stem
            if y_cur < H - 295:
                diag_box = (x_left + 40.0, y_cur + 14.0, x_left + 440.0, y_cur + 284.0)
                if rng.random() < 0.50:
                    g_list, lbls, t_cur = build_geometry_diagram(diag_box, rng, t_cur, is_handwritten=False, color_rgb=(28, 30, 36))
                else:
                    g_list, lbls, t_cur = build_function_graph(diag_box, rng, t_cur, is_handwritten=False, axis_color=(28, 30, 36), curve_color=accent_col)
                diag_toks = []
                for g in g_list:
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], g["color_rgb"], False)
                    diag_toks.append(_graphic_token_to_raw(g))
                for lb in lbls:
                    lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                        text=lb["text"], modality="printed", x_start=lb["xy"][0], baseline_y=lb["xy"][1] + lb["font_size"] * 0.85,
                        max_x=W - 24.0, font_size=lb["font_size"], printed_font=printed_font, printed_col=lb["color_rgb"],
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    )
                    diag_toks.extend(lt)
                _append_line(diag_toks, for_markup=False)

            # 55% add tablet stylus annotations (circle / wavy / arrow) on the screenshot!
            if rng.random() < 0.55:
                m_toks, t_cur = self._add_markup_annotations(
                    line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                    alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                    rng=rng, t_cur=t_cur, W=W, H=H, max_markups=3,
                )
                _append_line(m_toks, for_markup=False)
            warp_strength = 0.0

        # ======================================================================
        # REGIME 6: LARGE/WIDE-SPAN + REPEATED-CHAR STRESS + 3,755 GB2312 VOCAB BOOSTER
        # ======================================================================
        else:
            sub = rng.random()
            if sub < 0.45:
                # Pure 3,755-GB2312 multi-line mixed vocab booster (prevents ANY Chinese char forgetting!)
                fs = rng.uniform(28.0, 42.0)
                hw_pen = resolve_pen_preset(hw_pen_id, color_override=hw_col_override, width_override_px=float(np.clip(fs * 0.06, 1.8, 3.2)))
                y_cur = rng.uniform(64.0, 110.0)
                for _ in range(rng.randint(4, 6)):
                    if y_cur + fs > H - 70:
                        break
                    txt = sample_random_gb2312_line(rng, 12, 20)
                    mod = rng.choice(["printed", "handwritten"])
                    toks, _, t_cur, _ = _draw_text_span_onto_canvas(
                        text=txt, modality=mod, x_start=rng.uniform(46.0, 74.0), baseline_y=y_cur + fs * 0.9,
                        max_x=W - 46.0, font_size=fs, printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    )
                    _append_line(toks, for_markup=True)
                    y_cur += fs * rng.uniform(1.85, 2.25)
            elif sub < 0.72:
                # Giant / wide-span characters (80-195px!) + long wavy/underline/arrow spanning 350-650px!
                fs = rng.uniform(82.0, 185.0)
                hw_pen = resolve_pen_preset(hw_pen_id, color_override=hw_col_override, width_override_px=float(np.clip(fs * 0.048, 3.2, 8.0)))
                txt = "".join(rng.choice(GB2312_L1_POOL + "0123456789x=+") for _ in range(rng.randint(2, 4)))
                mod = rng.choice(["printed", "handwritten"])
                y_cur = rng.uniform(140.0, H * 0.50)
                toks, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=txt, modality=mod, x_start=rng.uniform(55.0, 110.0), baseline_y=y_cur + fs * 0.85,
                    max_x=W - 55.0, font_size=fs, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    aspect_override=rng.uniform(1.05, 1.60) if mod == "handwritten" else None,
                )
                _append_line(toks, for_markup=True)
            else:
                # Repeated-character stress + classic 6-line mixed exam page
                p_lines = sample_full_page_spec(rng) if rng.random() < 0.6 else [[(rng.choice(REPEATED_STRESS_LINES), rng.choice(["printed", "handwritten"]))]]
                return self._generate_custom_lines_page(seed, p_lines, W, H, rng, add_markups=True, warp_strength=rng.uniform(0.0, 0.75))

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, W=W, H=H, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.0, 0.85)

        return self._finalize_and_warp(
            canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
            hw_batches=hw_batches, raw_tokens=raw_tokens, highlighter_spans=highlighter_spans,
            theme=theme, kind=kind, is_screenshot=is_screenshot, warp_strength=warp_strength,
            rng=rng, seed=seed,
        )

    def _generate_custom_lines_page(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]],
        W: int,
        H: int,
        rng: random.Random,
        *,
        add_markups: bool = False,
        warp_strength: float = 0.0,
    ) -> dict[str, Any]:
        theme = rng.choice(BG_THEMES[:4])
        is_dark = bool(theme["dark"])
        canvas = np.broadcast_to(np.array(theme["bg"], dtype=np.float32), (H, W, 3)).copy()
        alpha_printed = np.zeros((H, W), dtype=np.uint8)
        alpha_graphics = np.zeros((H, W), dtype=np.uint8)
        hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]] = {}

        printed_font = rng.choice(self.cjk_fonts)
        printed_col = rng.choice(PRINTED_COLORS_LIGHT)
        hw_profile = rng.choice(["student_neat", "student_fast", "hand_neat", "hand_cursive"])

        n_lines = max(1, len(page_lines))
        max_ch = max(1, max(sum(len(t.replace(" ", "")) for t, _ in segs) for segs in page_lines))
        base_fs = float(np.clip(min((W - 90.0) / max(1.0, max_ch * 0.96), (H - 110.0) / max(1.0, n_lines * 2.0)), 24.0, 54.0))
        hw_pen = resolve_pen_preset(rng.choice(["gel_blue", "gel_black", "fountain_black"]), width_override_px=float(np.clip(base_fs * 0.06, 1.8, 3.0)))

        y_start = 58.0 if n_lines > 1 else max(60.0, (H - base_fs) * 0.45)
        line_step = max(base_fs * 1.95, (H - 120.0) / max(1, n_lines))

        raw_tokens: list[dict[str, Any]] = []
        line_groups: list[list[dict[str, Any]]] = []
        t_cur = 0.0
        nl_tok = {"char": "\n", "is_ink": 0.0, "modality": "printed", "modality_id": 0, "strokes": []}

        for l_idx, segs in enumerate(page_lines):
            y_cur = y_start + l_idx * line_step
            if y_cur + base_fs > H - 20:
                break
            x_cur = 60.0
            lt_all: list[dict[str, Any]] = []
            for seg_text, mod in segs:
                lt, x_cur, t_cur, _ = _draw_text_span_onto_canvas(
                    text=seg_text, modality=mod, x_start=x_cur, baseline_y=y_cur + base_fs * 0.9,
                    max_x=W - 44.0, font_size=base_fs, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                )
                lt_all.extend(lt)
                x_cur += base_fs * 0.22
            if lt_all:
                if raw_tokens:
                    raw_tokens.append(nl_tok)
                raw_tokens.extend(lt_all)
                line_groups.append(lt_all)

        if add_markups:
            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, W=W, H=H, max_markups=3,
            )
            if m_toks:
                raw_tokens.append(nl_tok)
                raw_tokens.extend(m_toks)

        return self._finalize_and_warp(
            canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
            hw_batches=hw_batches, raw_tokens=raw_tokens, highlighter_spans=[],
            theme=theme, kind="custom", is_screenshot=(warp_strength == 0.0), warp_strength=warp_strength,
            rng=rng, seed=seed,
        )

    def generate_line_sample(self, seed: int, segments: list[tuple[str, str]] | None = None) -> dict[str, Any]:
        rng = random.Random(seed)
        segs = segments if segments is not None else sample_line_spec(rng)
        return self.generate_full_image_sample(seed=seed, page_lines=[segs], canvas_width=self.roi_width, canvas_height=self.roi_height)

    def generate_full_page_sample(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]] | None = None,
        page_width: int = 896,
        page_height: int = 896,
    ) -> dict[str, Any]:
        if page_lines is None:
            res = self.generate_full_image_sample(seed=seed, canvas_width=page_width, canvas_height=page_height)
        else:
            res = self.generate_full_image_sample(seed=seed, page_lines=page_lines, canvas_width=page_width, canvas_height=page_height)
        res["chars"] = [
            {"char": t["char"], "modality": t["modality"], "center_norm": t["center_norm"]}
            for t in res["tokens"]
            if t["is_ink"] > 0.5
        ]
        return res

    def build_dataset_to_disk(
        self,
        out_dir: str | Path,
        *,
        num_train: int = 36000,
        num_val: int = 300,
        num_pages: int = 16,
        base_seed: int = 3026,
        num_workers: int = 48,
    ) -> dict[str, Any]:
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
                            print(f"[DataGen V5] {split}: {idx + 1}/{count} ({time.time()-t_sp:.1f}s)", flush=True)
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
                                    f"[DataGen V5] {split}: {done}/{count} ({rate:.1f} imgs/s, {time.time()-t_sp:.1f}s)",
                                    flush=True,
                                )
            return records

        train_recs = _write_split("train", num_train, 0)
        val_recs = _write_split("val", num_val, 400_000)

        page_recs: list[dict[str, Any]] = []
        # Diverse held-out showcase pages spanning all real-business + diagram + markup regimes!
        page_kinds = ["real_exam_question", "diagram_math_problem", "notebook_handwriting", "textbook_table_blank", "digital_screenshot"]
        for p_idx in range(num_pages):
            if p_idx < 4:
                # Keep 4 classic 6-line mixed exam pages too for direct apples-to-apples comparison!
                pg = self.generate_full_page_sample(
                    seed=base_seed + 800_000 + p_idx,
                    page_lines=sample_full_page_spec(random.Random(base_seed + 800_000 + p_idx)),
                    page_width=canvas_size,
                    page_height=canvas_size,
                )
            else:
                pg = self.generate_full_image_sample(
                    seed=base_seed + 800_000 + p_idx,
                    canvas_width=canvas_size,
                    canvas_height=canvas_size,
                    forced_kind=page_kinds[p_idx % len(page_kinds)],
                )
                pg["chars"] = [
                    {"char": t["char"], "modality": t["modality"], "center_norm": t["center_norm"]}
                    for t in pg["tokens"]
                    if t["is_ink"] > 0.5
                ]
            pid = f"page_{p_idx:03d}"
            img_rel = f"full_pages/{pid}.png"
            gt_rel = f"full_pages/{pid}_gt.json"
            pg["image"].save(out_path / img_rel, format="PNG")
            gt_payload = {
                "page_id": pid,
                "kind": pg["kind"],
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
            page_recs.append({"id": pid, "kind": pg["kind"], "image": img_rel, "gt": gt_rel, "text": pg["text"]})

        total_train_tokens = sum(len(r["modalities"]) for r in train_recs)
        total_symbols = sum(sum(1 for m in r["modalities"] if m == "symbol") for r in train_recs)
        summary = {
            "version": "V5-RealDomain-RichGraphics",
            "num_train": len(train_recs),
            "total_train_ink_tokens": total_train_tokens,
            "total_train_symbol_tokens": total_symbols,
            "num_val": len(val_recs),
            "num_pages": len(page_recs),
            "canvas_width": canvas_size,
            "canvas_height": canvas_size,
            "pen3d_points": self.pen3d_cfg.num_points,
            "pen3d_dim": 4,
            "arcsinh_tau": self.pen3d_cfg.arcsinh_tau,
            "elapsed_sec": round(time.time() - t0, 1),
            "fonts": list(self.cjk_fonts),
            "pages": page_recs,
        }
        (out_path / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build Img2Draw V5 Real-Domain + Rich Graphics & Markup dataset.")
    parser.add_argument("--out-dir", type=str, default="img2draw/data_v5_realdomain")
    parser.add_argument("--num-train", type=int, default=36000)
    parser.add_argument("--num-val", type=int, default=300)
    parser.add_argument("--num-pages", type=int, default=16)
    parser.add_argument("--canvas-size", type=int, default=896)
    parser.add_argument("--pen3d-points", type=int, default=128)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--seed", type=int, default=3026)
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
