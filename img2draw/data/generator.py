"""Img2Draw V7 Real-Photo-First + Blender Cycles 3D + Rich Graphics & Markup Dataset Generator.

Generates 93%+ realistic smartphone-captured document photos alongside 4% clean digital screenshots and
3% wide/vocabulary stress samples with 0.00px exact synchronized trajectories for Printed Text +
Handwritten Text + Geometry Diagrams + Function Graphs + Tables + Teacher/Student Markup Symbols:

Photo Realism Engine:
- ~78% of real-photo scenes are re-textured directly onto pre-rendered Blender Cycles 3D GPU scenes
  (`dewarp/synthetic_v1`: 87,205 real raytraced scenes across arch_bulge, perspective_tilt,
  cross_fold_creases, stapled_corner_curl, book_gutter_wave, handheld_saddle_droop × 6 lighting modes
  × 4 desk surfaces + 3D pens + under-sheets) with exact 0.00px BM alignment, zero old-text ghosting,
  arbitrary orientation/aspect (portrait 3:4, 90°-rotated landscape 4:3, square 1:1, wide 16:9, close-up),
  and exact visible-UV safe layout boxes.
- ~22% of real-photo scenes use upgraded physically based linear-light procedural optics: wood/fabric/
  plaid/grid-mat desks, soft-shaded edge finger/thumb/pen occluders (zero overlap with GT ink),
  multi-shape irregular cast shadows, 3D paper fold creases, fiber grain, faint diagonal watermarks,
  reverse-side bleed-through, edge DoF blur, chromatic aberration, CMOS grain, and JPEG compression.
- 5% `screen_photo`: authentic smartphone photographing a laptop/tablet monitor (bezel, taskbar, LCD Moire,
  cool cast, bloom, perspective tilt).

Real-Business Layout Realism:
- Aspect ratio distribution directly calibrated to real `classify/imgs` photos (~48% portrait 3:4,
  ~30% landscape 4:3, ~10% square, ~7% wide 16:9, ~5% tall phone) — ZERO forced square letterbox!
- Authentic K-12 exam layouts: exam headers/footers, side-by-side text + right-aligned geometry/function
  diagrams, printed fill-in-the-blank underlines with handwritten answers right on top, 2D stacked
  fractions, mixed student/teacher pen colors (faint graphite pencil + blue/black + red corrections),
  natural handwriting baseline slope, denser 55-85% vertical page fill, and full 42,248+ K-12 corpus!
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
from .blender_retexture import DEFAULT_DEWARP_ROOT, PreparedBlenderScene, get_blender_scene_pool
from .corpus import (
    GB2312_L1_POOL,
    MARGIN_ANNOTATIONS,
    MATH_2D_FRACTIONS,
    NOTEBOOK_PARAGRAPHS,
    REAL_EXAM_PROBLEMS,
    REPEATED_STRESS_LINES,
    TEXTBOOK_TABLE_SETS,
    sample_full_page_spec,
    sample_line_spec,
    sample_random_gb2312_line,
    sample_real_english_problem,
    sample_real_k12_problem,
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
    apply_edge_finger_or_pen_occluder,
    apply_faint_exam_watermark,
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
    {"name": "white_exam", "bg": (244, 244, 241), "dark": False, "weight": 0.28},
    {"name": "warm_paper", "bg": (239, 232, 217), "dark": False, "weight": 0.24},
    {"name": "cool_exam", "bg": (230, 236, 243), "dark": False, "weight": 0.20},
    {"name": "dim_photo", "bg": (214, 210, 202), "dark": False, "weight": 0.16},
    {"name": "cream_book", "bg": (244, 238, 222), "dark": False, "weight": 0.10},
    {"name": "tablet_dark", "bg": (26, 30, 38), "dark": True, "weight": 0.02},
]


def _sample_bg_theme(rng: random.Random, *, allow_dark: bool = False) -> dict[str, Any]:
    pool = BG_THEMES if allow_dark else [t for t in BG_THEMES if not t["dark"]]
    weights = [float(t["weight"]) for t in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


PRINTED_COLORS_LIGHT = [(24, 26, 32), (34, 38, 46), (48, 52, 62), (62, 66, 74)]
PRINTED_COLORS_DARK = [(232, 236, 244), (214, 222, 235)]
HEADER_ACCENT_COLORS = [(34, 72, 178), (186, 48, 42), (24, 118, 86), (112, 52, 168)]
MARKUP_RED_COLORS = [(208, 38, 36), (186, 32, 46), (222, 56, 44)]
MARKUP_BLUE_COLORS = [(26, 78, 178), (32, 98, 198)]
MARKUP_DARK_COLORS = [(32, 36, 44), (62, 66, 74)]
GRAPHITE_PENCIL_COLORS = ["#52565e", "#60646c", "#6c7078", "#484c54"]
HW_PENS_WEIGHTED: list[tuple[str, float]] = [
    ("gel_black", 0.28),
    ("gel_blue", 0.22),
    ("pencil_gray", 0.22),
    ("ballpoint_blue", 0.12),
    ("fountain_black", 0.08),
    ("gel_red", 0.08),
]
HW_COLORS_DARK = ["#f1f5f9", "#60a5fa", "#fbbf24", "#f87171"]
HAND_PROFILES = ["student_neat", "student_fast", "teacher_red", "pencil_sketch"] + [
    f"hand_{k}" for k in ("neat", "neatest", "neat_round", "neat_slant", "neat_slim", "cursive", "hurried", "upright")
]

EXAM_HEADERS: list[str] = [
    "八年级数学期末复习卷（一）",
    "高途 · 悉之AI学  专题精练",
    "2026学年九年级物理巩固练习",
    "初二数学同步训练  第2页 共4页",
    "高中数学必修一  函数与方程",
    "七年级下册语文阅读专项练习",
    "中考真题精选 · 几何综合突破",
    "单元测试卷  姓名：____ 得分：____",
]

FILL_IN_BLANK_ITEMS: list[tuple[str, str, str]] = [
    ("1. 若 2x - 5 = 7，则 x = ", "6", " 。"),
    ("2. 三角形内角和等于 ", "180°", " 。"),
    ("3. 已知反比例函数 y=k/x 过(2,3)，则 k = ", "6", " 。"),
    ("4. 分解因式：x² - 9 = ", "(x+3)(x-3)", " 。"),
    ("5. 在△ABC中，AB=AC，∠A=40°，则∠B = ", "70°", " 。"),
    ("6. 声音在空气中的传播速度约为 ", "340m/s", " 。"),
    ("7. 实验室制取二氧化碳常用大理石和 ", "稀盐酸", " 反应。"),
    ("8. 若 a + b = 5，ab = 6，则 a² + b² = ", "13", " 。"),
    ("9. 一次函数 y = 2x - 4 与x轴交点为 ", "(2,0)", " 。"),
    ("10. 我国历史上第一个统一的多民族国家是 ", "秦朝", " 。"),
    ("11. He has ", "lived", " in Beijing for five years."),
    ("12. The book is so ", "interesting", " that I love it."),
]


def _sample_hw_pen(
    rng: random.Random,
    *,
    width_px: float,
    is_dark: bool = False,
    force_pencil_prob: float = 0.0,
) -> PenPresetConfig:
    if is_dark:
        pid = rng.choice(["gel_black", "gel_blue", "fountain_black"])
        return resolve_pen_preset(pid, color_override=rng.choice(HW_COLORS_DARK), width_override_px=width_px)
    if force_pencil_prob > 0.0 and rng.random() < force_pencil_prob:
        pid = "pencil_gray"
    else:
        pids = [p for p, _ in HW_PENS_WEIGHTED]
        ws = [w for _, w in HW_PENS_WEIGHTED]
        pid = rng.choices(pids, weights=ws, k=1)[0]
    col_ov = rng.choice(GRAPHITE_PENCIL_COLORS) if pid == "pencil_gray" else None
    w_adj = width_px * rng.uniform(0.78, 0.96) if pid == "pencil_gray" else width_px
    return resolve_pen_preset(pid, color_override=col_ov, width_override_px=max(1.25, w_adj))


def _sample_native_resolution(kind: str, rng: random.Random) -> tuple[int, int]:
    """Sample 32px-aligned `(W, H)` calibrated to real `classify/imgs` aspect ratios (~48% 3:4 portrait,
    ~30% 4:3 landscape, ~10% square, ~7% wide 16:9, ~5% tall phone).
    """
    if kind == "digital_screenshot":
        return rng.choices(
            [(1120, 512), (640, 1024), (1024, 768), (896, 896), (1152, 640)],
            weights=[0.30, 0.30, 0.16, 0.12, 0.12],
            k=1,
        )[0]
    if kind == "screen_photo":
        return rng.choices(
            [(768, 1024), (1024, 768), (704, 960), (960, 704), (1152, 640)],
            weights=[0.32, 0.30, 0.14, 0.14, 0.10],
            k=1,
        )[0]
    if kind == "textbook_table_blank":
        return rng.choices(
            [(1024, 768), (960, 704), (768, 1024), (896, 896), (768, 576)],
            weights=[0.34, 0.16, 0.28, 0.12, 0.10],
            k=1,
        )[0]
    if kind == "notebook_handwriting":
        return rng.choices(
            [(768, 1024), (1024, 768), (704, 960), (896, 896), (768, 576)],
            weights=[0.38, 0.30, 0.14, 0.10, 0.08],
            k=1,
        )[0]
    if kind == "large_wide_and_vocab":
        return rng.choices(
            [(1024, 512), (1024, 768), (896, 896), (768, 1024), (1152, 640)],
            weights=[0.24, 0.24, 0.22, 0.18, 0.12],
            k=1,
        )[0]
    # Main real-photo exam / diagram / English / cluttered multi-Q regimes -> match `classify/imgs`!
    return rng.choices(
        [(768, 1024), (704, 960), (1024, 768), (960, 704), (768, 576), (896, 896), (1152, 640), (640, 1024)],
        weights=[0.34, 0.16, 0.18, 0.08, 0.06, 0.08, 0.05, 0.05],
        k=1,
    )[0]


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

    scale = font_size_px * profile.scale_mult * rng.uniform(0.92, 1.08)
    aspect = aspect_override if aspect_override is not None else rng.uniform(0.92, 1.08)
    slant_rad = math.radians(profile.slant_deg + rng.uniform(-3.0, 3.0))
    shear = math.tan(slant_rad)
    bob_y = rng.uniform(-0.05, 0.05) * font_size_px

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
    a = (alpha_u8[sy0 : sy0 + ch, sx0 : sx0 + cw].astype(np.float32) / 255.0)[..., None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    roi = canvas_f32[dy0 : dy0 + ch, dx0 : dx0 + cw]
    if is_dark_bg:
        canvas_f32[dy0 : dy0 + ch, dx0 : dx0 + cw] = roi * (1.0 - a) + col * a
    else:
        canvas_f32[dy0 : dy0 + ch, dx0 : dx0 + cw] = roi * (1.0 - a) + (col * (roi / 255.0) * 0.25 + col * 0.75) * a


def _draw_graphic_strokes_aa(
    canvas_f32: np.ndarray,
    ink_mask_u8: np.ndarray,
    strokes: list[dict[str, Any]],
    color_rgb: tuple[int, int, int],
    is_dark_bg: bool,
    opacity: float = 0.92,
) -> None:
    """Fast antialiased rasterization of geometry, function curves, tables, and markups."""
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
    y_bounds: tuple[float, float] | None = None,
    hw_slope: float = 0.0,
) -> tuple[list[dict[str, Any]], float, float, int]:
    """Render one horizontal text span (printed or handwritten) with optional natural handwriting slope."""
    H, W = alpha_printed.shape
    y_lo_lim = float(y_bounds[0]) if y_bounds is not None else 2.0
    y_hi_lim = float(y_bounds[1]) if y_bounds is not None else (H - 4.0)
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
            if bx2 > max_x or by2 > y_hi_lim or by1 < y_lo_lim or bx1 < 2:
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
                alpha_printed[dy0 : dy0 + ch_h, dx0 : dx0 + ch_w] = np.maximum(
                    alpha_printed[dy0 : dy0 + ch_h, dx0 : dx0 + ch_w],
                    ga[sy0 : sy0 + ch_h, sx0 : sx0 + ch_w],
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
            local_by = baseline_y + hw_slope * (x_cur - x_start)
            res = _render_handwritten_char(
                ch, x_cur, local_by, font_size * rng.uniform(0.94, 1.08),
                hw_profile, hw_pen, rng, t_cur, aspect_override=aspect_override,
            )
            if res is None or not res["strokes"]:
                x_cur += font_size * 0.42
                consumed = idx_ch + 1
                continue
            bx1, by1, bx2, by2 = res["bbox_px"]
            if bx2 > max_x or by2 > y_hi_lim or by1 < y_lo_lim or bx1 < 2:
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
    y_bounds: tuple[float, float] | None = None,
) -> tuple[list[list[dict[str, Any]]], float, float]:
    rem = text
    drawn_lines: list[list[dict[str, Any]]] = []
    wraps = 0
    hw_slope = rng.uniform(-0.022, 0.022) if modality == "handwritten" else 0.0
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
            y_bounds=y_bounds,
            hw_slope=hw_slope,
        )
        if toks:
            drawn_lines.append(toks)
        y_cur += line_step
        wraps += 1
        if consumed <= 0 or consumed >= len(rem):
            break
        rem = rem[consumed:].lstrip()
    return drawn_lines, y_cur, t_cur


def _draw_fill_in_blank_line(
    *,
    prefix: str,
    answer: str,
    suffix: str,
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
    alpha_graphics: np.ndarray,
    hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
    printed_compiler: Any,
    is_dark: bool,
    rng: random.Random,
    t_cur: float,
    y_bounds: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Render an authentic printed fill-in-the-blank underline with handwritten student answer right on top!"""
    out_toks: list[dict[str, Any]] = []
    t_pre, x_cur, t_cur, _ = _draw_text_span_onto_canvas(
        text=prefix, modality="printed", x_start=x_start, baseline_y=baseline_y,
        max_x=max_x - font_size * 4.0, font_size=font_size, printed_font=printed_font, printed_col=printed_col,
        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
        hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
        y_bounds=y_bounds,
    )
    out_toks.extend(t_pre)
    blank_x0 = x_cur + 4.0
    ans_fs = font_size * rng.uniform(1.02, 1.20)
    t_ans, x_ans_end, t_cur, _ = _draw_text_span_onto_canvas(
        text=answer, modality="handwritten", x_start=blank_x0 + 6.0, baseline_y=baseline_y - 2.0,
        max_x=max_x - font_size * 1.4, font_size=ans_fs, printed_font=printed_font, printed_col=printed_col,
        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
        hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
        y_bounds=y_bounds,
    )
    blank_x1 = min(max_x - font_size * 0.8, max(x_ans_end + 10.0, blank_x0 + font_size * 2.6))
    if blank_x1 > blank_x0 + 18.0:
        ul_y = baseline_y + 3.0
        pts = [
            [round(blank_x0 + (blank_x1 - blank_x0) * (i / 11.0), 2), round(ul_y, 2), 0.86, round(t_cur + i * 7.0, 1)]
            for i in range(12)
        ]
        st = {
            "pen_state": "down",
            "base_width_px": round(max(1.2, font_size * 0.06), 2),
            "start_time_ms": pts[0][3],
            "end_time_ms": pts[-1][3],
            "points": pts,
        }
        _draw_graphic_strokes_aa(canvas, alpha_graphics, [st], printed_col, is_dark)
        out_toks.append({
            "char": "<prim:line>",
            "is_ink": 1.0,
            "modality": "symbol",
            "modality_id": MODALITY_TO_ID["symbol"],
            "bbox_px": (blank_x0, ul_y - 2.0, blank_x1, ul_y + 2.0),
            "strokes": [st],
            "color_hex": "#{:02x}{:02x}{:02x}".format(*printed_col),
        })
        t_cur = pts[-1][3] + 24.0
    out_toks.extend(t_ans)
    x_cur = blank_x1 + 5.0
    if suffix and x_cur < max_x - font_size * 0.8:
        t_suf, _, t_cur, _ = _draw_text_span_onto_canvas(
            text=suffix, modality="printed", x_start=x_cur, baseline_y=baseline_y,
            max_x=max_x, font_size=font_size, printed_font=printed_font, printed_col=printed_col,
            hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
            hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
            y_bounds=y_bounds,
        )
        out_toks.extend(t_suf)
    return out_toks, t_cur


def _draw_2d_fraction_line(
    *,
    prefix: str,
    num: str,
    den: str,
    suffix: str,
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
    alpha_graphics: np.ndarray,
    hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
    printed_compiler: Any,
    is_dark: bool,
    rng: random.Random,
    t_cur: float,
    y_bounds: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Render an authentic 2D stacked math fraction (`prefix + num/den + suffix`) with exact trajectories."""
    out_toks: list[dict[str, Any]] = []
    t_pre, x_cur, t_cur, _ = _draw_text_span_onto_canvas(
        text=prefix, modality=modality, x_start=x_start, baseline_y=baseline_y,
        max_x=max_x - font_size * 3.0, font_size=font_size, printed_font=printed_font, printed_col=printed_col,
        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
        hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
        y_bounds=y_bounds,
    )
    out_toks.extend(t_pre)
    x_cur += font_size * 0.18

    sub_fs = max(12.0, font_size * 0.72)
    bar_y = baseline_y - font_size * 0.34
    x_frac0 = x_cur
    t_num, x_num_end, t_cur, _ = _draw_text_span_onto_canvas(
        text=num, modality=modality, x_start=x_frac0 + 4.0, baseline_y=bar_y - 4.0,
        max_x=max_x - font_size * 1.2, font_size=sub_fs, printed_font=printed_font, printed_col=printed_col,
        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
        hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
        y_bounds=y_bounds,
    )
    t_den, x_den_end, t_cur, _ = _draw_text_span_onto_canvas(
        text=den, modality=modality, x_start=x_frac0 + 4.0, baseline_y=bar_y + sub_fs * 1.05,
        max_x=max_x - font_size * 1.2, font_size=sub_fs, printed_font=printed_font, printed_col=printed_col,
        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
        hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
        y_bounds=y_bounds,
    )
    bar_x2 = max(x_num_end, x_den_end, x_frac0 + font_size * 0.9) + 4.0
    if t_num and t_den and bar_x2 < max_x:
        bar_pts = [
            [round(x_frac0 + (bar_x2 - x_frac0) * (i / 9.0), 2), round(bar_y, 2), 0.88, round(t_cur + i * 8.0, 1)]
            for i in range(10)
        ]
        bar_col = printed_col if modality == "printed" else (
            int(hw_pen.color_hex[1:3], 16), int(hw_pen.color_hex[3:5], 16), int(hw_pen.color_hex[5:7], 16)
        )
        bar_st = {
            "pen_state": "down",
            "base_width_px": round(max(1.3, font_size * 0.065), 2),
            "start_time_ms": bar_pts[0][3],
            "end_time_ms": bar_pts[-1][3],
            "points": bar_pts,
        }
        _draw_graphic_strokes_aa(canvas, alpha_graphics, [bar_st], bar_col, is_dark)
        bar_tok = {
            "char": "<prim:line>",
            "is_ink": 1.0,
            "modality": "symbol",
            "modality_id": MODALITY_TO_ID["symbol"],
            "bbox_px": (x_frac0, bar_y - 2.0, bar_x2, bar_y + 2.0),
            "strokes": [bar_st],
            "color_hex": "#{:02x}{:02x}{:02x}".format(*bar_col),
        }
        t_cur = bar_pts[-1][3] + 25.0
        out_toks.extend(t_num)
        out_toks.append(bar_tok)
        out_toks.extend(t_den)
        x_cur = bar_x2 + font_size * 0.22

    if suffix and x_cur < max_x - font_size * 1.2:
        t_suf, _, t_cur, _ = _draw_text_span_onto_canvas(
            text=suffix, modality=modality, x_start=x_cur, baseline_y=baseline_y,
            max_x=max_x, font_size=font_size, printed_font=printed_font, printed_col=printed_col,
            hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
            hw_batches=hw_batches, printed_compiler=printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
            y_bounds=y_bounds,
        )
        out_toks.extend(t_suf)
    return out_toks, t_cur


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


_WORKER_GEN: SyntheticDatasetGenerator | None = None
_WORKER_OUT_DIR: Path | None = None


def _init_worker(
    out_dir_str: str,
    canvas_size: int,
    pen3d_points: int,
    arcsinh_tau: float,
    blender_ratio: float,
    dewarp_root: str,
) -> None:
    global _WORKER_GEN, _WORKER_OUT_DIR
    _WORKER_OUT_DIR = Path(out_dir_str)
    _WORKER_GEN = SyntheticDatasetGenerator(
        roi_width=canvas_size,
        roi_height=canvas_size,
        pen3d_cfg=Pen3DConfig(num_points=pen3d_points, arcsinh_tau=arcsinh_tau),
        blender_photo_ratio=blender_ratio,
        dewarp_root=dewarp_root,
    )


def _worker_generate_one(task: tuple[str, int, int]) -> dict[str, Any] | None:
    split, idx, seed = task
    assert _WORKER_GEN is not None and _WORKER_OUT_DIR is not None
    sample = _WORKER_GEN.generate_full_image_sample(seed=seed, split=split)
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
        "render_backend": sample.get("render_backend", "procedural_photo"),
        "blender_mode": sample.get("blender_mode"),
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
    """V7 Real-Photo-First + Blender Cycles 3D Re-Texturing + Native Multi-Resolution Dataset Generator."""

    def __init__(
        self,
        roi_width: int = 1024,
        roi_height: int = 1024,
        pen3d_cfg: Pen3DConfig | None = None,
        *,
        blender_photo_ratio: float = 0.78,
        dewarp_root: str | Path = DEFAULT_DEWARP_ROOT,
    ) -> None:
        self.roi_width = roi_width
        self.roi_height = roi_height
        self.pen3d_cfg = pen3d_cfg or Pen3DConfig()
        self.blender_photo_ratio = float(np.clip(blender_photo_ratio, 0.0, 1.0))
        self.dewarp_root = Path(dewarp_root)
        self.printed_compiler = get_printed_compiler()
        self.cjk_fonts = self.printed_compiler.get_cjk_font_names()
        self.en_fonts = self.printed_compiler.get_english_font_names()

    def _get_blender_pool(self, split: str = "train"):
        if self.blender_photo_ratio <= 0.0:
            return None
        return get_blender_scene_pool(root=self.dewarp_root, split=split)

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
        is_screen_photo: bool,
        warp_strength: float,
        rng: random.Random,
        seed: int,
        border_mode: str | None = None,
        blender_scene: PreparedBlenderScene | None = None,
        add_watermark: bool = False,
    ) -> dict[str, Any]:
        """Composite handwriting SDF brush + highlighter + bleed-through + optional watermark, then render via
        EITHER exact Blender Cycles 3D Re-Texturing OR linear-light procedural real-photo optics!
        """
        H, W = alpha_printed.shape
        is_dark = bool(theme["dark"]) and (blender_scene is None)
        alpha_hw = np.zeros((H, W), dtype=np.uint8)

        # 0. Optional ultra-faint diagonal exam paper watermark (under ink, non-target)
        if add_watermark and not is_dark and not is_screenshot:
            wm_font_name = self.cjk_fonts[0] if self.cjk_fonts else None
            wm_font_path = self.printed_compiler.fonts.get(wm_font_name) if wm_font_name else None
            canvas = apply_faint_exam_watermark(canvas, rng, font_path=wm_font_path, is_dark_bg=is_dark)

        # 1. Highlighter streaks beneath ink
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

        # 3. Thin exam-paper reverse-side bleed-through (in flat space so it bends with 3D paper creases!)
        if not is_screenshot and not is_screen_photo and not is_dark:
            bleed_src = np.maximum(alpha_printed, alpha_graphics)
            canvas = apply_real_paper_bleed_through(canvas, bleed_src, rng, is_dark_bg=is_dark, prob=0.58)

        # 4. Choose render backend: Blender Cycles 3D Re-Texturing OR Upgraded Procedural Optics!
        if blender_scene is not None:
            flat_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
            img_optics, final_mask_u8 = blender_scene.composite_flat_page(flat_u8, ink_mask, rng)
            final_rgb_u8 = np.asarray(img_optics, dtype=np.uint8)
            # 16% chance: add a clean margin finger/thumb or pen-tip resting strictly outside GT ink!
            if rng.random() < 0.16:
                final_rgb_u8 = apply_edge_finger_or_pen_occluder(final_rgb_u8, final_mask_u8, rng)
            render_backend = "blender_3d"
            blender_mode = blender_scene.mode
            theme_name = f"blender_{blender_scene.photo_mode}"

            def _map_pts(xy_np: np.ndarray) -> np.ndarray:
                return blender_scene.forward_points(xy_np, W, H)
        else:
            b_mode = border_mode or ("screen_photo" if is_screen_photo else ("screenshot" if is_screenshot else "photo"))
            canvas = apply_desk_or_ui_border(canvas, rng, mode=b_mode)
            canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
            border_rgb = (
                (18, 20, 26)
                if (is_dark or is_screen_photo)
                else rng.choice([(82, 64, 48), (118, 92, 68), (146, 140, 132), theme["bg"]])
            )
            warper = Invertible3DPhotoWarp(W, H, rng, strength=0.0 if is_screenshot else warp_strength)
            warped_rgb, final_mask_u8 = warper.warp_images(canvas_u8, ink_mask, border_rgb=border_rgb)
            # 24% chance on procedural real photos: add soft-shaded finger/thumb or pen resting on empty edge!
            if not is_screenshot and not is_screen_photo and rng.random() < 0.24:
                warped_rgb = apply_edge_finger_or_pen_occluder(warped_rgb, final_mask_u8, rng)
            img_optics = apply_camera_optics(
                warped_rgb,
                rng,
                is_dark_bg=is_dark,
                is_screenshot=is_screenshot,
                is_screen_photo=is_screen_photo,
            )
            final_rgb_u8 = np.asarray(img_optics, dtype=np.uint8)
            render_backend = "screen_photo" if is_screen_photo else ("screenshot" if is_screenshot else "procedural_photo")
            blender_mode = None
            theme_name = theme["name"]

            def _map_pts(xy_np: np.ndarray) -> np.ndarray:
                return warper.forward_points(xy_np)

        # 5. Transform EVERY stroke point through EXACT forward map -> 0.00px alignment!
        final_tokens: list[dict[str, Any]] = []
        all_strokes_export: list[dict[str, Any]] = []
        empty_pen3d = np.zeros((self.pen3d_cfg.num_points, 4), dtype=np.float32)
        empty_pen3d[:, 2] = -1.0
        stroke_global_idx = 0
        last_valid_center = [0.05, 0.05]

        for tok in raw_tokens:
            if len(final_tokens) >= 265:
                break
            if tok["is_ink"] < 0.5:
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
            xs_c: list[float] = []
            ys_c: list[float] = []
            for st in tok["strokes"]:
                pts = st["points"]
                if len(pts) < 2:
                    continue
                xy = np.array([[p[0], p[1]] for p in pts], dtype=np.float32)
                wxy = _map_pts(xy)
                new_pts = []
                for k_p in range(len(pts)):
                    wx, wy = float(wxy[k_p, 0]), float(wxy[k_p, 1])
                    if 3.0 <= wx <= W - 3.0 and 3.0 <= wy <= H - 3.0:
                        in_bounds = True
                    fx = float(np.clip(wx, 1.0, W - 1.0))
                    fy = float(np.clip(wy, 1.0, H - 1.0))
                    xs_c.append(fx)
                    ys_c.append(fy)
                    new_pts.append([round(fx, 2), round(fy, 2), pts[k_p][2], pts[k_p][3]])
                warped_sts.append({
                    "pen_state": st.get("pen_state", "down"),
                    "base_width_px": round(max(1.0, float(st["base_width_px"])), 2),
                    "start_time_ms": st["start_time_ms"],
                    "end_time_ms": st["end_time_ms"],
                    "points": new_pts,
                })

            if not warped_sts or not in_bounds:
                continue

            # Extra safety on Blender scenes: skip any stray markup stroke whose center fell off the paper sheet!
            if blender_scene is not None and xs_c:
                mx_i = int(np.clip(round(float(np.mean(xs_c))), 0, W - 1))
                my_i = int(np.clip(round(float(np.mean(ys_c))), 0, H - 1))
                if blender_scene.fg_mask[my_i, mx_i] < 0.45:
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

        while final_tokens and final_tokens[-1]["is_ink"] < 0.5:
            final_tokens.pop()

        return {
            "image": Image.fromarray(final_rgb_u8, mode="RGB"),
            "width": W,
            "height": H,
            "kind": kind,
            "render_backend": render_backend,
            "blender_mode": blender_mode,
            "ink_mask": final_mask_u8,
            "text": "".join(t["char"] for t in final_tokens),
            "tokens": final_tokens,
            "strokes": all_strokes_export,
            "total_duration_ms": round(all_strokes_export[-1]["end_time_ms"], 1) if all_strokes_export else 0.0,
            "theme": theme_name,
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
        safe_box: tuple[float, float, float, float],
        max_markups: int = 5,
    ) -> tuple[list[dict[str, Any]], float]:
        """Add rich teacher/student markups strictly inside `safe_box = (x_left, y_top, x_right, y_bot)`."""
        markup_tokens: list[dict[str, Any]] = []
        valid_groups = [g for g in line_token_groups if len(g) >= 2]
        if not valid_groups:
            return markup_tokens, t_cur

        sx0, sy0, sx1, sy1 = safe_box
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
                k_len = min(len(grp), rng.randint(1, 4))
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb:
                    g, t = build_circle_markup(bb, col, rng, t, width_px=rng.uniform(1.9, 2.7))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "wavy":
                hi_w = max(1, min(14, len(grp)))
                k_len = rng.randint(min(3, hi_w), hi_w)
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb and (bb[2] - bb[0]) >= 34.0:
                    g, t = build_wavy_markup(bb[0], bb[2], min(sy1 - 8.0, bb[3] + 5.0), col, rng, t, width_px=rng.uniform(1.7, 2.4))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "underline":
                hi_u = max(1, min(16, len(grp)))
                k_len = rng.randint(min(2, hi_u), hi_u)
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb and (bb[2] - bb[0]) >= 26.0:
                    g, t = build_underline_markup(
                        bb[0] - 2.0, bb[2] + 2.0, min(sy1 - 8.0, bb[3] + 4.0),
                        col, rng, t, width_px=rng.uniform(1.7, 2.4), double=(rng.random() < 0.30),
                    )
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "pointer_arrow":
                k_len = min(len(grp), rng.randint(1, 3))
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb:
                    sx = 0.5 * (bb[0] + bb[2])
                    sy = bb[3] + 3.0
                    if bb[2] < sx1 - 165.0:
                        ex = min(sx1 - 105.0, bb[2] + rng.uniform(45.0, 95.0))
                        ey = float(np.clip(sy + rng.uniform(-22.0, 38.0), sy0 + 26.0, sy1 - 36.0))
                        sx = bb[2] + 4.0
                        sy = 0.5 * (bb[1] + bb[3])
                    else:
                        ex = float(np.clip(sx + rng.uniform(-60.0, 60.0), sx0 + 30.0, sx1 - 115.0))
                        ey = min(sy1 - 34.0, sy + rng.uniform(32.0, 62.0))
                    g, t = build_pointer_arrow((sx, sy), (ex, ey), col, rng, t, width_px=rng.uniform(1.8, 2.5), curved=(rng.random() < 0.72))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))
                    if rng.random() < 0.65 and ex < sx1 - 85.0:
                        note = rng.choice(MARGIN_ANNOTATIONS)
                        note_col_hex = "#{:02x}{:02x}{:02x}".format(*col)
                        note_pen = resolve_pen_preset("teacher_red", color_override=note_col_hex, width_override_px=1.9)
                        n_toks, _, t, _ = _draw_text_span_onto_canvas(
                            text=note, modality="handwritten", x_start=ex + 6.0, baseline_y=ey + 8.0,
                            max_x=sx1 - 4.0, font_size=rng.uniform(18.0, 24.0),
                            printed_font=self.cjk_fonts[0], printed_col=col,
                            hw_profile="teacher_red", hw_pen=note_pen,
                            canvas=canvas, alpha_printed=alpha_printed, hw_batches=hw_batches,
                            printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t,
                            y_bounds=(sy0, sy1),
                        )
                        markup_tokens.extend(n_toks)

            elif mtype == "check_cross":
                bb = _span_bbox(grp)
                if bb and bb[2] < sx1 - 32.0:
                    cx_m = min(sx1 - 22.0, bb[2] + rng.uniform(16.0, 40.0))
                    cy_m = float(np.clip(0.5 * (bb[1] + bb[3]), sy0 + 22.0, sy1 - 22.0))
                    sz = rng.uniform(22.0, 36.0)
                    if rng.random() < 0.65:
                        g, t = build_check_markup(cx_m, cy_m, sz, red_col, rng, t, width_px=rng.uniform(2.2, 3.0))
                    else:
                        g, t = build_cross_markup(cx_m, cy_m, sz, red_col, rng, t, width_px=rng.uniform(2.0, 2.8))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], red_col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "brace" and len(valid_groups) >= 2:
                idx_g = rng.randint(0, len(valid_groups) - 2)
                b1 = _span_bbox(valid_groups[idx_g])
                b2 = _span_bbox(valid_groups[idx_g + 1])
                if b1 and b2 and 24.0 <= (b2[3] - b1[1]) <= 210.0:
                    if rng.random() < 0.5 and min(b1[0], b2[0]) > sx0 + 22.0:
                        bx = min(b1[0], b2[0]) - 12.0
                        facing = "left"
                    else:
                        bx = min(sx1 - 14.0, max(b1[2], b2[2]) + 14.0)
                        facing = "right"
                    g, t = build_brace_markup(bx, b1[1], b2[3], col, rng, t, facing=facing, width_px=rng.uniform(1.8, 2.4))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

            elif mtype == "scribble":
                k_len = min(len(grp), rng.randint(1, 4))
                i0 = rng.randint(0, max(0, len(grp) - k_len))
                bb = _span_bbox(grp[i0 : i0 + k_len])
                if bb:
                    g, t = build_scribble_markup(bb, dark_col, rng, t, width_px=rng.uniform(1.9, 2.6))
                    _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], dark_col, is_dark)
                    markup_tokens.append(_graphic_token_to_raw(g))

        return markup_tokens, t

    def _draw_diagram_in_box(
        self,
        *,
        diag_box: tuple[float, float, float, float],
        is_hw_diag: bool,
        diag_col: tuple[int, int, int],
        curve_col: tuple[int, int, int],
        prefer_geometry: float,
        printed_font: str,
        hw_profile: str,
        hw_pen: PenPresetConfig,
        canvas: np.ndarray,
        alpha_printed: np.ndarray,
        alpha_graphics: np.ndarray,
        hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]],
        is_dark: bool,
        rng: random.Random,
        t_cur: float,
        safe_box: tuple[float, float, float, float],
    ) -> tuple[list[dict[str, Any]], float]:
        if rng.random() < prefer_geometry:
            g_list, lbls, t_cur = build_geometry_diagram(diag_box, rng, t_cur, is_handwritten=is_hw_diag, color_rgb=diag_col)
        else:
            g_list, lbls, t_cur = build_function_graph(diag_box, rng, t_cur, is_handwritten=is_hw_diag, axis_color=diag_col, curve_color=curve_col)
        diag_toks: list[dict[str, Any]] = []
        for g in g_list:
            _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], g["color_rgb"], is_dark)
            diag_toks.append(_graphic_token_to_raw(g))
        for lb in lbls:
            lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                text=lb["text"], modality=lb["modality"], x_start=lb["xy"][0], baseline_y=lb["xy"][1] + lb["font_size"] * 0.85,
                max_x=safe_box[2] - 4.0, font_size=lb["font_size"], printed_font=printed_font, printed_col=lb["color_rgb"],
                hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                y_bounds=(safe_box[1], safe_box[3]),
            )
            diag_toks.extend(lt)
        return diag_toks, t_cur

    def generate_full_image_sample(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]] | None = None,
        *,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
        forced_kind: str | None = None,
        split: str = "train",
    ) -> dict[str, Any]:
        """Generate ONE V7 Real-Photo-First multi-resolution image (93% authentic camera photos powered by
        Blender Cycles 3D scenes + linear-light camera optics, 4% digital screenshots, 3% vocab stress).
        """
        rng = random.Random(seed)
        out_size = int(canvas_width or self.roi_width)

        if page_lines is not None:
            return self._generate_custom_lines_page(seed, page_lines, out_size, out_size, rng)

        if forced_kind is None:
            r = rng.random()
            if r < 0.24:
                kind = "real_exam_question"
            elif r < 0.45:
                kind = "diagram_math_problem"
            elif r < 0.58:
                kind = "notebook_handwriting"
            elif r < 0.69:
                kind = "english_and_bilingual"
            elif r < 0.78:
                kind = "textbook_table_blank"
            elif r < 0.88:
                kind = "cluttered_small_multi_q"
            elif r < 0.93:
                kind = "screen_photo"
            elif r < 0.97:
                kind = "digital_screenshot"
            else:
                kind = "large_wide_and_vocab"
        else:
            kind = forced_kind

        W, H = _sample_native_resolution(kind, rng)
        is_screenshot = kind == "digital_screenshot"
        is_screen_photo = kind == "screen_photo"
        is_real_paper_photo = (not is_screenshot) and (not is_screen_photo)

        # Acquire a pre-rendered Blender Cycles 3D scene for ~78% of real-paper photo samples!
        blender_scene: PreparedBlenderScene | None = None
        if is_real_paper_photo and rng.random() < self.blender_photo_ratio:
            pool = self._get_blender_pool(split=split)
            if pool is not None and pool.available:
                blender_scene = pool.prepare_scene(W, H, rng)

        border_mode = "photo"
        if is_screenshot:
            theme = {"name": "digital_white", "bg": (253, 253, 255), "dark": False}
            border_mode = "mobile_pdf" if (H > W and rng.random() < 0.55) else "screenshot"
        elif is_screen_photo:
            theme = {"name": "lcd_screen", "bg": (248, 250, 254), "dark": False}
            border_mode = "screen_photo"
        elif blender_scene is not None:
            # Pure white paper albedo `(255, 255, 255)` so Blender Cycles shading `S` supplies 100% real paper color & lighting!
            theme = {"name": "flat_white_albedo", "bg": (255, 255, 255), "dark": False}
        else:
            allow_dark = kind == "large_wide_and_vocab"
            theme = _sample_bg_theme(rng, allow_dark=allow_dark)
        is_dark = bool(theme["dark"]) and (blender_scene is None)

        base_rgb = np.array(theme["bg"], dtype=np.float32)
        if not is_screenshot and not is_screen_photo and blender_scene is None:
            base_rgb = np.clip(base_rgb + np.array([rng.uniform(-5, 5) for _ in range(3)], dtype=np.float32), 10, 254)
        canvas = np.broadcast_to(base_rgb, (H, W, 3)).copy()
        alpha_printed = np.zeros((H, W), dtype=np.uint8)
        alpha_graphics = np.zeros((H, W), dtype=np.uint8)
        hw_batches: dict[str, tuple[PenPresetConfig, list[StrokeTrajectory]]] = {}
        highlighter_spans: list[tuple[float, float, float, float]] = []

        # Compute exact safe layout rectangle `[x_left, y_top, x_right, y_bot]`!
        if blender_scene is not None:
            u0, v0, u1, v1 = blender_scene.safe_uv_box
            x_left = u0 * W + max(10.0, W * rng.uniform(0.015, 0.045))
            x_right = u1 * W - max(10.0, W * rng.uniform(0.015, 0.045))
            y_top = v0 * H + max(10.0, H * rng.uniform(0.015, 0.050))
            y_bot = v1 * H - max(10.0, H * rng.uniform(0.015, 0.045))
        elif border_mode == "mobile_pdf":
            x_left, x_right = W * 0.06, W * 0.94
            y_top, y_bot = H * 0.16, H * 0.89
        elif border_mode == "screen_photo":
            x_left, x_right = W * 0.075, W * 0.925
            y_top, y_bot = H * 0.095, H * 0.84
        else:
            x_pad = max(36.0, W * rng.uniform(0.065, 0.10))
            x_left, x_right = x_pad, W - x_pad
            y_top = H * rng.uniform(0.085, 0.14)
            y_bot = H * rng.uniform(0.86, 0.92)

        safe_box = (x_left, y_top, x_right, y_bot)
        safe_w = max(180.0, x_right - x_left)
        safe_h = max(180.0, y_bot - y_top)
        y_bounds = (max(2.0, y_top - 8.0), min(H - 4.0, y_bot + 8.0))

        printed_font = rng.choice(self.cjk_fonts)
        en_font = rng.choice(self.en_fonts)
        printed_col = rng.choice(PRINTED_COLORS_DARK if is_dark else PRINTED_COLORS_LIGHT)
        hw_profile = rng.choice(HAND_PROFILES)
        add_watermark = is_real_paper_photo and (kind in ("real_exam_question", "diagram_math_problem", "cluttered_small_multi_q")) and (rng.random() < 0.18)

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
        # REGIME 1: REAL EXAM QUESTION (Dense K-12 multi-Q + headers + fill-in-blank + 2D fractions + mixed pens!)
        # ======================================================================
        if kind == "real_exam_question":
            fs_p = float(np.clip(min(safe_w / 30.0, safe_h / 26.0) * rng.uniform(0.85, 1.15), 14.5, 25.0))
            fs_h = fs_p * rng.uniform(1.04, 1.26)
            hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs_h * 0.062, 1.4, 2.8)), is_dark=is_dark)
            p_step = fs_p * rng.uniform(1.48, 1.76)
            h_step = fs_h * rng.uniform(1.55, 1.88)
            y_cur = y_top

            # 40% authentic exam header line (matching `86114.png`, `42773.png`, `130522.png`!)
            if rng.random() < 0.40:
                hdr_txt = rng.choice(EXAM_HEADERS)
                hdr_col = rng.choice(HEADER_ACCENT_COLORS) if rng.random() < 0.30 else printed_col
                th, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=hdr_txt, modality="printed", x_start=x_left + safe_w * rng.uniform(0.0, 0.14),
                    baseline_y=y_cur + fs_p * 0.9, max_x=x_right, font_size=fs_p + 2.0,
                    printed_font=printed_font, printed_col=hdr_col, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, hw_batches=hw_batches,
                    printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    y_bounds=y_bounds,
                )
                _append_line(th, for_markup=False)
                y_cur += p_step * 1.25

            # Optional 2D stacked fraction OR fill-in-the-blank line with handwritten answer right on top!
            r_extra = rng.random()
            if r_extra < 0.28 and y_cur < y_top + safe_h * 0.40:
                pre, num, den, suf = rng.choice(MATH_2D_FRACTIONS)
                ftoks, t_cur = _draw_2d_fraction_line(
                    prefix=pre, num=num, den=den, suffix=suf, modality="printed",
                    x_start=x_left, baseline_y=y_cur + fs_p * 1.15, max_x=x_right, font_size=fs_p,
                    printed_font=printed_font, printed_col=printed_col, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    y_bounds=y_bounds,
                )
                _append_line(ftoks, for_markup=False)
                y_cur += fs_p * 2.45
            elif r_extra < 0.56 and y_cur < y_top + safe_h * 0.40:
                pre, ans, suf = rng.choice(FILL_IN_BLANK_ITEMS)
                btoks, t_cur = _draw_fill_in_blank_line(
                    prefix=pre, answer=ans, suffix=suf, x_start=x_left, baseline_y=y_cur + fs_p * 0.92,
                    max_x=x_right, font_size=fs_p, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    alpha_graphics=alpha_graphics, hw_batches=hw_batches, printed_compiler=self.printed_compiler,
                    is_dark=is_dark, rng=rng, t_cur=t_cur, y_bounds=y_bounds,
                )
                _append_line(btoks, for_markup=True)
                y_cur += p_step * 1.25

            # Stack 2-4 realistic K-12 problems until page fills 60-85% vertically (just like real exam photos!)
            target_fill_y = y_top + safe_h * rng.uniform(0.62, 0.86)
            for p_i in range(4):
                if y_cur > min(y_bot - fs_p * 3.5, target_fill_y) or len(raw_tokens) > 205:
                    break
                if rng.random() < 0.85:
                    prob = sample_real_k12_problem(rng)
                    stem_lines = list(prob["stem"])[:3]
                    hw_lines = list(prob["hw"])[:2]
                else:
                    stem_lines = [sample_random_gb2312_line(rng, 18, 30) for _ in range(2)]
                    hw_lines = [sample_random_gb2312_line(rng, 12, 22)]

                # 42% on problem 0 when wide enough: side-by-side text on left + diagram on right!
                do_side = (p_i == 0) and (safe_w >= 460) and (y_bot - y_cur >= 230) and (rng.random() < 0.42)
                if do_side:
                    diag_w = min(safe_w * 0.36, rng.uniform(175.0, 255.0))
                    diag_h = min(y_bot - y_cur - 90.0, rng.uniform(155.0, 215.0))
                    text_max_x = x_right - diag_w - 16.0
                    y_block0 = y_cur
                    for s_line in stem_lines:
                        if y_cur > y_block0 + diag_h + 15.0 or len(raw_tokens) > 210:
                            break
                        wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                            text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_block0 + diag_h + 25.0,
                            max_x=text_max_x, font_size=fs_p, line_step=p_step,
                            printed_font=printed_font, printed_col=printed_col,
                            hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                            hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                            max_wrap_lines=2, y_bounds=y_bounds,
                        )
                        for toks in wrapped:
                            _append_line(toks, for_markup=True)
                    diag_box = (x_right - diag_w, y_block0 + 4.0, x_right - 4.0, y_block0 + 4.0 + diag_h)
                    dtoks, t_cur = self._draw_diagram_in_box(
                        diag_box=diag_box, is_hw_diag=False, diag_col=printed_col, curve_col=printed_col,
                        prefer_geometry=0.60, printed_font=printed_font, hw_profile=hw_profile, hw_pen=hw_pen,
                        canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                        hw_batches=hw_batches, is_dark=is_dark, rng=rng, t_cur=t_cur, safe_box=safe_box,
                    )
                    _append_line(dtoks, for_markup=False)
                    y_cur = max(y_cur, y_block0 + diag_h + 18.0)
                else:
                    for s_line in stem_lines:
                        if y_cur > y_bot - fs_p * 3.0 or len(raw_tokens) > 210:
                            break
                        wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                            text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_bot - fs_p * 2.5,
                            max_x=x_right, font_size=fs_p, line_step=p_step,
                            printed_font=printed_font, printed_col=printed_col,
                            hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                            hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                            max_wrap_lines=2, y_bounds=y_bounds,
                        )
                        for toks in wrapped:
                            _append_line(toks, for_markup=True)
                            if toks and rng.random() < 0.18:
                                hi_h = max(1, min(8, len(toks)))
                                bb_hl = _span_bbox(toks[: rng.randint(min(3, hi_h), hi_h)])
                                if bb_hl:
                                    highlighter_spans.append(bb_hl)

                # Student handwritten work (25% chance: mix a second red correction pen on line 2!)
                y_cur += rng.uniform(6.0, 14.0)
                for h_idx, h_line in enumerate(hw_lines):
                    if y_cur > y_bot - fs_h * 1.2 or len(raw_tokens) > 235:
                        break
                    use_pen = hw_pen
                    if h_idx == 1 and not is_dark and rng.random() < 0.28:
                        use_pen = resolve_pen_preset("gel_red", width_override_px=hw_pen.base_width_px)
                    wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=h_line, modality="handwritten", x_start=x_left + rng.uniform(4.0, 26.0),
                        y_cur=y_cur, y_max=y_bot - fs_h * 1.1, max_x=x_right, font_size=fs_h, line_step=h_step,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=use_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=2, y_bounds=y_bounds,
                    )
                    for toks in wrapped:
                        _append_line(toks, for_markup=True)
                y_cur += fs_p * rng.uniform(0.65, 1.25)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=4,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.55, 1.10)

        # ======================================================================
        # REGIME 2: DIAGRAM MATH/PHYSICS PROBLEM (50% Side-by-Side + 50% Stacked + Pencil/Pen Derivation!)
        # ======================================================================
        elif kind == "diagram_math_problem":
            fs_p = float(np.clip(min(safe_w / 28.0, safe_h / 24.0) * rng.uniform(0.88, 1.14), 15.0, 25.0))
            fs_h = fs_p * rng.uniform(1.02, 1.24)
            hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs_h * 0.060, 1.4, 2.8)), is_dark=is_dark)
            y_cur = y_top
            prob = sample_real_k12_problem(rng, subject=rng.choice(["math", "physics"]))
            is_hw_diag = rng.random() < 0.30
            diag_col = (224, 232, 244) if is_dark else (rng.choice(MARKUP_BLUE_COLORS) if is_hw_diag else printed_col)
            curve_col = (96, 165, 250) if is_dark else (rng.choice(MARKUP_RED_COLORS + MARKUP_BLUE_COLORS) if rng.random() < 0.42 else diag_col)

            if safe_w >= 460 and rng.random() < 0.50:
                # Authentic Chinese K-12 exam side-by-side: stem on LEFT, diagram on RIGHT!
                diag_w = min(safe_w * 0.42, rng.uniform(200.0, 310.0))
                diag_h = min(safe_h * 0.44, rng.uniform(180.0, 275.0))
                text_max_x = x_right - diag_w - 16.0
                y_blk = y_cur
                for s_line in prob["stem"][:3]:
                    if y_cur > y_blk + diag_h + 25.0:
                        break
                    wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_blk + diag_h + 30.0,
                        max_x=text_max_x, font_size=fs_p, line_step=fs_p * 1.56,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=2, y_bounds=y_bounds,
                    )
                    for toks in wrapped:
                        _append_line(toks, for_markup=True)
                diag_box = (x_right - diag_w, y_blk + 6.0, x_right - 4.0, y_blk + 6.0 + diag_h)
                dtoks, t_cur = self._draw_diagram_in_box(
                    diag_box=diag_box, is_hw_diag=is_hw_diag, diag_col=diag_col, curve_col=curve_col,
                    prefer_geometry=0.52, printed_font=printed_font, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, is_dark=is_dark, rng=rng, t_cur=t_cur, safe_box=safe_box,
                )
                _append_line(dtoks, for_markup=False)
                y_cur = max(y_cur, y_blk + diag_h + 20.0)
            else:
                for s_line in prob["stem"][:2]:
                    if y_cur > y_top + safe_h * 0.34:
                        break
                    wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_top + safe_h * 0.35,
                        max_x=x_right, font_size=fs_p, line_step=fs_p * 1.56,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=2, y_bounds=y_bounds,
                    )
                    for toks in wrapped:
                        _append_line(toks, for_markup=True)
                diag_h = min(safe_h * 0.40, rng.uniform(190.0, 310.0))
                diag_w = min(safe_w - 20.0, rng.uniform(250.0, 440.0))
                dx0 = rng.uniform(x_left + 8.0, max(x_left + 10.0, x_right - diag_w - 8.0))
                diag_box = (dx0, y_cur + 8.0, dx0 + diag_w, y_cur + 8.0 + diag_h)
                dtoks, t_cur = self._draw_diagram_in_box(
                    diag_box=diag_box, is_hw_diag=is_hw_diag, diag_col=diag_col, curve_col=curve_col,
                    prefer_geometry=0.50, printed_font=printed_font, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, is_dark=is_dark, rng=rng, t_cur=t_cur, safe_box=safe_box,
                )
                _append_line(dtoks, for_markup=False)
                y_cur += diag_h + 22.0

            # Student handwritten solution + optional second follow-up question below!
            for h_line in prob["hw"][:3]:
                if y_cur > y_bot - fs_h * 1.2 or len(raw_tokens) > 225:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=h_line, modality="handwritten", x_start=x_left + rng.uniform(6.0, 20.0),
                    y_cur=y_cur, y_max=y_bot - fs_h * 1.1, max_x=x_right, font_size=fs_h, line_step=fs_h * 1.66,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2, y_bounds=y_bounds,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            # Fill remaining bottom whitespace with a second short question + optional second compact diagram (like `143178.png`!)
            if (y_bot - y_cur) > fs_p * 5.0 and len(raw_tokens) < 185:
                y_cur += fs_p * 0.9
                prob2 = sample_real_k12_problem(rng, subject="math")
                for s_line in prob2["stem"][:2]:
                    if y_cur > y_bot - fs_p * 1.5 or len(raw_tokens) > 220:
                        break
                    wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_bot - fs_p * 1.4,
                        max_x=x_right, font_size=fs_p, line_step=fs_p * 1.56,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=2, y_bounds=y_bounds,
                    )
                    for toks in wrapped:
                        _append_line(toks, for_markup=True)
                if prob2["hw"] and (y_bot - y_cur) > fs_h * 1.6 and len(raw_tokens) < 235:
                    wrapped_h2, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=prob2["hw"][0], modality="handwritten", x_start=x_left + 10.0, y_cur=y_cur + 4.0,
                        y_max=y_bot - fs_h * 1.1, max_x=x_right, font_size=fs_h, line_step=fs_h * 1.64,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=2, y_bounds=y_bounds,
                    )
                    for toks in wrapped_h2:
                        _append_line(toks, for_markup=True)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.50, 1.05)

        # ======================================================================
        # REGIME 3: LINED NOTEBOOK HANDWRITING (Dense realistic student homework + red teacher marks!)
        # ======================================================================
        elif kind == "notebook_handwriting":
            fs_h = float(np.clip(min(safe_w / 22.0, safe_h / 20.0) * rng.uniform(0.82, 1.18), 18.0, 32.0))
            line_step = fs_h * rng.uniform(1.70, 2.15)
            x_nb_left = x_left + 12.0
            x_nb_right = x_right - 4.0

            nb_im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
            dr_nb = ImageDraw.Draw(nb_im)
            rule_col = rng.choice([(176, 200, 226), (172, 210, 194), (190, 198, 212)])
            for ry in np.arange(y_top + fs_h * 0.96, y_bot, line_step):
                dr_nb.line([(int(x_left - 8), int(ry)), (int(x_right + 8), int(ry))], fill=rule_col, width=1)
            if rng.random() < 0.72:
                dr_nb.line([(int(x_nb_left - 10), int(y_top - 10)), (int(x_nb_left - 10), int(y_bot + 10))], fill=(224, 152, 152), width=1)
                dr_nb.line([(int(x_left - 8), int(y_top - 10)), (int(x_right + 8), int(y_top - 10))], fill=(214, 148, 148), width=2)
            canvas = np.asarray(nb_im, dtype=np.float32)

            nb_profile = rng.choice(["hand_cursive", "hand_hurried", "student_fast", "hand_neat_slant", "student_neat", "hand_neat", "hand_neat_slim"])
            hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs_h * rng.uniform(0.052, 0.072), 1.4, 2.8)), is_dark=False, force_pencil_prob=0.20)
            r_nb = rng.random()
            if r_nb < 0.55:
                p_nb1 = sample_real_k12_problem(rng)
                p_nb2 = sample_real_k12_problem(rng)
                p_nb3 = sample_real_k12_problem(rng)
                nb_lines = list(p_nb1["stem"])[:2] + list(p_nb1["hw"])[:2] + list(p_nb2["stem"])[:2] + list(p_nb2["hw"])[:2] + list(p_nb3["stem"])[:2]
            elif r_nb < 0.80:
                nb_lines = list(rng.choice(NOTEBOOK_PARAGRAPHS)) + list(rng.choice(NOTEBOOK_PARAGRAPHS))
            else:
                nb_lines = [sample_random_gb2312_line(rng, 14, 24) for _ in range(rng.randint(7, 10))]

            y_cur = y_top
            for idx_l, nl in enumerate(nb_lines):
                if y_cur + fs_h > y_bot or len(raw_tokens) > 235:
                    break
                # 25% switch to red teacher correction pen on final lines (matching `151958.png`!)
                use_pen = resolve_pen_preset("gel_red", width_override_px=hw_pen.base_width_px) if (idx_l >= 4 and rng.random() < 0.35) else hw_pen
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=nl, modality="handwritten", x_start=x_nb_left + rng.uniform(-4.0, 10.0),
                    y_cur=y_cur, y_max=y_bot - fs_h * 0.8, max_x=x_nb_right, font_size=fs_h, line_step=line_step,
                    printed_font=printed_font, printed_col=printed_col,
                    hw_profile=nb_profile, hw_pen=use_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2, y_bounds=y_bounds,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=4,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.60, 1.12)

        # ======================================================================
        # REGIME 4: ENGLISH & BILINGUAL WORKSHEETS (9,248 real English exams in Times/Arial/Georgia!)
        # ======================================================================
        elif kind == "english_and_bilingual":
            fs_p = float(np.clip(min(safe_w / 32.0, safe_h / 26.0) * rng.uniform(0.88, 1.15), 14.5, 24.0))
            fs_h = fs_p * rng.uniform(1.05, 1.24)
            hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs_h * 0.058, 1.4, 2.6)), is_dark=is_dark)
            y_cur = y_top
            p_step = fs_p * rng.uniform(1.52, 1.82)

            if rng.random() < 0.65:
                sec_hdr = rng.choice(["【综合练习】二、单词拼写", "一、单项选择（每小题2分）", "三、阅读理解与完形填空", "Unit 4 English Practice"])
                t_hdr, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=sec_hdr, modality="printed", x_start=x_left, baseline_y=y_cur + fs_p * 0.9,
                    max_x=x_right, font_size=fs_p + 2, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    y_bounds=y_bounds,
                )
                _append_line(t_hdr, for_markup=True)
                y_cur += p_step * 1.20

            target_fill_y = y_top + safe_h * rng.uniform(0.62, 0.85)
            for q_i in range(6):
                if y_cur > min(y_bot - fs_p * 2.5, target_fill_y) or len(raw_tokens) > 215:
                    break
                e_prob = sample_real_english_problem(rng)
                for s_line in e_prob["stem"][:2]:
                    if y_cur > y_bot - fs_p * 2.0 or len(raw_tokens) > 225:
                        break
                    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in s_line)
                    use_font = printed_font if has_cjk else en_font
                    wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=f"{q_i + 1}. {s_line}" if s_line == e_prob["stem"][0] and not s_line[0].isdigit() else s_line,
                        modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_bot - fs_p * 1.8,
                        max_x=x_right, font_size=fs_p, line_step=p_step,
                        printed_font=use_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=2, y_bounds=y_bounds,
                    )
                    for toks in wrapped:
                        _append_line(toks, for_markup=True)
                if e_prob["hw"] and rng.random() < 0.70 and y_cur < y_bot - fs_h * 1.2:
                    hw_txt = e_prob["hw"][0][:40]
                    wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                        text=hw_txt, modality="handwritten", x_start=x_left + 16.0, y_cur=y_cur + 2.0,
                        y_max=y_bot - fs_h * 1.1, max_x=x_right, font_size=fs_h, line_step=fs_h * 1.62,
                        printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        max_wrap_lines=1, y_bounds=y_bounds,
                    )
                    for toks in wrapped:
                        _append_line(toks, for_markup=True)
                y_cur += fs_p * 0.45

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.45, 0.98)

        # ======================================================================
        # REGIME 5: TEXTBOOK TABLE & FILL-IN-THE-BLANK (matching `87153.png`!)
        # ======================================================================
        elif kind == "textbook_table_blank":
            headers, rows = rng.choice(TEXTBOOK_TABLE_SETS)
            n_rows = len(rows) + 1
            x1_t, x2_t = x_left + 6.0, x_right - 6.0
            y1_t = y_top + rng.uniform(8.0, 28.0)
            row_h = min(118.0, (y_bot - y1_t - 10.0) / n_rows)
            y2_t = y1_t + row_h * n_rows

            tw = x2_t - x1_t
            c1 = x1_t + tw * 0.34
            c2 = x1_t + tw * 0.70
            col_xs = [c1, c2]
            row_ys = [y1_t + row_h * r_i for r_i in range(1, n_rows)]

            hdr_tint = rng.choice([(230, 198, 180), (194, 216, 238), (200, 228, 208)])
            canvas[int(y1_t) : int(y1_t + row_h), int(x1_t) : int(x2_t)] = np.array(hdr_tint, dtype=np.float32)

            grid_col = (92, 96, 106)
            g_tbl, t_cur = build_table_grid(x1_t, y1_t, x2_t, y2_t, col_xs, row_ys, grid_col, t_cur, width_px=1.6)
            tbl_toks = []
            for g in g_tbl:
                _draw_graphic_strokes_aa(canvas, alpha_graphics, g["strokes"], grid_col, False)
                tbl_toks.append(_graphic_token_to_raw(g))
            _append_line(tbl_toks, for_markup=False)

            fs_p = float(np.clip(min(row_h * 0.24, tw * 0.032), 14.5, 24.0))
            fs_h = fs_p * 1.12
            hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs_h * 0.075, 1.5, 2.4)), is_dark=False, force_pencil_prob=0.35)
            cell_bounds = [(x1_t + 8, c1 - 6), (c1 + 8, c2 - 6), (c2 + 8, x2_t - 6)]

            hdr_toks = []
            for col_i, h_txt in enumerate(headers):
                lt, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=h_txt, modality="printed", x_start=cell_bounds[col_i][0] + 6, baseline_y=y1_t + row_h * 0.62,
                    max_x=cell_bounds[col_i][1], font_size=fs_p + 1.5, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    y_bounds=y_bounds,
                )
                hdr_toks.extend(lt)
            _append_line(hdr_toks, for_markup=True)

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
                        y_bounds=y_bounds,
                    )
                    row_toks.extend(lt)
                _append_line(row_toks, for_markup=True)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.50, 1.00)

        # ======================================================================
        # REGIME 6: CLUTTERED SMALL-PRINT MULTI-QUESTION PHOTO (matching `118088`, `136528`, `4803`, `65912`!)
        # ======================================================================
        elif kind == "cluttered_small_multi_q":
            fs_p = float(np.clip(min(safe_w / 32.0, safe_h / 28.0) * rng.uniform(0.92, 1.16), 14.5, 20.5))
            p_step = fs_p * rng.uniform(1.48, 1.76)
            hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs_p * 0.08, 1.3, 2.2)), is_dark=False, force_pencil_prob=0.35)
            y_cur = y_top + safe_h * rng.uniform(0.0, 0.06)

            target_fill_y = y_top + safe_h * rng.uniform(0.65, 0.86)
            for _q_idx in range(6):
                if y_cur > min(y_bot - fs_p * 3.0, target_fill_y) or len(raw_tokens) > 215:
                    break
                if rng.random() < 0.30:
                    pre, ans, suf = rng.choice(FILL_IN_BLANK_ITEMS)
                    btoks, t_cur = _draw_fill_in_blank_line(
                        prefix=pre, answer=ans, suffix=suf, x_start=x_left, baseline_y=y_cur + fs_p * 0.92,
                        max_x=x_right, font_size=fs_p, printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        alpha_graphics=alpha_graphics, hw_batches=hw_batches, printed_compiler=self.printed_compiler,
                        is_dark=False, rng=rng, t_cur=t_cur, y_bounds=y_bounds,
                    )
                    _append_line(btoks, for_markup=True)
                    y_cur += p_step * 1.35
                else:
                    prob = sample_real_k12_problem(rng)
                    for s_line in prob["stem"][:2]:
                        if y_cur > y_bot - fs_p * 2.0 or len(raw_tokens) > 215:
                            break
                        wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                            text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_bot - fs_p * 1.8,
                            max_x=x_right, font_size=fs_p, line_step=p_step,
                            printed_font=printed_font, printed_col=printed_col,
                            hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                            hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                            max_wrap_lines=2, y_bounds=y_bounds,
                        )
                        for toks in wrapped:
                            _append_line(toks, for_markup=True)
                    # Crowded short student scratch-work right beneath the printed question!
                    if prob["hw"] and rng.random() < 0.65 and y_cur < y_bot - fs_p * 1.8 and len(raw_tokens) < 225:
                        wrapped_h, y_cur, t_cur = _draw_wrapped_text_paragraph(
                            text=prob["hw"][0][:28], modality="handwritten", x_start=x_left + 14.0,
                            y_cur=y_cur, y_max=y_bot - fs_p * 1.4, max_x=x_right, font_size=fs_p * 1.15, line_step=p_step * 1.1,
                            printed_font=printed_font, printed_col=printed_col,
                            hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                            hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                            max_wrap_lines=1, y_bounds=y_bounds,
                        )
                        for toks in wrapped_h:
                            _append_line(toks, for_markup=True)
                y_cur += fs_p * rng.uniform(0.7, 1.3)

            if (y_bot - y_cur) > 155 and rng.random() < 0.65:
                diag_w = min(safe_w - 30.0, rng.uniform(175.0, 260.0))
                diag_h = min(y_bot - y_cur - 12.0, rng.uniform(135.0, 195.0))
                dx0 = rng.uniform(x_left + 12.0, max(x_left + 14.0, x_right - diag_w - 12.0))
                dtoks, t_cur = self._draw_diagram_in_box(
                    diag_box=(dx0, y_cur + 6.0, dx0 + diag_w, y_cur + 6.0 + diag_h),
                    is_hw_diag=False, diag_col=printed_col, curve_col=printed_col, prefer_geometry=0.65,
                    printed_font=printed_font, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, is_dark=False, rng=rng, t_cur=t_cur, safe_box=safe_box,
                )
                _append_line(dtoks, for_markup=False)

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.65, 1.15)

        # ======================================================================
        # REGIME 7: PHONE PHOTOGRAPHING A LAPTOP / TABLET SCREEN (`1332.jpeg`, `41491.png`, `61197.jpeg`!)
        # ======================================================================
        elif kind == "screen_photo":
            fs_p = float(np.clip(min(safe_w / 30.0, safe_h / 24.0) * rng.uniform(0.85, 1.12), 15.0, 24.0))
            accent_col = rng.choice(HEADER_ACCENT_COLORS)
            hw_pen = _sample_hw_pen(rng, width_px=2.0, is_dark=False)
            y_cur = y_top

            hdr = rng.choice(["高途智学 · 【综合练习】", "变式训练：函数与几何综合", "每日一题 · 在线作业", "Unit 5 Grammar Practice"])
            th, _, t_cur, _ = _draw_text_span_onto_canvas(
                text=hdr, modality="printed", x_start=x_left, baseline_y=y_cur + fs_p * 0.9,
                max_x=x_right, font_size=fs_p + 2.0, printed_font=printed_font, printed_col=accent_col,
                hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                y_bounds=y_bounds,
            )
            _append_line(th, for_markup=True)
            y_cur += fs_p * 1.95

            if rng.random() < 0.45:
                prob = sample_real_english_problem(rng)
                use_en = True
            else:
                prob = sample_real_k12_problem(rng)
                use_en = False

            for s_line in prob["stem"][:4]:
                if y_cur > y_bot - 190 or len(raw_tokens) > 205:
                    break
                has_cjk = any("\u4e00" <= c <= "\u9fff" for c in s_line)
                uf = printed_font if (has_cjk or not use_en) else en_font
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_bot - 180,
                    max_x=x_right, font_size=fs_p, line_step=fs_p * 1.62,
                    printed_font=uf, printed_col=(28, 32, 40),
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2, y_bounds=y_bounds,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            if (y_bot - y_cur) > 165 and rng.random() < 0.65:
                diag_h = min(230.0, y_bot - y_cur - 16.0)
                diag_w = min(safe_w - 30.0, rng.uniform(220.0, 380.0))
                dtoks, t_cur = self._draw_diagram_in_box(
                    diag_box=(x_left + 16.0, y_cur + 8.0, x_left + 16.0 + diag_w, y_cur + 8.0 + diag_h),
                    is_hw_diag=False, diag_col=(28, 32, 40), curve_col=accent_col, prefer_geometry=0.52,
                    printed_font=printed_font, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, is_dark=False, rng=rng, t_cur=t_cur, safe_box=safe_box,
                )
                _append_line(dtoks, for_markup=False)
            warp_strength = rng.uniform(0.35, 0.80)

        # ======================================================================
        # REGIME 8: DIGITAL APP / TABLET / MOBILE-PDF SCREENSHOT (4% retention for `10512.jpeg`, `155162.png`)
        # ======================================================================
        elif kind == "digital_screenshot":
            prob = sample_real_k12_problem(rng)
            accent_col = rng.choice(HEADER_ACCENT_COLORS)
            fs_p = rng.uniform(15.0, 24.0) if border_mode == "mobile_pdf" else rng.uniform(18.0, 25.0)
            hw_pen = resolve_pen_preset(rng.choice(["gel_red", "gel_blue"]), width_override_px=2.2)
            y_cur = y_top

            hdr = rng.choice(["变式四：平面向量共线定理的推论", "母题类型一：函数的认识", "典例精讲：二次函数与几何综合", "高频易错题专项训练"])
            toks_h, _, t_cur, _ = _draw_text_span_onto_canvas(
                text=hdr, modality="printed", x_start=x_left, baseline_y=y_cur + fs_p * 0.9,
                max_x=x_right, font_size=fs_p + 2, printed_font=printed_font, printed_col=accent_col,
                hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                y_bounds=y_bounds,
            )
            _append_line(toks_h, for_markup=True)
            y_cur += fs_p * 1.90

            if rng.random() < 0.40 and y_cur < y_bot - 170:
                pre, num, den, suf = rng.choice(MATH_2D_FRACTIONS)
                ftoks, t_cur = _draw_2d_fraction_line(
                    prefix=pre, num=num, den=den, suffix=suf, modality="printed",
                    x_start=x_left, baseline_y=y_cur + fs_p * 1.15, max_x=x_right, font_size=fs_p,
                    printed_font=printed_font, printed_col=(28, 30, 36), hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    y_bounds=y_bounds,
                )
                _append_line(ftoks, for_markup=False)
                y_cur += fs_p * 2.45

            for s_line in prob["stem"][:3]:
                if y_cur > y_bot - 190:
                    break
                wrapped, y_cur, t_cur = _draw_wrapped_text_paragraph(
                    text=s_line, modality="printed", x_start=x_left, y_cur=y_cur, y_max=y_bot - 180,
                    max_x=x_right, font_size=fs_p, line_step=fs_p * 1.60,
                    printed_font=printed_font, printed_col=(28, 30, 36),
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=False, rng=rng, t_cur=t_cur,
                    max_wrap_lines=2, y_bounds=y_bounds,
                )
                for toks in wrapped:
                    _append_line(toks, for_markup=True)

            if (y_bot - y_cur) > 165:
                diag_h = min(245.0, y_bot - y_cur - 16.0)
                diag_w = min(safe_w - 30.0, rng.uniform(230.0, 390.0))
                dtoks, t_cur = self._draw_diagram_in_box(
                    diag_box=(x_left + 18.0, y_cur + 8.0, x_left + 18.0 + diag_w, y_cur + 8.0 + diag_h),
                    is_hw_diag=False, diag_col=(28, 30, 36), curve_col=accent_col, prefer_geometry=0.52,
                    printed_font=printed_font, hw_profile=hw_profile, hw_pen=hw_pen,
                    canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
                    hw_batches=hw_batches, is_dark=False, rng=rng, t_cur=t_cur, safe_box=safe_box,
                )
                _append_line(dtoks, for_markup=False)

            if rng.random() < 0.45:
                m_toks, t_cur = self._add_markup_annotations(
                    line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                    alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=False,
                    rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=3,
                )
                _append_line(m_toks, for_markup=False)
            warp_strength = 0.0

        # ======================================================================
        # REGIME 9: LARGE/WIDE-SPAN + REPEATED-CHAR STRESS + FULL 3,755 GB2312 VOCAB BOOSTER (3%)
        # ======================================================================
        else:
            sub = rng.random()
            if sub < 0.55:
                fs = rng.uniform(24.0, 36.0)
                hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs * 0.06, 1.6, 3.0)), is_dark=is_dark)
                y_cur = y_top
                for _ in range(rng.randint(5, 7)):
                    if y_cur + fs > y_bot:
                        break
                    txt = sample_random_gb2312_line(rng, 12, 22)
                    mod = rng.choice(["printed", "handwritten"])
                    toks, _, t_cur, _ = _draw_text_span_onto_canvas(
                        text=txt, modality=mod, x_start=x_left, baseline_y=y_cur + fs * 0.9,
                        max_x=x_right, font_size=fs, printed_font=printed_font, printed_col=printed_col,
                        hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                        hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                        y_bounds=y_bounds,
                    )
                    _append_line(toks, for_markup=True)
                    y_cur += fs * rng.uniform(1.75, 2.15)
            elif sub < 0.80:
                fs = rng.uniform(76.0, 165.0)
                hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(fs * 0.048, 3.0, 7.5)), is_dark=is_dark)
                txt = "".join(rng.choice(GB2312_L1_POOL + "0123456789x=+") for _ in range(rng.randint(2, 4)))
                mod = rng.choice(["printed", "handwritten"])
                y_cur = y_top + safe_h * rng.uniform(0.18, 0.42)
                toks, _, t_cur, _ = _draw_text_span_onto_canvas(
                    text=txt, modality=mod, x_start=x_left + 12.0, baseline_y=y_cur + fs * 0.85,
                    max_x=x_right - 12.0, font_size=fs, printed_font=printed_font, printed_col=printed_col,
                    hw_profile=hw_profile, hw_pen=hw_pen, canvas=canvas, alpha_printed=alpha_printed,
                    hw_batches=hw_batches, printed_compiler=self.printed_compiler, is_dark=is_dark, rng=rng, t_cur=t_cur,
                    aspect_override=rng.uniform(1.05, 1.50) if mod == "handwritten" else None,
                    y_bounds=y_bounds,
                )
                _append_line(toks, for_markup=True)
            else:
                p_lines = sample_full_page_spec(rng) if (H >= 640 and rng.random() < 0.6) else [[(rng.choice(REPEATED_STRESS_LINES), rng.choice(["printed", "handwritten"]))]]
                return self._generate_custom_lines_page(seed, p_lines, W, H, rng, add_markups=True, warp_strength=rng.uniform(0.30, 0.85))

            m_toks, t_cur = self._add_markup_annotations(
                line_token_groups=line_groups, canvas=canvas, alpha_printed=alpha_printed,
                alpha_graphics=alpha_graphics, hw_batches=hw_batches, is_dark=is_dark,
                rng=rng, t_cur=t_cur, safe_box=safe_box, max_markups=3,
            )
            _append_line(m_toks, for_markup=False)
            warp_strength = rng.uniform(0.35, 0.90)

        return self._finalize_and_warp(
            canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
            hw_batches=hw_batches, raw_tokens=raw_tokens, highlighter_spans=highlighter_spans,
            theme=theme, kind=kind, is_screenshot=is_screenshot, is_screen_photo=is_screen_photo,
            warp_strength=warp_strength, rng=rng, seed=seed, border_mode=border_mode,
            blender_scene=blender_scene, add_watermark=add_watermark,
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
        base_fs = float(np.clip(min((W - 90.0) / max(1.0, max_ch * 0.96), (H - 110.0) / max(1.0, n_lines * 2.0)), 22.0, 52.0))
        hw_pen = _sample_hw_pen(rng, width_px=float(np.clip(base_fs * 0.06, 1.6, 3.0)), is_dark=False)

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
                rng=rng, t_cur=t_cur, safe_box=(44.0, 44.0, W - 44.0, H - 44.0), max_markups=3,
            )
            if m_toks:
                raw_tokens.append(nl_tok)
                raw_tokens.extend(m_toks)

        return self._finalize_and_warp(
            canvas=canvas, alpha_printed=alpha_printed, alpha_graphics=alpha_graphics,
            hw_batches=hw_batches, raw_tokens=raw_tokens, highlighter_spans=[],
            theme=theme, kind="custom", is_screenshot=(warp_strength == 0.0), is_screen_photo=False,
            warp_strength=warp_strength, rng=rng, seed=seed,
        )

    def generate_line_sample(self, seed: int, segments: list[tuple[str, str]] | None = None) -> dict[str, Any]:
        rng = random.Random(seed)
        segs = segments if segments is not None else sample_line_spec(rng)
        return self.generate_full_image_sample(seed=seed, page_lines=[segs], canvas_width=self.roi_width, canvas_height=self.roi_height)

    def generate_full_page_sample(
        self,
        seed: int,
        page_lines: list[list[tuple[str, str]]] | None = None,
        page_width: int = 1024,
        page_height: int = 1024,
        split: str = "val",
    ) -> dict[str, Any]:
        if page_lines is None:
            res = self.generate_full_image_sample(seed=seed, canvas_width=page_width, canvas_height=page_height, split=split)
        else:
            res = self.generate_full_image_sample(seed=seed, page_lines=page_lines, canvas_width=page_width, canvas_height=page_height, split=split)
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
        num_train: int = 45000,
        num_val: int = 300,
        num_pages: int = 16,
        base_seed: int = 7026,
        num_workers: int = 48,
    ) -> dict[str, Any]:
        t0 = time.time()
        out_path = Path(out_dir)
        for sub in ("train/images", "train/targets", "val/images", "val/targets", "full_pages"):
            (out_path / sub).mkdir(parents=True, exist_ok=True)

        workers = max(1, min(int(num_workers), mp.cpu_count()))
        canvas_size = self.roi_width
        # Pre-warm compact Blender scene index caches once in parent so spawned workers load in <0.1s!
        if self.blender_photo_ratio > 0.0:
            self._get_blender_pool("train")
            self._get_blender_pool("val")

        def _write_split(split: str, count: int, seed_offset: int) -> list[dict[str, Any]]:
            tasks = [(split, i, base_seed + seed_offset + i) for i in range(count)]
            records: list[dict[str, Any]] = []
            manifest_path = out_path / f"{split}_manifest.jsonl"
            t_sp = time.time()

            init_args = (
                str(out_path),
                canvas_size,
                self.pen3d_cfg.num_points,
                self.pen3d_cfg.arcsinh_tau,
                self.blender_photo_ratio,
                str(self.dewarp_root),
            )
            if workers <= 1:
                _init_worker(*init_args)
                with manifest_path.open("w", encoding="utf-8") as mf:
                    for idx, task in enumerate(tasks):
                        rec = _worker_generate_one(task)
                        if rec is not None:
                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            records.append(rec)
                        if (idx + 1) % 500 == 0 or idx + 1 == count:
                            print(f"[DataGen V7] {split}: {idx + 1}/{count} ({time.time() - t_sp:.1f}s)", flush=True)
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=workers, initializer=_init_worker, initargs=init_args) as pool:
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
                                    f"[DataGen V7] {split}: {done}/{count} ({rate:.1f} imgs/s, {time.time() - t_sp:.1f}s)",
                                    flush=True,
                                )
            return records

        train_recs = _write_split("train", num_train, 0)
        val_recs = _write_split("val", num_val, 400_000)

        page_recs: list[dict[str, Any]] = []
        page_kinds = [
            "real_exam_question", "diagram_math_problem", "notebook_handwriting",
            "english_and_bilingual", "textbook_table_blank", "cluttered_small_multi_q",
            "screen_photo", "digital_screenshot",
        ]
        for p_idx in range(num_pages):
            if p_idx < 2:
                pg = self.generate_full_page_sample(
                    seed=base_seed + 800_000 + p_idx,
                    page_lines=sample_full_page_spec(random.Random(base_seed + 800_000 + p_idx)),
                    page_width=canvas_size,
                    page_height=canvas_size,
                    split="val",
                )
            else:
                pg = self.generate_full_image_sample(
                    seed=base_seed + 800_000 + p_idx,
                    canvas_width=canvas_size,
                    canvas_height=canvas_size,
                    forced_kind=page_kinds[p_idx % len(page_kinds)],
                    split="val",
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
                "render_backend": pg.get("render_backend"),
                "blender_mode": pg.get("blender_mode"),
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
        backend_counts: dict[str, int] = {}
        for r in train_recs:
            b = str(r.get("render_backend", "unknown"))
            backend_counts[b] = backend_counts.get(b, 0) + 1
        summary = {
            "version": "V7-RealPhoto-Blender3D-MultiRes",
            "num_train": len(train_recs),
            "total_train_ink_tokens": total_train_tokens,
            "total_train_symbol_tokens": total_symbols,
            "train_render_backends": backend_counts,
            "blender_photo_ratio": self.blender_photo_ratio,
            "num_val": len(val_recs),
            "num_pages": len(page_recs),
            "canvas_width": canvas_size,
            "canvas_height": canvas_size,
            "pen3d_points": self.pen3d_cfg.num_points,
            "pen3d_dim": 4,
            "arcsinh_tau": self.pen3d_cfg.arcsinh_tau,
            "elapsed_sec": round(time.time() - t0, 1),
            "fonts": list(self.cjk_fonts) + list(self.en_fonts),
            "pages": page_recs,
        }
        (out_path / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build Img2Draw V7 Real-Photo-First + Blender 3D dataset.")
    parser.add_argument("--out-dir", type=str, default="img2draw/data_v7_realphoto")
    parser.add_argument("--num-train", type=int, default=45000)
    parser.add_argument("--num-val", type=int, default=300)
    parser.add_argument("--num-pages", type=int, default=16)
    parser.add_argument("--canvas-size", type=int, default=1024)
    parser.add_argument("--pen3d-points", type=int, default=128)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--seed", type=int, default=7026)
    parser.add_argument("--blender-ratio", type=float, default=0.78)
    parser.add_argument("--dewarp-root", type=str, default=str(DEFAULT_DEWARP_ROOT))
    args = parser.parse_args()

    gen = SyntheticDatasetGenerator(
        roi_width=args.canvas_size,
        roi_height=args.canvas_size,
        pen3d_cfg=Pen3DConfig(num_points=args.pen3d_points),
        blender_photo_ratio=args.blender_ratio,
        dewarp_root=args.dewarp_root,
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
