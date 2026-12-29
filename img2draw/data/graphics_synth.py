"""Rich Geometry Diagrams, Function/Coordinate Plots, Tables, and Markup Symbol Synthesizers
with exact canonical stroke-order trajectories for Img2Draw V5!

Every primitive or markup symbol produces atomic tokens matching `EXTRA_SPECIAL_TOKENS`:
- Geometry & Plots: `<prim:poly>`, `<prim:line>`, `<prim:circle_arc>`, `<prim:curve>`,
  `<prim:dashed>`, `<prim:arrow>`, `<sym:right_angle>` (+ normal vertex/axis text labels!)
- Teacher/Student Markups: `<sym:circle>`, `<sym:underline>`, `<sym:wavy>`, `<prim:arrow>`,
  `<sym:check>`, `<sym:cross>`, `<sym:brace>`, `<sym:scribble>`
"""
from __future__ import annotations

import math
import random
from typing import Any
import numpy as np


def _interp_segment(
    p0: tuple[float, float],
    p1: tuple[float, float],
    step_px: float = 5.0,
    wobble: float = 0.0,
    rng: random.Random | None = None,
) -> list[tuple[float, float]]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    n = max(3, int(round(dist / max(2.0, step_px))) + 1)
    pts: list[tuple[float, float]] = []
    # Smooth low-frequency organic hand bend perpendicular to segment
    nx = -dy / max(1e-4, dist)
    ny = dx / max(1e-4, dist)
    bow = (rng.uniform(-wobble, wobble) * min(1.0, dist / 60.0)) if (wobble > 0 and rng) else 0.0
    freq = rng.uniform(1.0, 2.2) if (wobble > 0 and rng) else 1.0
    phase = rng.uniform(0.0, math.pi) if (wobble > 0 and rng) else 0.0
    for i in range(n):
        u = i / float(n - 1)
        x = p0[0] + dx * u
        y = p0[1] + dy * u
        if wobble > 0 and 0 < i < n - 1:
            amp = math.sin(math.pi * u) * bow + 0.35 * bow * math.sin(math.pi * freq * u + phase)
            x += nx * amp
            y += ny * amp
        pts.append((x, y))
    return pts


def _pts_to_stroke_dict(
    pts_2d: list[tuple[float, float]],
    width_px: float,
    start_time_ms: float,
    speed_px_s: float = 360.0,
) -> tuple[dict[str, Any], float]:
    pts_xyt: list[list[float]] = []
    t = float(start_time_ms)
    n = len(pts_2d)
    for i, (px, py) in enumerate(pts_2d):
        if i > 0:
            ds = math.hypot(px - pts_2d[i - 1][0], py - pts_2d[i - 1][1])
            t += max(1.5, (ds / max(80.0, speed_px_s)) * 1000.0)
        u = i / max(1, n - 1)
        p_val = 0.88 * (0.78 + 0.22 * math.sin(math.pi * u))
        pts_xyt.append([round(px, 2), round(py, 2), round(p_val, 3), round(t, 1)])
    return {
        "pen_state": "down",
        "base_width_px": round(max(1.1, width_px), 2),
        "start_time_ms": pts_xyt[0][3],
        "end_time_ms": pts_xyt[-1][3],
        "points": pts_xyt,
    }, t


def _make_graphic_token(
    token: str,
    polylines: list[list[tuple[float, float]]],
    width_px: float,
    color_rgb: tuple[int, int, int],
    start_time_ms: float,
    *,
    is_handwritten: bool = True,
) -> tuple[dict[str, Any], float]:
    strokes: list[dict[str, Any]] = []
    t = float(start_time_ms)
    for poly in polylines:
        if len(poly) < 2:
            continue
        st, t = _pts_to_stroke_dict(poly, width_px, t)
        strokes.append(st)
        t += 40.0
    return {
        "kind": "graphic",
        "token": token,
        "modality": "symbol",
        "strokes": strokes,
        "width_px": width_px,
        "color_rgb": color_rgb,
        "is_handwritten": is_handwritten,
    }, t


def _make_arrowhead_strokes(
    tip: tuple[float, float],
    dir_x: float,
    dir_y: float,
    head_len: float = 11.0,
    spread_rad: float = 0.46,
) -> list[list[tuple[float, float]]]:
    ang = math.atan2(dir_y, dir_x)
    left = (tip[0] - head_len * math.cos(ang - spread_rad), tip[1] - head_len * math.sin(ang - spread_rad))
    right = (tip[0] - head_len * math.cos(ang + spread_rad), tip[1] - head_len * math.sin(ang + spread_rad))
    # Continuous V-head drawn in 1 crisp stroke (left -> tip -> right)
    return [_interp_segment(left, tip, 4.0) + _interp_segment(tip, right, 4.0)[1:]]


def _dashed_polylines(
    p0: tuple[float, float],
    p1: tuple[float, float],
    dash_px: float = 9.0,
    gap_px: float = 6.0,
) -> list[list[tuple[float, float]]]:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        return []
    ux, uy = dx / dist, dy / dist
    polylines: list[list[tuple[float, float]]] = []
    pos = 0.0
    # Cap at 14 dashes so pen3d M=128 has crisp >=5 pts per dash
    step = max(dash_px + gap_px, dist / 14.0)
    d_len = min(dash_px, step * 0.58)
    while pos < dist - 2.0 and len(polylines) < 14:
        e = min(dist, pos + d_len)
        a = (p0[0] + ux * pos, p0[1] + uy * pos)
        b = (p0[0] + ux * e, p0[1] + uy * e)
        polylines.append(_interp_segment(a, b, 4.0))
        pos += step
    return polylines


# ==============================================================================
# 1. MARKUP & ANNOTATION SYMBOLS (圈 / 划线 / 波浪线 / 指向箭头 / 对勾 / 错叉 / 大括号 / 涂改)
# ==============================================================================

def build_circle_markup(
    bbox: tuple[float, float, float, float],
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.4,
) -> tuple[dict[str, Any], float]:
    """Hand-drawn oval/circle (`<sym:circle>`) encircling a word, option, or answer."""
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx = max(12.0, 0.5 * (x2 - x1) + rng.uniform(5.0, 11.0))
    ry = max(11.0, 0.5 * (y2 - y1) + rng.uniform(4.0, 9.0))
    theta0 = rng.uniform(-0.8, 0.8) - math.pi * 0.5
    sweep = math.pi * 2.0 * rng.uniform(1.02, 1.12)  # natural slight hand closure overlap
    n = 40
    pts: list[tuple[float, float]] = []
    wob1, wob2 = rng.uniform(0.02, 0.07), rng.uniform(0.02, 0.06)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    for i in range(n):
        u = i / float(n - 1)
        th = theta0 + sweep * u
        r_mod = 1.0 + wob1 * math.sin(2.0 * th + ph1) + wob2 * math.cos(3.0 * th + ph2)
        px = cx + rx * r_mod * math.cos(th)
        py = cy + ry * r_mod * math.sin(th)
        pts.append((px, py))
    return _make_graphic_token("<sym:circle>", [pts], width_px, color_rgb, start_time_ms, is_handwritten=True)


def build_underline_markup(
    x1: float,
    x2: float,
    y_base: float,
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.2,
    double: bool = False,
) -> tuple[dict[str, Any], float]:
    """Single or double underline (`<sym:underline>`) beneath a phrase/sentence/blank."""
    wob = rng.uniform(0.8, 2.8)
    dy = rng.uniform(-2.0, 2.0)
    polys = [_interp_segment((x1, y_base), (x2, y_base + dy), step_px=6.0, wobble=wob, rng=rng)]
    if double:
        gap = rng.uniform(3.5, 5.5)
        polys.append(_interp_segment((x1 + 2.0, y_base + gap), (x2 - 2.0, y_base + dy + gap), step_px=6.0, wobble=wob, rng=rng))
    return _make_graphic_token("<sym:underline>", polys, width_px, color_rgb, start_time_ms, is_handwritten=True)


def build_wavy_markup(
    x1: float,
    x2: float,
    y_base: float,
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.2,
) -> tuple[dict[str, Any], float]:
    """Smooth sinusoidal wavy underline (`<sym:wavy>`) beneath key sentences/phrases."""
    span = max(24.0, x2 - x1)
    wavelength = rng.uniform(14.0, 22.0)
    amp = rng.uniform(2.8, 4.8)
    n = max(24, min(96, int(round(span / 3.0))))
    phase = rng.uniform(0.0, math.pi)
    slope = rng.uniform(-0.015, 0.015)
    pts: list[tuple[float, float]] = []
    for i in range(n):
        u = i / float(n - 1)
        px = x1 + span * u
        py = y_base + slope * (px - x1) + amp * math.sin(2.0 * math.pi * (span * u) / wavelength + phase)
        pts.append((px, py))
    return _make_graphic_token("<sym:wavy>", [pts], width_px, color_rgb, start_time_ms, is_handwritten=True)


def build_pointer_arrow(
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.2,
    curved: bool = True,
    is_handwritten: bool = True,
) -> tuple[dict[str, Any], float]:
    """Straight OR smooth curved pointer arrow (`<prim:arrow>`) connecting a keyword/step to an annotation."""
    dx, dy = p_end[0] - p_start[0], p_end[1] - p_start[1]
    dist = max(12.0, math.hypot(dx, dy))
    if curved and dist > 35.0:
        nx, ny = -dy / dist, dx / dist
        bend = rng.choice([-1.0, 1.0]) * dist * rng.uniform(0.14, 0.30)
        ctrl = (0.5 * (p_start[0] + p_end[0]) + nx * bend, 0.5 * (p_start[1] + p_end[1]) + ny * bend)
        n = max(16, int(round(dist / 6.0)))
        shaft = []
        for i in range(n):
            u = i / float(n - 1)
            om = 1.0 - u
            px = om * om * p_start[0] + 2.0 * om * u * ctrl[0] + u * u * p_end[0]
            py = om * om * p_start[1] + 2.0 * om * u * ctrl[1] + u * u * p_end[1]
            shaft.append((px, py))
        tx = p_end[0] - ctrl[0]
        ty = p_end[1] - ctrl[1]
    else:
        wob = rng.uniform(0.6, 1.8) if is_handwritten else 0.0
        shaft = _interp_segment(p_start, p_end, step_px=6.0, wobble=wob, rng=rng)
        tx, ty = dx, dy

    head_len = float(np.clip(dist * 0.16, 8.0, 16.0))
    head = _make_arrowhead_strokes(p_end, tx, ty, head_len=head_len)
    return _make_graphic_token("<prim:arrow>", [shaft] + head, width_px, color_rgb, start_time_ms, is_handwritten=is_handwritten)


def build_check_markup(
    cx: float,
    cy: float,
    size_px: float,
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.8,
) -> tuple[dict[str, Any], float]:
    """Teacher checkmark (`<sym:check>`)."""
    s = size_px
    p0 = (cx - s * 0.45, cy + s * 0.02 + rng.uniform(-2, 2))
    p1 = (cx - s * 0.10, cy + s * 0.38 + rng.uniform(-2, 2))
    p2 = (cx + s * 0.58, cy - s * 0.44 + rng.uniform(-3, 3))
    poly = _interp_segment(p0, p1, 4.0, wobble=0.8, rng=rng) + _interp_segment(p1, p2, 4.0, wobble=1.5, rng=rng)[1:]
    return _make_graphic_token("<sym:check>", [poly], width_px, color_rgb, start_time_ms, is_handwritten=True)


def build_cross_markup(
    cx: float,
    cy: float,
    size_px: float,
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.6,
) -> tuple[dict[str, Any], float]:
    """Teacher cross mark (`<sym:cross>`)."""
    h = size_px * 0.42
    s1 = _interp_segment((cx - h, cy - h), (cx + h, cy + h), 4.0, wobble=1.2, rng=rng)
    s2 = _interp_segment((cx + h, cy - h), (cx - h, cy + h), 4.0, wobble=1.2, rng=rng)
    return _make_graphic_token("<sym:cross>", [s1, s2], width_px, color_rgb, start_time_ms, is_handwritten=True)


def build_brace_markup(
    x: float,
    y1: float,
    y2: float,
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    facing: str = "left",
    width_px: float = 2.2,
) -> tuple[dict[str, Any], float]:
    """Vertical curly brace (`<sym:brace>`) grouping multiple equations or lines."""
    h = max(30.0, y2 - y1)
    ym = 0.5 * (y1 + y2)
    w = float(np.clip(h * 0.14, 7.0, 14.0))
    sgn = 1.0 if facing == "left" else -1.0  # left brace `{` points tip left (-x)
    # Piecewise smooth curve from top tip -> middle cusp -> bottom tip
    ctrl_pts = [
        (x + sgn * w, y1),
        (x + sgn * 0.15 * w, y1 + h * 0.08),
        (x + sgn * 0.25 * w, ym - h * 0.08),
        (x - sgn * 0.55 * w, ym),
        (x + sgn * 0.25 * w, ym + h * 0.08),
        (x + sgn * 0.15 * w, y2 - h * 0.08),
        (x + sgn * w, y2),
    ]
    pts: list[tuple[float, float]] = []
    for i in range(len(ctrl_pts) - 1):
        seg = _interp_segment(ctrl_pts[i], ctrl_pts[i + 1], 4.0)
        pts.extend(seg if i == 0 else seg[1:])
    return _make_graphic_token("<sym:brace>", [pts], width_px, color_rgb, start_time_ms, is_handwritten=True)


def build_scribble_markup(
    bbox: tuple[float, float, float, float],
    color_rgb: tuple[int, int, int],
    rng: random.Random,
    start_time_ms: float,
    width_px: float = 2.3,
) -> tuple[dict[str, Any], float]:
    """Realistic student zig-zag cross-out scribble (`<sym:scribble>`) over a mistake."""
    x1, y1, x2, y2 = bbox
    w = max(18.0, x2 - x1)
    h = max(14.0, y2 - y1)
    cy = 0.5 * (y1 + y2)
    n_zags = rng.randint(4, 7)
    pts: list[tuple[float, float]] = []
    for k in range(n_zags + 1):
        u = k / float(n_zags)
        px = x1 + w * u + rng.uniform(-2.0, 2.0)
        py = cy + (0.45 * h if k % 2 == 0 else -0.45 * h) * rng.uniform(0.75, 1.15)
        if pts:
            pts.extend(_interp_segment(pts[-1], (px, py), 4.0)[1:])
        else:
            pts.append((px, py))
    return _make_graphic_token("<sym:scribble>", [pts], width_px, color_rgb, start_time_ms, is_handwritten=True)


# ==============================================================================
# 2. GEOMETRY DIAGRAMS (三角形/高线/垂足/梯形/平行四边形/圆与弦切线/平行线与角)
# ==============================================================================

def _right_angle_marker(
    foot: tuple[float, float],
    u1: tuple[float, float],
    u2: tuple[float, float],
    sz: float = 10.0,
) -> list[list[tuple[float, float]]]:
    p1 = (foot[0] + u1[0] * sz, foot[1] + u1[1] * sz)
    pc = (foot[0] + (u1[0] + u2[0]) * sz, foot[1] + (u1[1] + u2[1]) * sz)
    p2 = (foot[0] + u2[0] * sz, foot[1] + u2[1] * sz)
    return [_interp_segment(p1, pc, 3.0) + _interp_segment(pc, p2, 3.0)[1:]]


def build_geometry_diagram(
    box: tuple[float, float, float, float],
    rng: random.Random,
    start_time_ms: float,
    *,
    is_handwritten: bool = False,
    color_rgb: tuple[int, int, int] = (28, 32, 40),
    annot_color_rgb: tuple[int, int, int] = (32, 74, 168),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Generate a complete K-12 geometry diagram inside `box = (x1, y1, x2, y2)`.

    Returns `(graphic_tokens, label_specs, end_time_ms)` where `label_specs` are vertex/angle
    text labels `{text, xy, font_size, modality, color_rgb}` to be rendered cleanly as text tokens!
    """
    x1, y1, x2, y2 = box
    W = max(80.0, x2 - x1)
    H = max(80.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    wob = rng.uniform(1.0, 2.2) if is_handwritten else 0.0
    lw = rng.uniform(1.8, 2.5)
    t = float(start_time_ms)
    graphics: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    lbl_fs = float(np.clip(min(W, H) * 0.11, 14.0, 22.0))
    lbl_mod = "handwritten" if is_handwritten else "printed"

    kind = rng.choice(["triangle_alt", "trapezoid", "circle_chord", "parallelogram", "parallel_transversal"])

    if kind == "triangle_alt":
        # Triangle ABC with altitude/interior segment AD + right angle mark + optional angle arc
        A = (x1 + W * rng.uniform(0.32, 0.65), y1 + H * 0.14)
        B = (x1 + W * 0.14, y1 + H * 0.84)
        C = (x1 + W * 0.86, y1 + H * 0.84)
        D = (A[0], B[1])
        tri_polys = [
            _interp_segment(A, B, 6.0, wob, rng),
            _interp_segment(B, C, 6.0, wob, rng),
            _interp_segment(C, A, 6.0, wob, rng),
        ]
        g, t = _make_graphic_token("<prim:poly>", tri_polys, lw, color_rgb, t, is_handwritten=is_handwritten)
        graphics.append(g)

        # Altitude AD (solid or dashed)
        if rng.random() < 0.5:
            alt_polys = _dashed_polylines(A, D)
            g_alt, t = _make_graphic_token("<prim:dashed>", alt_polys, lw * 0.85, color_rgb, t, is_handwritten=is_handwritten)
        else:
            g_alt, t = _make_graphic_token("<prim:line>", [_interp_segment(A, D, 6.0, wob, rng)], lw * 0.9, color_rgb, t, is_handwritten=is_handwritten)
        graphics.append(g_alt)

        # Right angle square at D
        ra_sz = float(np.clip(min(W, H) * 0.075, 7.0, 13.0))
        g_ra, t = _make_graphic_token("<sym:right_angle>", _right_angle_marker(D, (1.0, 0.0), (0.0, -1.0), ra_sz), lw * 0.85, color_rgb, t, is_handwritten=is_handwritten)
        graphics.append(g_ra)

        # Optional student-annotated angle arc at B
        if rng.random() < 0.55:
            r_arc = float(np.clip(min(W, H) * 0.15, 14.0, 26.0))
            ang_ab = math.atan2(A[1] - B[1], A[0] - B[0])
            arc_pts = [
                (B[0] + r_arc * math.cos(ang_ab * u), B[1] + r_arc * math.sin(ang_ab * u))
                for u in np.linspace(0.0, 1.0, 16)
            ]
            g_arc, t = _make_graphic_token("<prim:circle_arc>", [arc_pts], lw * 0.9, annot_color_rgb, t, is_handwritten=True)
            graphics.append(g_arc)

        labels.extend([
            {"text": "A", "xy": (A[0] - 6, A[1] - lbl_fs - 2), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "B", "xy": (B[0] - lbl_fs * 0.9, B[1] - 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "C", "xy": (C[0] + 4, C[1] - 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "D", "xy": (D[0] - 6, D[1] + 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
        ])

    elif kind in ("trapezoid", "parallelogram"):
        if kind == "trapezoid":
            A = (x1 + W * rng.uniform(0.24, 0.34), y1 + H * 0.18)
            D = (x1 + W * rng.uniform(0.66, 0.78), y1 + H * 0.18)
            B = (x1 + W * 0.14, y1 + H * 0.82)
            C = (x1 + W * 0.86, y1 + H * 0.82)
        else:
            shift = W * rng.uniform(0.12, 0.22)
            A = (x1 + W * 0.16 + shift, y1 + H * 0.20)
            D = (x1 + W * 0.82, y1 + H * 0.20)
            B = (x1 + W * 0.16, y1 + H * 0.80)
            C = (x1 + W * 0.82 - shift, y1 + H * 0.80)

        quad = [
            _interp_segment(A, D, 6.0, wob, rng),
            _interp_segment(D, C, 6.0, wob, rng),
            _interp_segment(C, B, 6.0, wob, rng),
            _interp_segment(B, A, 6.0, wob, rng),
        ]
        g, t = _make_graphic_token("<prim:poly>", quad, lw, color_rgb, t, is_handwritten=is_handwritten)
        graphics.append(g)

        # Diagonal BD + optional midline / second diagonal AC
        g_d1, t = _make_graphic_token("<prim:line>", [_interp_segment(B, D, 6.0, wob, rng)], lw * 0.9, color_rgb, t, is_handwritten=is_handwritten)
        graphics.append(g_d1)
        if rng.random() < 0.55:
            g_d2, t = _make_graphic_token("<prim:dashed>", _dashed_polylines(A, C), lw * 0.85, color_rgb, t, is_handwritten=is_handwritten)
            graphics.append(g_d2)

        labels.extend([
            {"text": "A", "xy": (A[0] - lbl_fs * 0.8, A[1] - lbl_fs), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "D", "xy": (D[0] + 3, D[1] - lbl_fs), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "B", "xy": (B[0] - lbl_fs * 0.8, B[1] + 2), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "C", "xy": (C[0] + 3, C[1] + 2), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
        ])

    elif kind == "circle_chord":
        R = min(W, H) * rng.uniform(0.34, 0.40)
        n_c = 52
        circ = [(cx + R * math.cos(2.0 * math.pi * i / (n_c - 1)), cy + R * math.sin(2.0 * math.pi * i / (n_c - 1))) for i in range(n_c)]
        g_c, t = _make_graphic_token("<prim:circle_arc>", [circ], lw, color_rgb, t, is_handwritten=is_handwritten)
        graphics.append(g_c)

        # Inscribed chord AB & radius OA, OB (or diameter + inscribed triangle)
        a1 = rng.uniform(-2.6, -1.8)
        a2 = rng.uniform(-0.8, -0.2)
        a3 = rng.uniform(0.6, 2.2)
        PA = (cx + R * math.cos(a1), cy + R * math.sin(a1))
        PB = (cx + R * math.cos(a2), cy + R * math.sin(a2))
        PC = (cx + R * math.cos(a3), cy + R * math.sin(a3))
        if rng.random() < 0.55:
            tri = [_interp_segment(PA, PB, 6.0, wob, rng), _interp_segment(PB, PC, 6.0, wob, rng), _interp_segment(PC, PA, 6.0, wob, rng)]
            g_t, t = _make_graphic_token("<prim:poly>", tri, lw * 0.9, color_rgb, t, is_handwritten=is_handwritten)
            graphics.append(g_t)
            labels.extend([
                {"text": "O", "xy": (cx + 3, cy - 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
                {"text": "A", "xy": (PA[0] - lbl_fs, PA[1] - lbl_fs * 0.7), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
                {"text": "B", "xy": (PB[0] + 4, PB[1] - lbl_fs * 0.7), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
                {"text": "C", "xy": (PC[0] + 4, PC[1] + 2), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            ])
        else:
            g_r1, t = _make_graphic_token("<prim:line>", [_interp_segment((cx, cy), PA, 5.0, wob, rng)], lw * 0.9, color_rgb, t, is_handwritten=is_handwritten)
            g_r2, t = _make_graphic_token("<prim:line>", [_interp_segment((cx, cy), PB, 5.0, wob, rng)], lw * 0.9, color_rgb, t, is_handwritten=is_handwritten)
            g_ch, t = _make_graphic_token("<prim:dashed>", _dashed_polylines(PA, PB), lw * 0.85, color_rgb, t, is_handwritten=is_handwritten)
            graphics.extend([g_r1, g_r2, g_ch])
            labels.extend([
                {"text": "O", "xy": (cx - 6, cy + 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
                {"text": "A", "xy": (PA[0] - lbl_fs, PA[1] - lbl_fs * 0.8), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
                {"text": "B", "xy": (PB[0] + 4, PB[1] - lbl_fs * 0.8), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            ])

    else:
        # Parallel lines + transversal with angle arcs
        y_top = y1 + H * 0.30
        y_bot = y1 + H * 0.72
        g_l1, t = _make_graphic_token("<prim:line>", [_interp_segment((x1 + W * 0.08, y_top), (x1 + W * 0.92, y_top), 6.0, wob, rng)], lw, color_rgb, t, is_handwritten=is_handwritten)
        g_l2, t = _make_graphic_token("<prim:line>", [_interp_segment((x1 + W * 0.08, y_bot), (x1 + W * 0.92, y_bot), 6.0, wob, rng)], lw, color_rgb, t, is_handwritten=is_handwritten)
        p_t0 = (x1 + W * 0.68, y1 + H * 0.10)
        p_t1 = (x1 + W * 0.32, y1 + H * 0.92)
        g_tr, t = _make_graphic_token("<prim:line>", [_interp_segment(p_t0, p_t1, 6.0, wob, rng)], lw, color_rgb, t, is_handwritten=is_handwritten)
        graphics.extend([g_l1, g_l2, g_tr])
        # Intersection 1 on top line
        u_top = (y_top - p_t0[1]) / max(1e-3, p_t1[1] - p_t0[1])
        ix1 = p_t0[0] + u_top * (p_t1[0] - p_t0[0])
        r_a = 15.0
        ang_tr = math.atan2(p_t0[1] - p_t1[1], p_t0[0] - p_t1[0])
        arc1 = [(ix1 + r_a * math.cos(ang_tr * u), y_top + r_a * math.sin(ang_tr * u)) for u in np.linspace(0.0, 1.0, 14)]
        g_a1, t = _make_graphic_token("<prim:circle_arc>", [arc1], lw * 0.85, annot_color_rgb, t, is_handwritten=True)
        graphics.append(g_a1)
        labels.extend([
            {"text": "a", "xy": (x1 + W * 0.86, y_top - lbl_fs - 1), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "b", "xy": (x1 + W * 0.86, y_bot - lbl_fs - 1), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": color_rgb},
            {"text": "1", "xy": (ix1 + 14, y_top - lbl_fs), "font_size": lbl_fs * 0.85, "modality": lbl_mod, "color_rgb": annot_color_rgb},
        ])

    return graphics, labels, t


# ==============================================================================
# 3. FUNCTION & COORDINATE PLOTS (抛物线/一次函数/正弦波/反比例双曲线/指数/物理v-t图)
# ==============================================================================

def build_function_graph(
    box: tuple[float, float, float, float],
    rng: random.Random,
    start_time_ms: float,
    *,
    is_handwritten: bool = False,
    axis_color: tuple[int, int, int] = (32, 36, 44),
    curve_color: tuple[int, int, int] = (24, 30, 42),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Generate a Cartesian function/physics plot with exact atomic trajectories."""
    x1, y1, x2, y2 = box
    W = max(100.0, x2 - x1)
    H = max(100.0, y2 - y1)
    t = float(start_time_ms)
    lw = rng.uniform(1.7, 2.3)
    lbl_fs = float(np.clip(min(W, H) * 0.10, 13.0, 20.0))
    lbl_mod = "handwritten" if is_handwritten else "printed"

    kind = rng.choice(["parabola", "linear", "trig_sine", "hyperbola", "exp_curve", "physics_vt"])
    graphics: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []

    if kind == "physics_vt":
        # First-quadrant physics v-t or P-V plot
        ox, oy = x1 + W * 0.16, y1 + H * 0.84
        gx_ax, t = build_pointer_arrow((ox - 6, oy), (x1 + W * 0.92, oy), axis_color, rng, t, width_px=lw, curved=False, is_handwritten=is_handwritten)
        gy_ax, t = build_pointer_arrow((ox, oy + 6), (ox, y1 + H * 0.10), axis_color, rng, t, width_px=lw, curved=False, is_handwritten=is_handwritten)
        graphics.extend([gx_ax, gy_ax])

        p0 = (ox, oy)
        p1 = (ox + W * 0.25, oy - H * 0.52)
        p2 = (ox + W * 0.54, oy - H * 0.52)
        p3 = (ox + W * 0.70, oy)
        poly = _interp_segment(p0, p1, 5.0) + _interp_segment(p1, p2, 5.0)[1:] + _interp_segment(p2, p3, 5.0)[1:]
        g_pl, t = _make_graphic_token("<prim:poly>", [poly], lw * 1.15, curve_color, t, is_handwritten=is_handwritten)
        graphics.append(g_pl)
        g_d1, t = _make_graphic_token("<prim:dashed>", _dashed_polylines(p1, (p1[0], oy)), lw * 0.8, axis_color, t, is_handwritten=is_handwritten)
        graphics.append(g_d1)
        ax_x_lbl, ax_y_lbl = rng.choice([("t", "v"), ("t", "s"), ("V", "P"), ("I", "U")])
        labels.extend([
            {"text": "O", "xy": (ox - lbl_fs * 0.9, oy + 2), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": axis_color},
            {"text": ax_x_lbl, "xy": (x1 + W * 0.88, oy + 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": axis_color},
            {"text": ax_y_lbl, "xy": (ox - lbl_fs * 0.95, y1 + H * 0.08), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": axis_color},
        ])
        return graphics, labels, t

    # Standard 4-quadrant Cartesian axes
    ox = x1 + W * rng.uniform(0.42, 0.56)
    oy = y1 + H * rng.uniform(0.46, 0.62)
    gx_ax, t = build_pointer_arrow((x1 + W * 0.08, oy), (x1 + W * 0.94, oy), axis_color, rng, t, width_px=lw, curved=False, is_handwritten=is_handwritten)
    gy_ax, t = build_pointer_arrow((ox, y1 + H * 0.92), (ox, y1 + H * 0.08), axis_color, rng, t, width_px=lw, curved=False, is_handwritten=is_handwritten)
    graphics.extend([gx_ax, gy_ax])

    sx = W * 0.36
    sy = H * 0.34

    if kind == "parabola":
        a = rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.35)
        h_s = rng.uniform(-0.25, 0.25)
        k_s = rng.uniform(-0.45, 0.35)
        pts = []
        for u in np.linspace(-0.95, 0.95, 48):
            xv = h_s + u * 0.92
            yv = a * (u * 0.92) ** 2 + k_s
            px = ox + xv * sx
            py = oy - yv * sy
            if x1 + 6 <= px <= x2 - 6 and y1 + 8 <= py <= y2 - 8:
                pts.append((float(px), float(py)))
        if len(pts) >= 4:
            g_c, t = _make_graphic_token("<prim:curve>", [pts], lw * 1.15, curve_color, t, is_handwritten=is_handwritten)
            graphics.append(g_c)
        # Optional dashed axis of symmetry
        if abs(h_s) > 0.08 and rng.random() < 0.6:
            ax_x = ox + h_s * sx
            g_sym, t = _make_graphic_token("<prim:dashed>", _dashed_polylines((ax_x, y1 + H * 0.16), (ax_x, y1 + H * 0.84)), lw * 0.8, axis_color, t, is_handwritten=is_handwritten)
            graphics.append(g_sym)

    elif kind == "linear":
        k_sl = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.25)
        b_int = rng.uniform(-0.35, 0.45)
        pts = []
        for u in np.linspace(-0.92, 0.92, 24):
            px = ox + u * sx
            py = oy - (k_sl * u + b_int) * sy
            if x1 + 8 <= px <= x2 - 8 and y1 + 10 <= py <= y2 - 10:
                pts.append((float(px), float(py)))
        if len(pts) >= 2:
            g_l, t = _make_graphic_token("<prim:line>", [pts], lw * 1.15, curve_color, t, is_handwritten=is_handwritten)
            graphics.append(g_l)

    elif kind == "trig_sine":
        amp = rng.uniform(0.45, 0.72)
        cycles = rng.uniform(1.0, 1.5)
        phase = rng.choice([0.0, math.pi * 0.5])
        pts = []
        for u in np.linspace(-0.92, 0.92, 56):
            px = ox + u * sx
            py = oy - amp * math.sin(u * math.pi * cycles * 2.0 + phase) * sy
            pts.append((float(px), float(py)))
        g_s, t = _make_graphic_token("<prim:curve>", [pts], lw * 1.15, curve_color, t, is_handwritten=is_handwritten)
        graphics.append(g_s)

    elif kind == "hyperbola":
        k_h = rng.choice([-1.0, 1.0]) * rng.uniform(0.16, 0.28)
        for sign in (-1.0, 1.0):
            pts = []
            for u in np.linspace(0.22, 0.95, 32):
                xv = sign * u
                yv = k_h / xv
                px = ox + xv * sx
                py = oy - yv * sy
                if x1 + 8 <= px <= x2 - 8 and y1 + 10 <= py <= y2 - 10:
                    pts.append((float(px), float(py)))
            if len(pts) >= 4:
                g_h, t = _make_graphic_token("<prim:curve>", [pts], lw * 1.15, curve_color, t, is_handwritten=is_handwritten)
                graphics.append(g_h)

    else:  # exp_curve or cubic
        pts = []
        is_cubic = rng.random() < 0.5
        for u in np.linspace(-0.88, 0.88, 44):
            yv = (u ** 3 * 1.2) if is_cubic else (0.28 * math.exp(1.65 * u) - 0.15)
            px = ox + u * sx
            py = oy - yv * sy
            if x1 + 8 <= px <= x2 - 8 and y1 + 10 <= py <= y2 - 10:
                pts.append((float(px), float(py)))
        if len(pts) >= 4:
            g_e, t = _make_graphic_token("<prim:curve>", [pts], lw * 1.15, curve_color, t, is_handwritten=is_handwritten)
            graphics.append(g_e)

    labels.extend([
        {"text": "O", "xy": (ox - lbl_fs * 0.85, oy + 2), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": axis_color},
        {"text": "x", "xy": (x1 + W * 0.90, oy + 4), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": axis_color},
        {"text": "y", "xy": (ox + 5, y1 + H * 0.06), "font_size": lbl_fs, "modality": lbl_mod, "color_rgb": axis_color},
    ])
    return graphics, labels, t


def build_table_grid(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    col_xs: list[float],
    row_ys: list[float],
    color_rgb: tuple[int, int, int],
    start_time_ms: float,
    width_px: float = 1.6,
) -> tuple[list[dict[str, Any]], float]:
    """Generate clean textbook table borders: outer rectangle `<prim:poly>` + interior `<prim:line>` dividers."""
    t = float(start_time_ms)
    graphics: list[dict[str, Any]] = []
    outer = [
        _interp_segment((x1, y1), (x2, y1), 10.0),
        _interp_segment((x2, y1), (x2, y2), 10.0),
        _interp_segment((x2, y2), (x1, y2), 10.0),
        _interp_segment((x1, y2), (x1, y1), 10.0),
    ]
    g_out, t = _make_graphic_token("<prim:poly>", outer, width_px, color_rgb, t, is_handwritten=False)
    graphics.append(g_out)
    for rx in col_xs:
        g_v, t = _make_graphic_token("<prim:line>", [_interp_segment((rx, y1), (rx, y2), 10.0)], width_px * 0.9, color_rgb, t, is_handwritten=False)
        graphics.append(g_v)
    for ry in row_ys:
        g_h, t = _make_graphic_token("<prim:line>", [_interp_segment((x1, ry), (x2, ry), 10.0)], width_px * 0.9, color_rgb, t, is_handwritten=False)
        graphics.append(g_h)
    return graphics, t
