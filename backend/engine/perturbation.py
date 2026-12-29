"""Kinematic handwriting perturbation, Chaikin curve smoothing, and Ornstein-Uhlenbeck human layout habits.

Key layout-breaking upgrades:
- Replaces predictable sine waves with correlated Ornstein-Uhlenbeck (OU) random walks for:
    * vertical baseline bobbing (momentum across consecutive chars!)
    * character scale rhythm (characters naturally swell/shrink in smooth phrases!)
    * per-character slant micro-drift
- Per-line independent slope (e.g. -2.2°..+2.8° on unlined paper, gentler on ruled paper) + parabolic wrist-pivot arch!
- Automatic mild organic whole-answer tilt on short blank answers when rotation_deg==0
"""
from __future__ import annotations

import math
import random
from typing import Iterable

from .formula_layout import PlacedGlyph
from .ir import PenPresetConfig, StrokeTrajectory, WriterProfileConfig


def chaikin_smooth(pts: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    out = list(pts)
    for _ in range(iterations):
        if len(out) < 3:
            return out
        nxt: list[tuple[float, float]] = [out[0]]
        for i in range(len(out) - 1):
            x0, y0 = out[i]
            x1, y1 = out[i + 1]
            nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        nxt.append(out[-1])
        out = nxt
    return out


def resample_polyline(pts: list[tuple[float, float]], step_px: float = 2.6) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return list(pts)
    cum: list[float] = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1]
    if total < 1e-4:
        return [pts[0], pts[-1]]
    n_seg = max(2, min(200, int(math.ceil(total / max(0.9, step_px)))))
    out: list[tuple[float, float]] = [pts[0]]
    seg_idx = 0
    for k in range(1, n_seg):
        target = total * (k / n_seg)
        while seg_idx < len(cum) - 2 and cum[seg_idx + 1] < target:
            seg_idx += 1
        d0, d1 = cum[seg_idx], cum[seg_idx + 1]
        frac = (target - d0) / max(1e-6, d1 - d0)
        out.append((
            pts[seg_idx][0] + (pts[seg_idx + 1][0] - pts[seg_idx][0]) * frac,
            pts[seg_idx][1] + (pts[seg_idx + 1][1] - pts[seg_idx][1]) * frac,
        ))
    out.append(pts[-1])
    return out


def _perturb_stroke_geometry(
    raw_pts: list[tuple[float, float]],
    *,
    profile: WriterProfileConfig,
    ref_scale_px: float,
    jitter_scale: float,
    rng: random.Random,
    is_neural: bool = False,
    is_cjk_fallback: bool = False,
    is_ruler: bool = False,
) -> list[tuple[float, float]]:
    if len(raw_pts) < 2:
        return list(raw_pts)

    if is_neural:
        smoothed = chaikin_smooth(raw_pts, iterations=2)
        step = max(1.6, min(3.4, ref_scale_px * 0.075))
        pts = resample_polyline(smoothed, step_px=step)
        extra_j = max(0.0, (profile.stroke_jitter * jitter_scale - 0.25)) * 0.35
        if extra_j < 0.03 or len(pts) < 3:
            return pts
        amp = extra_j * min(ref_scale_px * 0.026, 1.35)
        p1x, p1y = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        n = len(pts)
        return [
            (px + amp * math.sin(i / max(1, n - 1) * math.pi + p1x),
             py + amp * math.sin(i / max(1, n - 1) * math.pi + p1y))
            for i, (px, py) in enumerate(pts)
        ]

    step = max(1.8, min(3.8, ref_scale_px * 0.08))
    pts = resample_polyline(raw_pts, step_px=step)
    n = len(pts)
    if n < 2:
        return pts

    dx_all = pts[-1][0] - pts[0][0]
    dy_all = pts[-1][1] - pts[0][1]
    chord_len = math.hypot(dx_all, dy_all)
    eff_jitter = max(0.0, profile.stroke_jitter * jitter_scale * (0.20 if is_ruler else 1.0))
    eff_bow = max(0.0, profile.bowing * jitter_scale * (0.14 if is_ruler else 1.15))

    ov_px = profile.overshoot * ref_scale_px * jitter_scale * (0.25 if is_ruler else 0.85)
    if chord_len > 5.0 and ov_px > 0.2:
        t0x, t0y = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        d0 = math.hypot(t0x, t0y) or 1.0
        ext0 = rng.uniform(-0.25, 0.60) * ov_px
        pts[0] = (pts[0][0] - (t0x / d0) * ext0, pts[0][1] - (t0y / d0) * ext0)

        t1x, t1y = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        d1 = math.hypot(t1x, t1y) or 1.0
        ext1 = rng.uniform(-0.15, 0.85) * ov_px
        pts[-1] = (pts[-1][0] + (t1x / d1) * ext1, pts[-1][1] + (t1y / d1) * ext1)

    cjk_horiz_tilt = 0.0
    if is_cjk_fallback and chord_len > ref_scale_px * 0.22 and abs(dy_all) < abs(dx_all) * 0.30 and dx_all > 0:
        cjk_horiz_tilt = -rng.uniform(0.045, 0.095) * jitter_scale

    amp = eff_jitter * min(ref_scale_px * 0.038, 2.4)
    bow_amp = eff_bow * min(chord_len * 0.052, ref_scale_px * 0.095, 5.8) * rng.uniform(-1.0, 1.0)
    p1x, p1y = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    p2x, p2y = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    f1 = rng.uniform(0.7, 1.3)
    f2 = rng.uniform(1.6, 2.5)

    nx, ny = (-dy_all / max(chord_len, 1e-4), dx_all / max(chord_len, 1e-4))
    out: list[tuple[float, float]] = []
    cx0, cy0 = pts[0]
    for i, (px, py) in enumerate(pts):
        u = i / max(1, n - 1)
        arch = 4.0 * u * (1.0 - u)
        jx = amp * (0.68 * math.sin(u * math.pi * f1 + p1x) + 0.32 * math.sin(u * math.pi * f2 + p2x))
        jy = amp * (0.68 * math.sin(u * math.pi * f1 + p1y) + 0.32 * math.sin(u * math.pi * f2 + p2y))
        bx = nx * bow_amp * arch
        by = ny * bow_amp * arch
        hy = (px - cx0) * cjk_horiz_tilt
        out.append((px + jx + bx, py + jy + by + hy))

    return chaikin_smooth(out, iterations=1)


def _synthesize_kinematics(
    pts: list[tuple[float, float]],
    *,
    profile: WriterProfileConfig,
    start_time_ms: float,
    pen_state: str,
    rng: random.Random,
    taper_tail: bool = True,
) -> tuple[list[list[float]], float]:
    n = len(pts)
    if n == 0:
        return [], start_time_ms
    if n == 1:
        return [[round(pts[0][0], 2), round(pts[0][1], 2), 0.78, round(start_time_ms, 1)]], start_time_ms + 14.0

    speed = max(90.0, profile.writing_speed_px_per_sec * rng.uniform(0.86, 1.14))
    if pen_state == "ligature":
        speed *= 1.9

    t_cur = start_time_ms
    pvar = profile.pressure_variation
    base_p = 0.25 if pen_state == "ligature" else rng.uniform(0.86, 0.99)
    p_phase = rng.uniform(0, 2 * math.pi)
    result: list[list[float]] = []

    for i, (x, y) in enumerate(pts):
        u = i / max(1, n - 1)
        if i > 0:
            ds = math.hypot(x - pts[i - 1][0], y - pts[i - 1][1])
            curv_factor = 1.0
            if 0 < i < n - 1:
                v1x, v1y = x - pts[i - 1][0], y - pts[i - 1][1]
                v2x, v2y = pts[i + 1][0] - x, pts[i + 1][1] - y
                m1, m2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if m1 > 1e-4 and m2 > 1e-4:
                    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (m1 * m2)))
                    curv_factor = 0.45 + 0.55 * ((cos_a + 1.0) * 0.5)
            edge_speed = 0.72 + 0.48 * math.sin(u * math.pi)
            dt_ms = (ds / max(45.0, speed * curv_factor * edge_speed)) * 1000.0
            t_cur += max(1.0, dt_ms)

        if pen_state == "ligature":
            env = 0.5 + 0.5 * math.sin(u * math.pi)
        else:
            ramp_in = 0.72 + 0.28 * (min(1.0, u / 0.10) ** 0.6)
            ramp_out = (1.0 - 0.55 * (max(0.0, (u - 0.82) / 0.18) ** 1.45)) if taper_tail else 1.0
            wander = 1.0 + 0.09 * pvar * math.sin(u * math.pi * 2.2 + p_phase)
            env = ramp_in * ramp_out * wander
        pressure = max(0.16, min(1.0, base_p * env))
        result.append([round(x, 2), round(y, 2), round(pressure, 3), round(t_cur, 1)])

    return result, t_cur


def _make_trajectory(
    *,
    pts_xyt: list[list[float]],
    stroke_id: str,
    stroke_index: int,
    layer_id: str,
    semantic_role: str,
    pen_state: str,
    char_index: int | None,
    char: str | None,
    source: str,
    pen: PenPresetConfig,
    width: int,
    height: int,
) -> StrokeTrajectory:
    xs = [p[0] for p in pts_xyt]
    ys = [p[1] for p in pts_xyt]
    bx1, by1, bx2, by2 = min(xs), min(ys), max(xs), max(ys)
    inv_w = 1000.0 / max(1, width)
    inv_h = 1000.0 / max(1, height)
    pts_norm = [[round(p[0] * inv_w, 2), round(p[1] * inv_h, 2), p[2], p[3]] for p in pts_xyt]
    return StrokeTrajectory(
        stroke_id=stroke_id,
        stroke_index=stroke_index,
        layer_id=layer_id,
        semantic_role=semantic_role,
        pen_state=pen_state,  # type: ignore[arg-type]
        char_index=char_index,
        char=char,
        source=source,
        pen_preset=pen.pen_id,
        color_hex=pen.color_hex,
        base_width_px=round(pen.base_width_px * (0.40 if pen_state == "ligature" else 1.0), 2),
        start_time_ms=pts_xyt[0][3],
        end_time_ms=pts_xyt[-1][3],
        points_px=pts_xyt,
        points_norm=pts_norm,
        bbox_px=[round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
        bbox_norm=[
            round(bx1 * inv_w, 2),
            round(by1 * inv_h, 2),
            round(bx2 * inv_w, 2),
            round(by2 * inv_h, 2),
        ],
    )


def perturb_placed_glyphs(
    glyphs: list[PlacedGlyph],
    *,
    layer_id: str,
    semantic_role: str,
    profile: WriterProfileConfig,
    pen: PenPresetConfig,
    canvas_w: int,
    canvas_h: int,
    jitter_scale: float = 1.0,
    ligature_override: float | None = None,
    rotation_deg: float = 0.0,
    ruled_lines: bool = False,
    start_stroke_index: int = 0,
    start_time_ms: float = 0.0,
    rng: random.Random,
) -> tuple[list[StrokeTrajectory], int, float]:
    """Apply authentic OU momentum drift, per-line slope/wrist-arch, and smooth stroke kinematics."""
    trajectories: list[StrokeTrajectory] = []
    s_idx = start_stroke_index
    t_ms = start_time_ms
    if not glyphs:
        return trajectories, s_idx, t_ms

    all_pts = [pt for g in glyphs for st in g.strokes for pt in st]
    if not all_pts:
        return trajectories, s_idx, t_ms
    layer_cx = sum(p[0] for p in all_pts) / len(all_pts)
    layer_cy = sum(p[1] for p in all_pts) / len(all_pts)

    messy = max(0.0, min(2.5, profile.layout_messiness * jitter_scale))
    # Subtle natural whole-block hand tilt even when caller left rotation_deg==0 (especially on unlined paper!)
    eff_rot = rotation_deg
    if abs(eff_rot) < 1e-3 and messy > 0.15 and not ruled_lines:
        eff_rot = rng.gauss(0.0, 1.35 * min(1.5, messy))
    rot_rad = math.radians(eff_rot)
    cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)

    slant_tan = math.tan(math.radians(profile.slant_deg))

    # Measure per-line x spans to apply per-line natural slope & wrist-pivot parabolic arch!
    line_x_bounds: dict[int, list[float]] = {}
    for g in glyphs:
        if not g.strokes:
            continue
        b = line_x_bounds.setdefault(g.line_index, [g.x, g.x])
        b[0] = min(b[0], g.x)
        b[1] = max(b[1], g.x + g.scale)

    # Independent per-line slope & wrist arch (damped on ruled paper so text still roughly follows rulings)
    line_geom: dict[int, tuple[float, float, float]] = {}
    rule_damp = 0.42 if ruled_lines else 1.0
    for l_idx, (lx0, lx1) in line_x_bounds.items():
        # Typical unlined human handwriting line slopes between -2.2 deg (upward right) and +1.8 deg
        slope_deg = rng.gauss(-0.35 * profile.line_slope_deg, 1.35 * messy * rule_damp)
        slope_tan_l = math.tan(math.radians(max(-4.5, min(4.5, slope_deg))))
        # Subtle wrist-pivot arch across the line
        arch_amp = rng.gauss(0.0, 0.16 * messy * rule_damp)
        # Subtle per-line vertical offset so lines don't sit identically on the ruling
        y_bias = rng.gauss(0.0, 0.08 * messy)
        line_geom[l_idx] = (slope_tan_l, arch_amp, y_bias)

    # Correlated Ornstein-Uhlenbeck (OU) random walks for momentum across consecutive characters!
    ou_y = 0.0
    ou_scale = 0.0
    ou_slant = 0.0
    ou_x = 0.0
    prev_line_idx: int | None = None

    for g in glyphs:
        if not g.strokes:
            continue
        if prev_line_idx is not None and g.line_index != prev_line_idx:
            t_ms += profile.line_pause_ms * rng.uniform(0.75, 1.30)
            # Soft reset OU walks at start of a new line
            ou_y = rng.gauss(0.0, 0.04 * messy)
            ou_scale *= 0.4
            ou_x = 0.0
        elif prev_line_idx is not None:
            t_ms += profile.char_pause_ms * rng.uniform(0.70, 1.35)
        prev_line_idx = g.line_index

        # Step correlated OU processes (phi ~ 0.72 gives realistic 3-5 char human drift bursts!)
        ou_y = 0.74 * ou_y + rng.gauss(0.0, profile.baseline_drift * 0.62 * messy)
        ou_y = max(-0.24 * messy, min(0.24 * messy, ou_y))
        ou_scale = 0.70 * ou_scale + rng.gauss(0.0, profile.size_jitter * 0.65 * messy)
        ou_scale = max(-0.18 * messy, min(0.20 * messy, ou_scale))
        ou_slant = 0.72 * ou_slant + rng.gauss(0.0, 0.032 * messy)
        ou_x = 0.65 * ou_x + rng.gauss(0.0, profile.spacing_jitter * 0.25 * messy)

        # Combine OU momentum with small per-character micro-variation
        sx = max(0.76, min(1.26, 1.0 + ou_scale + rng.gauss(0.0, profile.size_jitter * 0.45 * messy)))
        sy = sx * (1.0 + rng.gauss(0.0, profile.aspect_jitter * 0.65 * messy))
        char_rot = math.radians(rng.gauss(0.0, 2.6 * min(1.6, messy)))
        c_cr, s_cr = math.cos(char_rot), math.sin(char_rot)
        char_slant = slant_tan + ou_slant

        # Per-line slope + parabolic wrist-pivot arch
        lx0, lx1 = line_x_bounds[g.line_index]
        line_span = max(g.scale * 2.0, lx1 - lx0)
        u_line = max(0.0, min(1.0, (g.x - lx0) / line_span))
        slope_tan_l, arch_amp, y_bias = line_geom[g.line_index]
        slope_y = (g.x - lx0) * slope_tan_l
        arch_y = (4.0 * u_line * (1.0 - u_line) - 0.5) * arch_amp * g.scale
        total_y_off = (ou_y + y_bias + rng.gauss(0.0, 0.025 * messy)) * g.scale + slope_y + arch_y
        total_x_off = ou_x * g.scale

        g_pts = [pt for st in g.strokes for pt in st]
        gcx = (min(p[0] for p in g_pts) + max(p[0] for p in g_pts)) * 0.5
        gcy = (min(p[1] for p in g_pts) + max(p[1] for p in g_pts)) * 0.5
        is_cjk_fallback = (g.source == "hanzi_median")

        for st_i, raw_st in enumerate(g.strokes):
            rad_dx = rng.uniform(-profile.radical_shift, profile.radical_shift) * g.scale * jitter_scale if is_cjk_fallback else 0.0
            rad_dy = rng.uniform(-profile.radical_shift, profile.radical_shift) * g.scale * jitter_scale if is_cjk_fallback else 0.0

            transformed: list[tuple[float, float]] = []
            for px, py in raw_st:
                lx = (px - gcx) * sx
                ly = (py - gcy) * sy
                rlx = lx * c_cr - ly * s_cr
                rly = lx * s_cr + ly * c_cr
                rlx -= rly * char_slant
                nx = gcx + rlx + total_x_off + rad_dx
                ny = gcy + rly + total_y_off + rad_dy
                if abs(eff_rot) > 1e-3:
                    rx = layer_cx + (nx - layer_cx) * cos_r - (ny - layer_cy) * sin_r
                    ry = layer_cy + (nx - layer_cx) * sin_r + (ny - layer_cy) * cos_r
                    nx, ny = rx, ry
                transformed.append((nx, ny))

            perturbed = _perturb_stroke_geometry(
                transformed,
                profile=profile,
                ref_scale_px=g.scale,
                jitter_scale=jitter_scale,
                rng=rng,
                is_neural=g.is_neural,
                is_cjk_fallback=is_cjk_fallback,
            )

            if st_i > 0:
                t_ms += profile.stroke_pause_ms * rng.uniform(0.65, 1.25)

            pts_xyt, t_ms = _synthesize_kinematics(
                perturbed, profile=profile, start_time_ms=t_ms, pen_state="down", rng=rng
            )
            trajectories.append(
                _make_trajectory(
                    pts_xyt=pts_xyt,
                    stroke_id=f"{layer_id}_s{s_idx:04d}",
                    stroke_index=s_idx,
                    layer_id=layer_id,
                    semantic_role=semantic_role,
                    pen_state="down",
                    char_index=g.char_index,
                    char=g.char,
                    source=g.source,
                    pen=pen,
                    width=canvas_w,
                    height=canvas_h,
                )
            )
            s_idx += 1

    return trajectories, s_idx, t_ms


def perturb_vector_strokes(
    raw_strokes: Iterable[list[tuple[float, float]]],
    *,
    layer_id: str,
    semantic_role: str,
    source: str,
    profile: WriterProfileConfig,
    pen: PenPresetConfig,
    canvas_w: int,
    canvas_h: int,
    ref_scale_px: float = 48.0,
    jitter_scale: float = 1.0,
    is_ruler: bool = False,
    passes: int = 1,
    rotation_deg: float = 0.0,
    start_stroke_index: int = 0,
    start_time_ms: float = 0.0,
    rng: random.Random,
) -> tuple[list[StrokeTrajectory], int, float]:
    strokes_list = [st for st in raw_strokes if len(st) >= 2]
    trajectories: list[StrokeTrajectory] = []
    s_idx = start_stroke_index
    t_ms = start_time_ms
    if not strokes_list:
        return trajectories, s_idx, t_ms

    all_pts = [pt for st in strokes_list for pt in st]
    layer_cx = sum(p[0] for p in all_pts) / len(all_pts)
    layer_cy = sum(p[1] for p in all_pts) / len(all_pts)
    rot_rad = math.radians(rotation_deg)
    cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)

    for pass_i in range(max(1, min(3, passes))):
        for st in strokes_list:
            pts = list(st)
            if abs(rotation_deg) > 1e-3:
                pts = [
                    (layer_cx + (x - layer_cx) * cos_r - (y - layer_cy) * sin_r,
                     layer_cy + (x - layer_cx) * sin_r + (y - layer_cy) * cos_r)
                    for x, y in pts
                ]
            perturbed = _perturb_stroke_geometry(
                pts,
                profile=profile,
                ref_scale_px=ref_scale_px,
                jitter_scale=jitter_scale * (1.18 if pass_i > 0 else 1.0),
                rng=rng,
                is_neural=False,
                is_ruler=is_ruler,
            )
            pts_xyt, t_ms = _synthesize_kinematics(
                perturbed,
                profile=profile,
                start_time_ms=t_ms,
                pen_state="down",
                rng=rng,
                taper_tail=(pen.pen_type != "highlighter"),
            )
            trajectories.append(
                _make_trajectory(
                    pts_xyt=pts_xyt,
                    stroke_id=f"{layer_id}_s{s_idx:04d}",
                    stroke_index=s_idx,
                    layer_id=layer_id,
                    semantic_role=semantic_role,
                    pen_state="down",
                    char_index=None,
                    char=None,
                    source=source,
                    pen=pen,
                    width=canvas_w,
                    height=canvas_h,
                )
            )
            s_idx += 1
            t_ms += profile.stroke_pause_ms * rng.uniform(0.75, 1.35)

    return trajectories, s_idx, t_ms
