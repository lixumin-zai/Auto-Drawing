"""Center-Relative Normalized-Progress 3D Continuous Pen-Tip Trajectory representation:
C_j in R^{M x 4} = [u_x, u_y, z, dt_norm] spanning u in [0, 1] across ALL M points!

Zero-Box, Scale-Invariant, Clip-Free Physical Design:
- NO bounding box `[x1, y1, x2, y2]` needed! Anchored ONLY by the character's 2D trajectory center `(cx, cy) in [0, 1]^2`.
- Exact invertible isotropic `arcsinh` spatial mapping relative to `(cx, cy)`:
      u_x = arcsinh((x_norm - cx) / tau),   x_norm = cx + tau * sinh(u_x)
      u_y = arcsinh((y_norm - cy) / tau),   y_norm = cy + tau * sinh(u_y)
  * Small/normal 24-48px chars sit linearly in [-0.7, +0.7] with 1:1 isotropic aspect ratio (zero narrow-digit stretch!)
  * Huge/wide-span 200-600px chars/strokes sit smoothly inside [-2.8, +2.8] with ZERO window clipping!
- Index 0 is ALWAYS stroke 1 start; index M-1 is ALWAYS final stroke end (zero dead-tail padding!).
- z in [-1, 1]:
    * z > +0.05  : pen down writing; value encodes normalized stroke width / pressure in [0.18, 1.0]
    * z in [-0.05, +0.05] : faint air-ligature (`pen_state="ligature"`)
    * z < -0.05  : pen lifted flying smoothly in air between strokes (`z` dips cleanly to ~ -0.80)
- dt_norm in [0, 1] : normalized inter-point duration (`dt_ms / max_dt_ms`)
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from ..config import Pen3DConfig


def _dedup_stroke_points(pts: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Remove consecutive stationary duplicate points while keeping accumulated dt."""
    if len(pts) <= 2:
        return pts
    keep = [pts[0].copy()]
    acc_dt = 0.0
    for i in range(1, len(pts)):
        d = math.hypot(float(pts[i, 0] - keep[-1][0]), float(pts[i, 1] - keep[-1][1]))
        if d < eps and i < len(pts) - 1:
            acc_dt += float(pts[i, 3])
            continue
        p = pts[i].copy()
        p[3] += acc_dt
        acc_dt = 0.0
        keep.append(p)
    return np.stack(keep, axis=0).astype(np.float32)


def _curvature_adaptive_resample(
    pts: np.ndarray,
    target_n: int,
) -> np.ndarray:
    """Resample an (L, 4) stroke array [u_x, u_y, z_width, dt_ms] to `target_n` points,
    preserving endpoints and high-curvature corners while keeping arc-length balance.
    """
    pts = _dedup_stroke_points(pts)
    L = len(pts)
    if L == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if L == 1:
        out = np.repeat(pts[:1], target_n, axis=0)
        out[1:, 3] = 0.0
        return out.astype(np.float32)
    if target_n <= 2:
        out = np.stack([pts[0], pts[-1]], axis=0).astype(np.float32)
        out[1, 3] = float(np.sum(pts[1:, 3]))
        return out

    diffs = np.diff(pts[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-5:
        out = np.repeat(pts[:1], target_n, axis=0).astype(np.float32)
        out[1:, 3] = 0.0
        return out

    curv = np.zeros(L, dtype=np.float32)
    for i in range(1, L - 1):
        v1 = pts[i, :2] - pts[i - 1, :2]
        v2 = pts[i + 1, :2] - pts[i, :2]
        n1 = float(np.hypot(v1[0], v1[1]))
        n2 = float(np.hypot(v2[0], v2[1]))
        if n1 > 1e-5 and n2 > 1e-5:
            cos_a = max(-1.0, min(1.0, float((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2))))
            curv[i] = (1.0 - cos_a) * 0.5

    seg_weights = seg_lens + 0.30 * (total_len / max(1, L - 1)) * (curv[:-1] + curv[1:])
    cum_w = np.concatenate([[0.0], np.cumsum(seg_weights)])
    cum_w /= max(1e-6, cum_w[-1])

    cum_t = np.cumsum(pts[:, 3])
    cum_t -= cum_t[0]

    grid = np.linspace(0.0, 1.0, target_n, dtype=np.float32)
    out = np.zeros((target_n, 4), dtype=np.float32)
    for c in range(3):
        out[:, c] = np.interp(grid, cum_w, pts[:, c])
    t_resampled = np.interp(grid, cum_w, cum_t)
    out[0, 3] = float(pts[0, 3])
    out[1:, 3] = np.maximum(0.0, np.diff(t_resampled))
    return out


def encode_char_strokes_to_center_pen3d(
    strokes: list[dict[str, Any]],
    canvas_width: float,
    canvas_height: float,
    cfg: Pen3DConfig | None = None,
    ref_max_width_px: float = 8.0,
) -> tuple[tuple[float, float], np.ndarray]:
    """Encode a character's ordered global pixel strokes into:
        - `center_norm = (cx, cy)` in `[0, 1]^2` (pure geometric center of the character's strokes, ZERO bbox needed!)
        - `pen3d` in `R^{M x 4}` = `[u_x, u_y, z, dt_norm]` with exact invertible `arcsinh` relative coordinates!
    """
    cfg = cfg or Pen3DConfig()
    M = cfg.num_points
    tau = float(cfg.arcsinh_tau)
    W = max(2.0, float(canvas_width))
    H = max(2.0, float(canvas_height))

    # 1. Compute pure trajectory center (cx, cy) in normalized [0, 1]^2 directly from stroke points!
    all_xn: list[float] = []
    all_yn: list[float] = []
    for st in strokes:
        raw_pts = st.get("points") or st.get("points_px") or []
        if len(raw_pts) < 2:
            continue
        for pt in raw_pts:
            all_xn.append(float(pt[0]) / W)
            all_yn.append(float(pt[1]) / H)

    if not all_xn:
        out = np.zeros((M, 4), dtype=np.float32)
        out[:, 2] = -1.0
        return (0.0, 0.0), out

    cx = float(np.clip(0.5 * (min(all_xn) + max(all_xn)), 0.005, 0.995))
    cy = float(np.clip(0.5 * (min(all_yn) + max(all_yn)), 0.005, 0.995))

    # 2. Convert every stroke point into isotropic arcsinh relative coordinates [u_x, u_y, z, dt]
    valid_strokes: list[tuple[np.ndarray, str]] = []
    for st in strokes:
        raw_pts = st.get("points") or st.get("points_px") or []
        if len(raw_pts) < 2:
            continue
        pstate = str(st.get("pen_state", "down"))
        base_w = float(st.get("base_width_px", st.get("width_px", 2.2)))
        arr = np.zeros((len(raw_pts), 4), dtype=np.float32)
        prev_t = float(raw_pts[0][3]) if len(raw_pts[0]) >= 4 else 0.0
        for i, pt in enumerate(raw_pts):
            dx = (float(pt[0]) / W) - cx
            dy = (float(pt[1]) / H) - cy
            ux = math.asinh(dx / tau)
            uy = math.asinh(dy / tau)
            if pstate == "ligature":
                z_val = 0.0
            else:
                if len(pt) >= 3:
                    p_raw = float(pt[2])
                    eff_w = (p_raw * base_w) if p_raw <= 1.05 else p_raw
                else:
                    eff_w = base_w
                z_val = float(np.clip(0.18 + 0.82 * (eff_w / max(1.0, ref_max_width_px)), 0.18, 1.0))
            if len(pt) >= 4:
                cur_t = float(pt[3])
                dt = max(0.0, cur_t - prev_t) if i > 0 else 0.0
                prev_t = cur_t
            else:
                dt = 6.0 if i > 0 else 0.0
            arr[i] = [ux, uy, z_val, dt]
        arr = _dedup_stroke_points(arr)
        if len(arr) >= 2:
            valid_strokes.append((arr, pstate))

    out = np.zeros((M, 4), dtype=np.float32)
    if not valid_strokes:
        out[:, 2] = -1.0
        return (cx, cy), out

    max_strokes = max(1, (M + 1) // 3)
    if len(valid_strokes) > max_strokes:
        valid_strokes = valid_strokes[:max_strokes]

    n_strokes = len(valid_strokes)
    if n_strokes == 1:
        air_n = 0
    elif n_strokes <= 16:
        air_n = cfg.air_points_per_gap
    elif n_strokes <= 26:
        air_n = max(2, cfg.air_points_per_gap - 1)
    else:
        air_n = 1

    total_air = (n_strokes - 1) * air_n
    avail_draw = M - total_air
    if avail_draw < n_strokes * 2:
        air_n = max(1, (M - n_strokes * 2) // max(1, n_strokes - 1)) if n_strokes > 1 else 0
        total_air = (n_strokes - 1) * air_n
        avail_draw = M - total_air

    # Allocate ALL `avail_draw` points across strokes proportionally by arc length -> ZERO dead-tail padding!
    lens = []
    for arr, _ in valid_strokes:
        d = np.diff(arr[:, :2], axis=0)
        lens.append(max(0.06, float(np.sum(np.hypot(d[:, 0], d[:, 1])))))
    len_arr = np.array(lens, dtype=np.float64)

    min_per = 2 if avail_draw < n_strokes * 3 else 3
    extra = max(0, avail_draw - n_strokes * min_per)
    probs = len_arr / max(1e-6, float(np.sum(len_arr)))
    raw_extra = probs * extra
    counts = np.full(n_strokes, min_per, dtype=np.int32) + np.floor(raw_extra).astype(np.int32)
    rem = avail_draw - int(np.sum(counts))
    if rem > 0:
        order = np.argsort(-(raw_extra - np.floor(raw_extra)))
        for idx in order[:rem]:
            counts[idx] += 1
    elif rem < 0:
        order = np.argsort(-counts)
        for idx in order[: -rem]:
            if counts[idx] > 2:
                counts[idx] -= 1

    seq: list[list[float]] = []
    for s_idx, (arr, _pstate) in enumerate(valid_strokes):
        if s_idx > 0 and air_n > 0 and seq:
            p0 = np.array(seq[-1][:2], dtype=np.float32)
            p1 = arr[0, :2]
            for a_i in range(1, air_n + 1):
                u = a_i / float(air_n + 1)
                u_s = u * u * (3.0 - 2.0 * u)
                ax = float(p0[0] + (p1[0] - p0[0]) * u_s)
                ay = float(p0[1] + (p1[1] - p0[1]) * u_s)
                az = float(cfg.air_z_depth * (0.68 + 0.32 * math.sin(math.pi * u)))
                adt = min(1.0, (22.0 / max(1, air_n)) / cfg.max_dt_ms)
                seq.append([ax, ay, az, adt])

        res = _curvature_adaptive_resample(arr, int(counts[s_idx]))
        for k in range(len(res)):
            dt_norm = float(np.clip(res[k, 3] / cfg.max_dt_ms, 0.0, 1.0))
            seq.append([float(res[k, 0]), float(res[k, 1]), float(res[k, 2]), dt_norm])

    seq_arr = np.array(seq[:M], dtype=np.float32)
    n_act = len(seq_arr)
    out[:n_act] = seq_arr
    if n_act < M:
        out[n_act:] = seq_arr[-1]
        out[n_act:, 3] = 0.0
    return (cx, cy), out


def decode_center_pen3d_to_strokes(
    pen3d: np.ndarray,
    center_norm: tuple[float, float],
    canvas_width: float,
    canvas_height: float,
    cfg: Pen3DConfig | None = None,
    *,
    start_time_ms: float = 0.0,
    ref_max_width_px: float = 8.0,
) -> tuple[list[dict[str, Any]], float]:
    """Decode `(M, 4)` center-relative `arcsinh` pen-tip predictions back into clean ordered global pixel strokes!"""
    cfg = cfg or Pen3DConfig()
    arr = np.asarray(pen3d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4 or len(arr) < 2:
        return [], start_time_ms

    cx, cy = float(center_norm[0]), float(center_norm[1])
    tau = float(cfg.arcsinh_tau)
    W = float(canvas_width)
    H = float(canvas_height)

    strokes: list[dict[str, Any]] = []
    cur_pts: list[list[float]] = []
    cur_widths: list[float] = []
    cur_state = "down"
    t_ms = float(start_time_ms)

    def _flush() -> None:
        nonlocal cur_pts, cur_widths, cur_state
        if len(cur_pts) >= 2:
            if len(cur_pts) >= 4:
                sm = [cur_pts[0]]
                for k in range(1, len(cur_pts) - 1):
                    sx = 0.18 * cur_pts[k - 1][0] + 0.64 * cur_pts[k][0] + 0.18 * cur_pts[k + 1][0]
                    sy = 0.18 * cur_pts[k - 1][1] + 0.64 * cur_pts[k][1] + 0.18 * cur_pts[k + 1][1]
                    sm.append([round(sx, 2), round(sy, 2), cur_pts[k][2], cur_pts[k][3]])
                sm.append(cur_pts[-1])
                cur_pts = sm
            mean_w = float(np.mean(cur_widths)) if cur_widths else 2.2
            strokes.append({
                "pen_state": cur_state,
                "base_width_px": round(max(0.8, mean_w), 2),
                "start_time_ms": round(cur_pts[0][3], 1),
                "end_time_ms": round(cur_pts[-1][3], 1),
                "points_px": cur_pts,
            })
        cur_pts = []
        cur_widths = []

    for i in range(len(arr)):
        ux = float(np.clip(arr[i, 0], -3.2, 3.2))
        uy = float(np.clip(arr[i, 1], -3.2, 3.2))
        z = float(arr[i, 2])
        dt_norm = float(arr[i, 3])
        dt_ms = max(1.0, float(np.clip(dt_norm, 0.0, 1.5)) * cfg.max_dt_ms)
        if i > 0:
            t_ms += dt_ms

        if z < cfg.ligature_threshold:
            _flush()
            continue

        state = "down" if z > cfg.pen_down_threshold else "ligature"
        if cur_pts and state != cur_state:
            _flush()
        cur_state = state

        xn = float(np.clip(cx + tau * math.sinh(ux), 0.0, 1.0))
        yn = float(np.clip(cy + tau * math.sinh(uy), 0.0, 1.0))
        px = xn * W
        py = yn * H

        if state == "ligature":
            width_px = 0.9
            pressure = 0.25
        else:
            w_frac = float(np.clip((z - 0.18) / 0.82, 0.08, 1.0))
            width_px = max(0.9, w_frac * ref_max_width_px)
            pressure = float(np.clip(0.30 + 0.70 * w_frac, 0.20, 1.0))

        cur_widths.append(width_px)
        cur_pts.append([round(px, 2), round(py, 2), round(pressure, 3), round(t_ms, 1)])

    _flush()
    return strokes, t_ms
