"""Pure-Python SVG path/shape parser + authentic hand-sketched rough vector & exam/annotation primitive generators.

Upgraded for natural human pen ergonomics:
- Teacher checkmarks: smooth curved dip + accelerating sweeping arc with tapered tail flick
- Hand-drawn circles/ellipses: organic asymmetric lopsided loop with natural wrist tilt and slight trailing tail
- Double underlines: brisk slightly upward-sloping sweeps, second stroke shorter and offset right
- Hand-sketched SVG shapes: organic corner imperfection, natural wrist bowing, non-CAD circles
"""
from __future__ import annotations

import math
import random
import re
from typing import Any
import xml.etree.ElementTree as ET

PRIMITIVE_CATALOG: dict[str, str] = {
    "checkmark": "批改打勾（流体弧度 + 利落收锋甩尾）",
    "half_check": "批改半对勾（勾上加一斜撇）",
    "cross": "批改打叉（两笔自然交叉弧线）",
    "circle": "手绘圈选（自然略倾斜微变形非对称圈）",
    "ellipse": "手绘椭圆圈选",
    "rect": "手绘方框（四角微过冲与自然倾斜）",
    "underline": "手绘下划线",
    "double_underline": "手绘双下划线（略上扬、下笔短移）",
    "wavy_line": "手绘波浪线",
    "arrow": "手绘直线箭头（先画微弧杆、再画不对称双翼）",
    "curved_arrow": "手绘弯曲弧线箭头",
    "brace": "手绘大括号（左/右）",
    "bracket": "手绘方括号",
    "strikethrough": "手绘横线/斜线划掉（改错）",
    "scribble": "手绘乱线涂改（Z字涂黑划掉）",
    "highlighter": "荧光笔宽涂抹高亮",
    "dashed_line": "手绘几何辅助虚线（直尺微抖）",
    "right_angle": "几何直角符号 ┐",
    "angle_arc": "几何角弧标记",
    "star": "手绘五角星标记",
    "polyline": "任意多段折线/平滑手绘连线",
}


def _cubic_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], steps: int = 18) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _quad_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], steps: int = 16) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
        y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def _organic_loop_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rng: random.Random,
    *,
    turns: float = 1.07,
    tilt_deg: float | None = None,
    wobble: float = 0.065,
) -> list[tuple[float, float]]:
    """Generate a genuinely human-drawn slightly lopsided, tilted hand loop (never a CAD ellipse!)."""
    tilt = math.radians(tilt_deg if tilt_deg is not None else rng.uniform(-5.5, 3.0))
    ct, st = math.cos(tilt), math.sin(tilt)
    start_deg = rng.uniform(-145.0, -95.0)
    # Counter-clockwise is the dominant human pen motion for circling choices
    direction = -1.0
    steps = max(30, int(38 * turns))
    ph1, ph2, ph3 = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    a1 = wobble * rng.uniform(0.7, 1.2)
    a2 = wobble * 0.55 * rng.uniform(0.6, 1.2)
    a3 = wobble * 0.30 * rng.uniform(0.5, 1.2)
    # Subtle drift of circle center between start and end so closure doesn't look stamped
    end_dx = rx * rng.uniform(-0.08, 0.09)
    end_dy = ry * rng.uniform(-0.10, 0.08)

    pts: list[tuple[float, float]] = []
    for k in range(steps + 1):
        frac = k / steps
        ang = math.radians(start_deg + direction * 360.0 * turns * frac)
        r_mod = (
            1.0
            + a1 * math.sin(ang + ph1)
            + a2 * math.cos(2.0 * ang + ph2)
            + a3 * math.sin(3.0 * ang + ph3)
            + 0.035 * (frac - 0.5)
        )
        lx = rx * r_mod * math.cos(ang)
        ly = ry * r_mod * math.sin(ang)
        # Rotate by wrist tilt + slow drift
        gx = cx + lx * ct - ly * st + end_dx * frac
        gy = cy + lx * st + ly * ct + end_dy * frac
        pts.append((gx, gy))
    return pts


def _svg_arc_to_points(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    p1: tuple[float, float],
    steps: int = 20,
) -> list[tuple[float, float]]:
    x1, y1 = p0
    x2, y2 = p1
    if math.hypot(x2 - x1, y2 - y1) < 1e-6 or rx == 0 or ry == 0:
        return [p1]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(x_rot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) * 0.5, (y1 - y2) * 0.5
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p**2) / (rx**2) + (y1p**2) / (ry**2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2)
    den = rx**2 * y1p**2 + ry**2 * x1p**2
    coef = math.sqrt(num / max(den, 1e-12))
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5

    def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))
        ang = math.acos(max(-1.0, min(1.0, dot / mag)))
        return -ang if (ux * vy - uy * vx) < 0 else ang

    vx1, vy1 = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx2, vy2 = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _angle(1.0, 0.0, vx1, vy1)
    dtheta = _angle(vx1, vy1, vx2, vy2)
    if sweep == 0 and dtheta > 0:
        dtheta -= 2 * math.pi
    elif sweep == 1 and dtheta < 0:
        dtheta += 2 * math.pi

    n_steps = min(64, max(steps, int(abs(dtheta) / (math.pi / 12) * 2)))
    pts: list[tuple[float, float]] = []
    for i in range(1, n_steps + 1):
        ang = theta1 + dtheta * (i / n_steps)
        ca, sa = math.cos(ang), math.sin(ang)
        pts.append((cos_p * (rx * ca) - sin_p * (ry * sa) + cx, sin_p * (rx * ca) + cos_p * (ry * sa) + cy))
    return pts


_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def parse_svg_path_d(d: str) -> list[list[tuple[float, float]]]:
    tokens = _PATH_TOKEN_RE.findall(d or "")
    strokes: list[list[tuple[float, float]]] = []
    cur_stroke: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    i = 0
    cmd = ""

    def next_f() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    def is_num(idx: int) -> bool:
        return idx < len(tokens) and not tokens[idx][0].isalpha()

    while i < len(tokens):
        if tokens[i][0].isalpha():
            cmd = tokens[i]
            i += 1
        elif cmd == "M":
            cmd = "L"
        elif cmd == "m":
            cmd = "l"

        if cmd in ("M", "m"):
            if len(cur_stroke) >= 2:
                strokes.append(cur_stroke)
            x, y = next_f(), next_f()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            cur_stroke = [(cx, cy)]
            last_ctrl = None
            last_cmd = cmd
            while is_num(i):
                x, y = next_f(), next_f()
                if cmd == "m":
                    x += cx
                    y += cy
                cx, cy = x, y
                cur_stroke.append((cx, cy))
        elif cmd in ("L", "l"):
            while is_num(i):
                x, y = next_f(), next_f()
                if cmd == "l":
                    x += cx
                    y += cy
                cx, cy = x, y
                cur_stroke.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            while is_num(i):
                x = next_f()
                cx = cx + x if cmd == "h" else x
                cur_stroke.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            while is_num(i):
                y = next_f()
                cy = cy + y if cmd == "v" else y
                cur_stroke.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("C", "c"):
            while is_num(i):
                x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
                if cmd == "c":
                    x1, y1 = cx + x1, cy + y1
                    x2, y2 = cx + x2, cy + y2
                    x, y = cx + x, cy + y
                cur_stroke.extend(_cubic_bezier((cx, cy), (x1, y1), (x2, y2), (x, y)))
                last_ctrl = (x2, y2)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("S", "s"):
            while is_num(i):
                x2, y2, x, y = next_f(), next_f(), next_f(), next_f()
                if cmd == "s":
                    x2, y2 = cx + x2, cy + y2
                    x, y = cx + x, cy + y
                if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                cur_stroke.extend(_cubic_bezier((cx, cy), (x1, y1), (x2, y2), (x, y)))
                last_ctrl = (x2, y2)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            while is_num(i):
                x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
                if cmd == "q":
                    x1, y1 = cx + x1, cy + y1
                    x, y = cx + x, cy + y
                cur_stroke.extend(_quad_bezier((cx, cy), (x1, y1), (x, y)))
                last_ctrl = (x1, y1)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("T", "t"):
            while is_num(i):
                x, y = next_f(), next_f()
                if cmd == "t":
                    x, y = cx + x, cy + y
                if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                cur_stroke.extend(_quad_bezier((cx, cy), (x1, y1), (x, y)))
                last_ctrl = (x1, y1)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("A", "a"):
            while is_num(i):
                rx, ry, rot = next_f(), next_f(), next_f()
                large_arc, sweep = int(next_f()), int(next_f())
                x, y = next_f(), next_f()
                if cmd == "a":
                    x, y = cx + x, cy + y
                cur_stroke.extend(_svg_arc_to_points((cx, cy), rx, ry, rot, large_arc, sweep, (x, y)))
                cx, cy = x, y
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Z", "z"):
            if cur_stroke and math.hypot(cx - sx, cy - sy) > 1e-4:
                cur_stroke.append((sx, sy))
            cx, cy = sx, sy
            if len(cur_stroke) >= 2:
                strokes.append(cur_stroke)
            cur_stroke = []
            last_ctrl = None
            last_cmd = cmd
        else:
            break

    if len(cur_stroke) >= 2:
        strokes.append(cur_stroke)
    return strokes


def _parse_points_attr(raw: str) -> list[tuple[float, float]]:
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", raw or "")]
    return [(nums[j], nums[j + 1]) for j in range(0, len(nums) - 1, 2)]


def _apply_svg_transform(pts: list[tuple[float, float]], transform: str) -> list[tuple[float, float]]:
    if not transform:
        return pts
    out = list(pts)
    for m in re.finditer(r"(translate|scale|rotate)\s*\(([^)]+)\)", transform):
        kind = m.group(1)
        vals = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", m.group(2))]
        if kind == "translate" and vals:
            tx, ty = vals[0], (vals[1] if len(vals) > 1 else 0.0)
            out = [(x + tx, y + ty) for x, y in out]
        elif kind == "scale" and vals:
            sx, sy = vals[0], (vals[1] if len(vals) > 1 else vals[0])
            out = [(x * sx, y * sy) for x, y in out]
        elif kind == "rotate" and vals:
            ang = math.radians(vals[0])
            cx, cy = (vals[1] if len(vals) > 2 else 0.0), (vals[2] if len(vals) > 2 else 0.0)
            ca, sa = math.cos(ang), math.sin(ang)
            out = [(cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca) for x, y in out]
    return out


def parse_svg_to_strokes(
    svg_text: str,
    bbox_px: tuple[float, float, float, float],
    rng: random.Random | None = None,
    messiness: float = 1.0,
) -> list[list[tuple[float, float]]]:
    """Parse an SVG snippet (or bare path `d`) and convert shapes into hand-sketched polylines inside `bbox_px`."""
    cleaned = (svg_text or "").strip()
    if not cleaned:
        return []
    r = rng or random.Random(42)
    m = max(0.0, min(2.2, float(messiness)))
    raw_strokes: list[list[tuple[float, float]]] = []
    viewbox: tuple[float, float, float, float] | None = None

    if not cleaned.startswith("<"):
        raw_strokes = parse_svg_path_d(cleaned)
    else:
        xml_str = cleaned if "<svg" in cleaned.lower() else f"<svg>{cleaned}</svg>"
        root = ET.fromstring(xml_str)
        vb_str = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if vb_str:
            vb_vals = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)", vb_str)]
            if len(vb_vals) == 4 and vb_vals[2] > 0 and vb_vals[3] > 0:
                viewbox = (vb_vals[0], vb_vals[1], vb_vals[2], vb_vals[3])

        def walk(elem: ET.Element, inherited_tf: str) -> None:
            tag = elem.tag.split("}")[-1].lower()
            tf = (inherited_tf + " " + elem.attrib.get("transform", "")).strip()
            local_strokes: list[list[tuple[float, float]]] = []
            if tag == "path":
                local_strokes.extend(parse_svg_path_d(elem.attrib.get("d", "")))
            elif tag == "line":
                x1, y1 = float(elem.attrib.get("x1", 0)), float(elem.attrib.get("y1", 0))
                x2, y2 = float(elem.attrib.get("x2", 0)), float(elem.attrib.get("y2", 0))
                local_strokes.append([(x1, y1), (x2, y2)])
            elif tag == "rect":
                x, y = float(elem.attrib.get("x", 0)), float(elem.attrib.get("y", 0))
                w, h = float(elem.attrib.get("width", 0)), float(elem.attrib.get("height", 0))
                if w > 0 and h > 0:
                    j = min(w, h) * 0.055 * m
                    dx_s = r.uniform(-w * 0.035, w * 0.035) * m
                    dy_s = r.uniform(-h * 0.09, h * 0.09) * m
                    tilt = math.radians(r.uniform(-3.0, 3.0) * m)
                    ct, st_a = math.cos(tilt), math.sin(tilt)
                    rcx, rcy = x + w * 0.5, y + h * 0.5

                    def _rot_j(px: float, py: float) -> tuple[float, float]:
                        lx, ly = px - rcx + r.uniform(-j, j), py - rcy + r.uniform(-j, j)
                        return (rcx + dx_s + lx * ct - ly * st_a, rcy + dy_s + lx * st_a + ly * ct)

                    p_tl, p_tr, p_br, p_bl = _rot_j(x, y), _rot_j(x + w, y), _rot_j(x + w, y + h), _rot_j(x, y + h)
                    local_strokes.extend([[p_tl, p_tr], [p_tr, p_br], [p_br, p_bl], [p_bl, p_tl]])
            elif tag == "circle":
                cx, cy, rad = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0)), float(elem.attrib.get("r", 0))
                if rad > 0:
                    cx += r.uniform(-rad * 0.07, rad * 0.07) * m
                    cy += r.uniform(-rad * 0.11, rad * 0.11) * m
                    rx = rad * (1.0 + r.uniform(-0.07, 0.08) * m)
                    ry = rad * (1.0 + r.uniform(-0.08, 0.06) * m)
                    local_strokes.append(_organic_loop_points(cx, cy, rx, ry, r, turns=r.uniform(1.03, 1.11), wobble=0.07 * max(0.25, m)))
            elif tag == "ellipse":
                cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
                rx, ry = float(elem.attrib.get("rx", 0)), float(elem.attrib.get("ry", 0))
                if rx > 0 and ry > 0:
                    local_strokes.append(_organic_loop_points(cx, cy, rx, ry, r, turns=r.uniform(1.03, 1.11), wobble=0.07 * max(0.25, m)))
            elif tag == "polyline":
                pts = _parse_points_attr(elem.attrib.get("points", ""))
                if len(pts) >= 2:
                    local_strokes.append(pts)
            elif tag == "polygon":
                pts = _parse_points_attr(elem.attrib.get("points", ""))
                if len(pts) >= 3:
                    xs_p, ys_p = [pt[0] for pt in pts], [pt[1] for pt in pts]
                    span = max(8.0, min(max(xs_p) - min(xs_p), max(ys_p) - min(ys_p)))
                    j = span * 0.055 * m
                    dx_s = r.uniform(-span * 0.05, span * 0.05) * m
                    dy_s = r.uniform(-span * 0.09, span * 0.09) * m
                    jpts = [(pt[0] + dx_s + r.uniform(-j, j), pt[1] + dy_s + r.uniform(-j, j)) for pt in pts]
                    for k in range(len(jpts)):
                        local_strokes.append([jpts[k], jpts[(k + 1) % len(jpts)]])

            for st in local_strokes:
                raw_strokes.append(_apply_svg_transform(st, tf))
            for child in elem:
                walk(child, tf)

        walk(root, "")

    if not raw_strokes:
        return []

    all_pts = [p for st in raw_strokes for p in st]
    if viewbox is not None:
        vx, vy, vw, vh = viewbox
    else:
        xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
        vx, vy = min(xs), min(ys)
        vw, vh = max(1e-3, max(xs) - vx), max(1e-3, max(ys) - vy)

    bx1, by1, bx2, by2 = bbox_px
    bw, bh = max(8.0, bx2 - bx1), max(8.0, by2 - by1)
    scale = min(bw / vw, bh / vh)
    ox = bx1 + (bw - vw * scale) * 0.5
    oy = by1 + (bh - vh * scale) * 0.5

    return [[(ox + (x - vx) * scale, oy + (y - vy) * scale) for x, y in st] for st in raw_strokes]


def generate_primitive_strokes(
    primitive: str,
    *,
    bbox_px: tuple[float, float, float, float],
    points_px: list[tuple[float, float]] | None = None,
    params: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> list[list[tuple[float, float]]]:
    """Generate authentic fluid human-drawn stroke-order polylines for exam/grading/diagram primitives."""
    p = params or {}
    r = rng or random.Random(42)
    x1, y1, x2, y2 = bbox_px
    w, h = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    pts_in = points_px or []
    kind = (primitive or "checkmark").strip().lower()

    if kind == "checkmark":
        # Fluid teacher checkmark: short curved press-down leg -> rounded valley -> accelerating swooping flick up-right!
        tail = float(p.get("tail_scale", 1.05))
        p0 = (x1 + w * (0.06 + r.uniform(-0.02, 0.03)), y1 + h * (0.50 + r.uniform(-0.04, 0.04)))
        c1 = (x1 + w * 0.17, y1 + h * (0.64 + r.uniform(-0.03, 0.03)))
        vtx = (x1 + w * (0.31 + r.uniform(-0.03, 0.03)), y1 + h * (0.86 + r.uniform(-0.03, 0.03)))
        # Subtle swooping upward arc (slightly convex downward early, accelerating gracefully upward-right)
        c2 = (x1 + w * 0.52, y1 + h * (0.58 + r.uniform(-0.04, 0.04)))
        c3 = (x1 + w * 0.78, y1 + h * (0.28 + r.uniform(-0.04, 0.04)))
        p_end = (x1 + w * min(1.22, 1.02 * tail + r.uniform(-0.04, 0.05)), y1 + h * (0.08 + r.uniform(-0.04, 0.04)))
        leg1 = [p0] + _quad_bezier(p0, c1, vtx, steps=10)
        leg2 = _cubic_bezier(vtx, c2, c3, p_end, steps=18)
        return [leg1 + leg2]

    if kind == "half_check":
        tick = generate_primitive_strokes("checkmark", bbox_px=bbox_px, params=p, rng=r)[0]
        slash = [
            (x1 + w * 0.56, y1 + h * 0.25),
            (x1 + w * 0.67, y1 + h * 0.43),
            (x1 + w * 0.80, y1 + h * 0.62),
        ]
        return [tick, slash]

    if kind == "cross":
        # Brisk slightly curved teacher cross
        a0 = (x1 + w * (0.14 + r.uniform(-0.04, 0.04)), y1 + h * (0.16 + r.uniform(-0.04, 0.04)))
        a2 = (x2 - w * (0.10 + r.uniform(-0.04, 0.04)), y2 - h * (0.12 + r.uniform(-0.04, 0.04)))
        ac = ((a0[0] + a2[0]) * 0.5 - w * r.uniform(0.02, 0.06), (a0[1] + a2[1]) * 0.5 + h * r.uniform(-0.03, 0.04))
        b0 = (x2 - w * (0.12 + r.uniform(-0.04, 0.04)), y1 + h * (0.12 + r.uniform(-0.04, 0.04)))
        b2 = (x1 + w * (0.12 + r.uniform(-0.04, 0.04)), y2 - h * (0.10 + r.uniform(-0.04, 0.04)))
        bc = ((b0[0] + b2[0]) * 0.5 + w * r.uniform(-0.04, 0.04), (b0[1] + b2[1]) * 0.5 + h * r.uniform(-0.04, 0.04))
        return [[a0] + _quad_bezier(a0, ac, a2, steps=14), [b0] + _quad_bezier(b0, bc, b2, steps=14)]

    if kind in ("circle", "ellipse"):
        rx = (min(w, h) * 0.47) if kind == "circle" else (w * 0.49)
        ry = (min(w, h) * 0.47) if kind == "circle" else (h * 0.49)
        turns = float(p.get("turns", r.uniform(1.05, 1.13)))
        wobble = float(p.get("wobble", 0.07))
        return [_organic_loop_points(cx, cy, rx, ry, r, turns=turns, wobble=wobble)]

    if kind in ("rect", "box"):
        ov = float(p.get("overshoot", 0.04))
        j = min(w, h) * 0.025
        tl = (x1 + r.uniform(-j, j), y1 + r.uniform(-j, j))
        tr = (x2 + r.uniform(-j, j), y1 + r.uniform(-j, j))
        br = (x2 + r.uniform(-j, j), y2 + r.uniform(-j, j))
        bl = (x1 + r.uniform(-j, j), y2 + r.uniform(-j, j))
        return [
            [(tl[0] - w * ov, tl[1]), (tr[0] + w * ov, tr[1])],
            [(tr[0], tr[1] - h * ov), (br[0], br[1] + h * ov)],
            [(br[0] + w * ov, br[1]), (bl[0] - w * ov, bl[1])],
            [(bl[0], bl[1] + h * ov), (tl[0], tl[1] - h * ov)],
        ]

    if kind == "underline":
        y_line = y2 - h * 0.15 if h > 8 else cy
        start = pts_in[0] if len(pts_in) >= 2 else (x1, y_line + r.uniform(0.5, 2.5))
        end = pts_in[-1] if len(pts_in) >= 2 else (x2, y_line - r.uniform(1.0, 3.5))
        ctrl = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5 + r.uniform(-2.5, 2.5))
        return [[start] + _quad_bezier(start, ctrl, end, steps=16)]

    if kind == "double_underline":
        # Authentic teacher double underline: brisk upward-sloping sweeps, second stroke slightly shorter & shifted right!
        gap = float(p.get("gap_px", max(5.5, h * 0.34)))
        s1_start = (x1, y1 + h * 0.42 + r.uniform(0, 2.0))
        s1_end = (x2, y1 + h * 0.25 + r.uniform(-2.0, 1.0))
        s1_ctrl = ((s1_start[0] + s1_end[0]) * 0.5, (s1_start[1] + s1_end[1]) * 0.5 - r.uniform(0.5, 2.5))
        s1 = [s1_start] + _quad_bezier(s1_start, s1_ctrl, s1_end, steps=16)

        s2_start = (x1 + w * r.uniform(0.08, 0.16), s1_start[1] + gap)
        s2_end = (x2 - w * r.uniform(0.02, 0.08), s1_end[1] + gap * r.uniform(0.82, 1.05))
        s2_ctrl = ((s2_start[0] + s2_end[0]) * 0.5, (s2_start[1] + s2_end[1]) * 0.5 - r.uniform(0.5, 2.5))
        s2 = [s2_start] + _quad_bezier(s2_start, s2_ctrl, s2_end, steps=14)
        return [s1, s2]

    if kind == "wavy_line":
        start = pts_in[0] if len(pts_in) >= 2 else (x1, cy)
        end = pts_in[-1] if len(pts_in) >= 2 else (x2, cy)
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = max(12.0, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        amp = float(p.get("amplitude_px", max(3.0, min(h * 0.34, 6.8))))
        wavelength = float(p.get("wavelength_px", max(14.0, amp * 3.8)))
        steps = max(26, int(length / 4.0))
        pts = []
        for k in range(steps + 1):
            t = k / steps
            wave = math.sin(t * length / wavelength * 2.0 * math.pi) * amp * (0.88 + 0.24 * math.sin(t * 5.0))
            pts.append((start[0] + dx * t + nx * wave, start[1] + dy * t + ny * wave))
        return [pts]

    if kind in ("arrow", "curved_arrow"):
        if len(pts_in) >= 2:
            p0, p1 = pts_in[0], pts_in[-1]
            ctrl = pts_in[1] if len(pts_in) >= 3 else None
        else:
            p0, p1 = (x1 + w * 0.08, cy), (x2 - w * 0.08, cy)
            ctrl = None
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = max(12.0, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        if kind == "curved_arrow" or ctrl is not None:
            if ctrl is None:
                bend = float(p.get("bend", 0.24))
                ctrl = ((p0[0] + p1[0]) * 0.5 + nx * length * bend, (p0[1] + p1[1]) * 0.5 + ny * length * bend)
            shaft = [p0] + _quad_bezier(p0, ctrl, p1, steps=20)
            tdx, tdy = p1[0] - shaft[-2][0], p1[1] - shaft[-2][1]
        else:
            # Subtle wrist curve even on straight arrows
            mid_ctrl = ((p0[0] + p1[0]) * 0.5 + nx * r.uniform(-2.0, 2.0), (p0[1] + p1[1]) * 0.5 + ny * r.uniform(-2.0, 2.0))
            shaft = [p0] + _quad_bezier(p0, mid_ctrl, p1, steps=16)
            tdx, tdy = dx, dy
        ang = math.atan2(tdy, tdx)
        head_len = float(p.get("head_len_px", max(10.0, min(24.0, length * 0.20))))
        spread_l = math.radians(float(p.get("head_angle_deg", 26.0)) + r.uniform(-4.0, 4.0))
        spread_r = math.radians(float(p.get("head_angle_deg", 26.0)) + r.uniform(-4.0, 4.0))
        len_l = head_len * r.uniform(0.90, 1.12)
        len_r = head_len * r.uniform(0.88, 1.10)
        left_wing = (p1[0] - len_l * math.cos(ang - spread_l), p1[1] - len_l * math.sin(ang - spread_l))
        right_wing = (p1[0] - len_r * math.cos(ang + spread_r), p1[1] - len_r * math.sin(ang + spread_r))
        return [shaft, [left_wing, p1, right_wing]]

    if kind == "dashed_line":
        path = pts_in if len(pts_in) >= 2 else [(x1, cy), (x2, cy)]
        dash_px = float(p.get("dash_px", 12.0))
        gap_px = float(p.get("gap_px", 8.0))
        dashes: list[list[tuple[float, float]]] = []
        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg_len < 2.0:
                continue
            pos = 0.0
            while pos < seg_len:
                d_len = dash_px * r.uniform(0.84, 1.16)
                end_pos = min(seg_len, pos + d_len)
                t0, t1 = pos / seg_len, end_pos / seg_len
                dashes.append([
                    (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                    (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1),
                ])
                pos = end_pos + gap_px * r.uniform(0.82, 1.18)
        return dashes

    if kind == "strikethrough":
        count = int(p.get("lines", 2))
        strokes = []
        for k in range(max(1, count)):
            dy_off = (k - (count - 1) * 0.5) * max(4.0, h * 0.22)
            strokes.append([
                (x1 - w * 0.03, cy + dy_off + r.uniform(-2, 2)),
                (x2 + w * 0.03, cy + dy_off + r.uniform(-3, 2)),
            ])
        return strokes

    if kind == "scribble":
        # Authentic rapid human mistake cross-out: slanted tight overlapping zigzag + horizontal slash through center
        cycles = int(p.get("cycles", max(5, int(w / max(10.0, h * 0.40)))))
        pts: list[tuple[float, float]] = []
        for k in range(cycles * 2 + 1):
            frac = k / (cycles * 2)
            # Slight italic slant in cross-out loops
            tx = x1 + w * frac + (h * 0.14 if k % 2 == 0 else -h * 0.14) + r.uniform(-3.0, 3.0)
            ty = (y1 + h * r.uniform(0.18, 0.38)) if (k % 2 == 0) else (y2 - h * r.uniform(0.16, 0.36))
            pts.append((tx, ty))
        slash = [
            (x1 - w * 0.05, cy + r.uniform(-2.0, 3.0)),
            ((x1 + x2) * 0.5, cy + r.uniform(-3.0, 2.0)),
            (x2 + w * 0.06, cy + r.uniform(-3.0, 2.0)),
        ]
        return [pts, slash]

    if kind == "highlighter":
        start = pts_in[0] if len(pts_in) >= 2 else (x1, cy)
        end = pts_in[-1] if len(pts_in) >= 2 else (x2, cy)
        mid = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5 + r.uniform(-1.5, 1.5))
        return [[start, mid, end]]

    if kind == "brace":
        side = str(p.get("side", "left")).lower()
        if side == "right":
            return [[
                (x1 + w * 0.15, y1), (x1 + w * 0.58, y1 + h * 0.08), (x1 + w * 0.52, y1 + h * 0.42),
                (x2 - w * 0.08, cy), (x1 + w * 0.52, y1 + h * 0.58), (x1 + w * 0.58, y2 - h * 0.08), (x1 + w * 0.15, y2),
            ]]
        return [[
            (x2 - w * 0.15, y1), (x1 + w * 0.42, y1 + h * 0.08), (x1 + w * 0.48, y1 + h * 0.42),
            (x1 + w * 0.08, cy), (x1 + w * 0.48, y1 + h * 0.58), (x1 + w * 0.42, y2 - h * 0.08), (x2 - w * 0.15, y2),
        ]]

    if kind == "bracket":
        side = str(p.get("side", "both")).lower()
        left_b = [(x1 + w * 0.28, y1), (x1 + w * 0.06, y1), (x1 + w * 0.06, y2), (x1 + w * 0.28, y2)]
        right_b = [(x2 - w * 0.28, y1), (x2 - w * 0.06, y1), (x2 - w * 0.06, y2), (x2 - w * 0.28, y2)]
        if side == "left":
            return [left_b]
        if side == "right":
            return [right_b]
        return [left_b, right_b]

    if kind == "right_angle":
        if len(pts_in) >= 3:
            v, a, b = pts_in[0], pts_in[1], pts_in[2]
            sz = float(p.get("size_px", 14.0))
            da = math.hypot(a[0] - v[0], a[1] - v[1]) or 1.0
            db = math.hypot(b[0] - v[0], b[1] - v[1]) or 1.0
            ua = ((a[0] - v[0]) / da * sz, (a[1] - v[1]) / da * sz)
            ub = ((b[0] - v[0]) / db * sz, (b[1] - v[1]) / db * sz)
            return [[(v[0] + ua[0], v[1] + ua[1]), (v[0] + ua[0] + ub[0], v[1] + ua[1] + ub[1]), (v[0] + ub[0], v[1] + ub[1])]]
        return [[(x1, y1), (x2, y1), (x2, y2)]]

    if kind == "angle_arc":
        start_deg = float(p.get("start_deg", -50.0))
        end_deg = float(p.get("end_deg", 10.0))
        rad = min(w, h) * 0.45
        steps = 16
        return [[
            (cx + rad * math.cos(math.radians(start_deg + (end_deg - start_deg) * k / steps)),
             cy + rad * math.sin(math.radians(start_deg + (end_deg - start_deg) * k / steps)))
            for k in range(steps + 1)
        ]]

    if kind == "star":
        rad = min(w, h) * 0.45
        order = [0, 2, 4, 1, 3, 0]
        tilt = r.uniform(-9.0, 6.0)
        pts = []
        for idx in order:
            ang = math.radians(-90 + tilt + idx * 72.0 + r.uniform(-3.0, 3.0))
            r_loc = rad * r.uniform(0.90, 1.08)
            pts.append((cx + r_loc * math.cos(ang), cy + r_loc * math.sin(ang)))
        return [pts]

    if kind == "polyline" and len(pts_in) >= 2:
        return [list(pts_in)]

    return [[(x1, y1), (x2, y2)]]
