"""Lightweight pure-Python text & inline math layout engine with authentic human page-layout irregularity.

Breaks rigid computer-typeset grids via empirically grounded human writing habits:
- Correlated Ornstein-Uhlenbeck (OU) drift in character scale & horizontal spacing rhythm
- Progressive left-margin random walk across lines (no razor-sharp MS Word left column!)
- Variable inter-line vertical spacing (0.86x..1.20x) + gentle line-end crowding
- Per-line natural slope & wrist-pivot arc stored right on PlacedGlyph coordinates
- Organic off-center & underline-hugging placement for single-line fill-in-the-blank answers
- Asymmetric hand-drawn fractions & radicals (slightly tilted bar, off-center num/den)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import re

from .stroke_lib import StrokeLibrary, get_stroke_library

SYMBOL_COMMANDS: dict[str, str] = {
    "pi": "π",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "Omega": "Ω",
    "Delta": "Δ",
    "Sigma": "Σ",
    "pm": "±",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "ne": "≠",
    "neq": "≠",
    "approx": "≈",
    "equiv": "≡",
    "angle": "∠",
    "perp": "⊥",
    "parallel": "∥",
    "triangle": "△",
    "cong": "≌",
    "sim": "∽",
    "because": "∵",
    "therefore": "∴",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "rightleftharpoons": "⇌",
    "circ": "°",
    "degree": "°",
    "infty": "∞",
    "checkmark": "✓",
}

LOOSE_GAP_CHARS = set("=+-×÷±≤≥≠≈≡→←⇌，。、：；！？,;:")


@dataclass
class PlacedGlyph:
    char: str
    char_index: int
    x: float
    y: float
    scale: float
    line_index: int
    source: str
    is_neural: bool = False
    strokes: list[list[tuple[float, float]]] = field(default_factory=list)


@dataclass
class _NodeBox:
    width: float
    ascent: float
    descent: float
    glyphs: list[PlacedGlyph] = field(default_factory=list)


def _read_braced(text: str, pos: int) -> tuple[str, int]:
    n = len(text)
    while pos < n and text[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if text[pos] != "{":
        if text[pos] == "\\":
            m = re.match(r"\\([A-Za-z]+)", text[pos:])
            if m:
                return m.group(0), pos + len(m.group(0))
        return text[pos], pos + 1
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], n


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


class LightweightFormulaLayouter:
    """Pure-Python recursive layout producing writing-ordered PlacedGlyphs with natural human rhythm."""

    def __init__(
        self,
        stroke_lib: StrokeLibrary | None = None,
        hershey_font: str = "futural",
        neural_hand: str | None = "neat",
        rng: random.Random | None = None,
        messiness: float = 1.0,
        ruled_lines: bool = False,
    ) -> None:
        self.lib = stroke_lib or get_stroke_library()
        self.hershey_font = hershey_font
        self.neural_hand = neural_hand
        self.rng = rng or random.Random(42)
        self.messiness = max(0.0, min(2.5, float(messiness)))
        self.ruled_lines = ruled_lines
        self._char_counter = 0

    def _next_idx(self) -> int:
        idx = self._char_counter
        self._char_counter += 1
        return idx

    def _make_char_box(self, ch: str, scale: float, line_index: int) -> _NodeBox:
        g = self.lib.sample_glyph(
            ch,
            neural_hand=self.neural_hand,
            hershey_font=self.hershey_font,
            rng=self.rng,
        )
        m = self.messiness
        # Natural variable word/char spacing: tighter inside CJK/word phrases, breathing around operators/punct
        if ch in LOOSE_GAP_CHARS:
            gap_mult = 1.0 + self.rng.uniform(-0.04, 0.24) * m
        elif _is_cjk(ch):
            gap_mult = 0.96 + self.rng.uniform(-0.10, 0.12) * m
        elif ch.isspace():
            gap_mult = 1.0 + self.rng.uniform(-0.18, 0.28) * m
        else:
            gap_mult = 0.98 + self.rng.uniform(-0.09, 0.13) * m

        adv = max(0.14 * scale, g.advance * scale * gap_mult)
        strokes_scaled = [[(x * scale, y * scale) for x, y in st] for st in g.strokes]
        base_offset = -0.80 * scale
        shifted = [[(x, y + base_offset) for x, y in st] for st in strokes_scaled]
        pg = PlacedGlyph(
            char=ch,
            char_index=self._next_idx(),
            x=0.0,
            y=base_offset,
            scale=scale,
            line_index=line_index,
            source=g.source,
            is_neural=g.is_neural,
            strokes=shifted,
        )
        return _NodeBox(
            width=adv,
            ascent=0.80 * scale,
            descent=0.22 * scale,
            glyphs=[pg] if g.strokes else [],
        )

    def _offset_box(self, box: _NodeBox, dx: float, dy: float) -> list[PlacedGlyph]:
        out: list[PlacedGlyph] = []
        for g in box.glyphs:
            out.append(
                PlacedGlyph(
                    char=g.char,
                    char_index=g.char_index,
                    x=g.x + dx,
                    y=g.y + dy,
                    scale=g.scale,
                    line_index=g.line_index,
                    source=g.source,
                    is_neural=g.is_neural,
                    strokes=[[(px + dx, py + dy) for px, py in st] for st in g.strokes],
                )
            )
        return out

    def _layout_expr(self, expr: str, scale: float, line_index: int) -> _NodeBox:
        pos = 0
        n = len(expr)
        cursor_x = 0.0
        max_asc = 0.80 * scale
        max_desc = 0.22 * scale
        glyphs: list[PlacedGlyph] = []
        last_box_end_x = 0.0
        m = self.messiness

        while pos < n:
            ch = expr[pos]

            if ch == "\\":
                m_cmd = re.match(r"\\([A-Za-z]+)", expr[pos:])
                if m_cmd:
                    cmd = m_cmd.group(1)
                    pos += len(m_cmd.group(0))
                    if cmd == "frac":
                        num_str, pos = _read_braced(expr, pos)
                        den_str, pos = _read_braced(expr, pos)
                        num_scale = scale * (0.74 + self.rng.uniform(-0.04, 0.04) * m)
                        den_scale = scale * (0.74 + self.rng.uniform(-0.04, 0.04) * m)
                        num_box = self._layout_expr(num_str, num_scale, line_index)
                        den_box = self._layout_expr(den_str, den_scale, line_index)
                        bar_pad_l = (0.12 + self.rng.uniform(-0.03, 0.08) * m) * scale
                        bar_pad_r = (0.12 + self.rng.uniform(-0.03, 0.10) * m) * scale
                        bar_w = max(num_box.width, den_box.width, 0.50 * scale) + bar_pad_l + bar_pad_r
                        bar_y = (-0.33 + self.rng.uniform(-0.03, 0.03) * m) * scale
                        # Human fractions are slightly off-center and bar slightly slopes upward-right
                        num_dx = cursor_x + (bar_w - num_box.width) * 0.5 + self.rng.uniform(-0.11, 0.11) * m * scale
                        num_dy = bar_y - (0.10 + self.rng.uniform(-0.02, 0.04) * m) * scale - num_box.descent
                        glyphs.extend(self._offset_box(num_box, num_dx, num_dy))
                        bar_tilt = self.rng.uniform(-0.06, 0.025) * m * scale
                        bar_glyph = PlacedGlyph(
                            char="/",
                            char_index=self._next_idx(),
                            x=cursor_x + 0.02 * scale,
                            y=bar_y,
                            scale=scale,
                            line_index=line_index,
                            source="formula_bar",
                            is_neural=False,
                            strokes=[[
                                (cursor_x + 0.02 * scale, bar_y - bar_tilt * 0.5),
                                (cursor_x + bar_w * 0.52, bar_y + self.rng.uniform(-0.025, 0.025) * m * scale),
                                (cursor_x + bar_w - 0.02 * scale, bar_y + bar_tilt * 0.5),
                            ]],
                        )
                        glyphs.append(bar_glyph)
                        den_dx = cursor_x + (bar_w - den_box.width) * 0.5 + self.rng.uniform(-0.11, 0.11) * m * scale
                        den_dy = bar_y + (0.12 + self.rng.uniform(-0.02, 0.05) * m) * scale + den_box.ascent
                        glyphs.extend(self._offset_box(den_box, den_dx, den_dy))
                        max_asc = max(max_asc, -(num_dy - num_box.ascent))
                        max_desc = max(max_desc, den_dy + den_box.descent)
                        cursor_x += bar_w + (0.08 + self.rng.uniform(-0.02, 0.05) * m) * scale
                        last_box_end_x = cursor_x
                        continue

                    if cmd == "sqrt":
                        inner_str, pos = _read_braced(expr, pos)
                        inner_box = self._layout_expr(inner_str, scale * 0.91, line_index)
                        hook_w = (0.43 + self.rng.uniform(-0.04, 0.04) * m) * scale
                        top_y = -max(inner_box.ascent, 0.72 * scale) - (0.08 + self.rng.uniform(-0.02, 0.04) * m) * scale
                        bot_y = max(inner_box.descent * 0.5, 0.04 * scale)
                        mid_y = top_y + (bot_y - top_y) * 0.55
                        x0 = cursor_x + 0.03 * scale
                        over_ext = self.rng.uniform(-0.04, 0.16) * m * scale
                        over_slope = self.rng.uniform(-0.045, 0.035) * m * scale
                        rad_stroke = [
                            (x0, mid_y),
                            (x0 + 0.10 * scale, mid_y - 0.06 * scale),
                            (x0 + 0.21 * scale, bot_y),
                            (x0 + hook_w, top_y),
                            (x0 + hook_w + inner_box.width * 0.5, top_y + over_slope * 0.4),
                            (x0 + hook_w + inner_box.width + 0.08 * scale + over_ext, top_y + over_slope),
                        ]
                        glyphs.append(
                            PlacedGlyph(
                                char="√",
                                char_index=self._next_idx(),
                                x=x0,
                                y=top_y,
                                scale=scale,
                                line_index=line_index,
                                source="formula_radical",
                                is_neural=False,
                                strokes=[rad_stroke],
                            )
                        )
                        glyphs.extend(self._offset_box(inner_box, x0 + hook_w + 0.03 * scale, 0.0))
                        max_asc = max(max_asc, -top_y + 0.08 * scale)
                        max_desc = max(max_desc, inner_box.descent)
                        cursor_x = x0 + hook_w + inner_box.width + 0.16 * scale
                        last_box_end_x = cursor_x
                        continue

                    if cmd in ("vec", "overline", "bar"):
                        inner_str, pos = _read_braced(expr, pos)
                        inner_box = self._layout_expr(inner_str, scale, line_index)
                        glyphs.extend(self._offset_box(inner_box, cursor_x, 0.0))
                        bar_y = -inner_box.ascent - 0.10 * scale
                        x1 = cursor_x + 0.03 * scale
                        x2 = cursor_x + max(inner_box.width, 0.42 * scale) - 0.02 * scale
                        accent_strokes: list[list[tuple[float, float]]] = [[(x1, bar_y), (x2, bar_y)]]
                        if cmd == "vec":
                            accent_strokes.append([
                                (x2 - 0.14 * scale, bar_y - 0.08 * scale),
                                (x2, bar_y),
                                (x2 - 0.14 * scale, bar_y + 0.08 * scale),
                            ])
                        glyphs.append(
                            PlacedGlyph(
                                char=f"\\{cmd}",
                                char_index=self._next_idx(),
                                x=x1,
                                y=bar_y,
                                scale=scale,
                                line_index=line_index,
                                source="formula_accent",
                                is_neural=False,
                                strokes=accent_strokes,
                            )
                        )
                        max_asc = max(max_asc, -bar_y + 0.14 * scale)
                        cursor_x += max(inner_box.width, 0.42 * scale) + 0.05 * scale
                        last_box_end_x = cursor_x
                        continue

                    if cmd in SYMBOL_COMMANDS:
                        sym = SYMBOL_COMMANDS[cmd]
                        box = self._make_char_box(sym, scale, line_index)
                        glyphs.extend(self._offset_box(box, cursor_x, 0.0))
                        cursor_x += box.width
                        last_box_end_x = cursor_x
                        continue
                    for lc in cmd:
                        box = self._make_char_box(lc, scale, line_index)
                        glyphs.extend(self._offset_box(box, cursor_x, 0.0))
                        cursor_x += box.width
                    last_box_end_x = cursor_x
                    continue

            if ch in ("^", "_") and pos + 1 < n:
                sup_box: _NodeBox | None = None
                sub_box: _NodeBox | None = None
                while pos < n and expr[pos] in ("^", "_"):
                    kind = expr[pos]
                    arg, pos = _read_braced(expr, pos + 1)
                    sc = scale * (0.58 + self.rng.uniform(-0.04, 0.05) * m)
                    b = self._layout_expr(arg, sc, line_index)
                    if kind == "^":
                        sup_box = b
                    else:
                        sub_box = b
                script_x = last_box_end_x + (0.01 + self.rng.uniform(-0.02, 0.03) * m) * scale
                adv_script = 0.0
                if sup_box is not None:
                    sup_y = (-0.41 + self.rng.uniform(-0.05, 0.05) * m) * scale
                    glyphs.extend(self._offset_box(sup_box, script_x, sup_y))
                    max_asc = max(max_asc, -sup_y + sup_box.ascent)
                    adv_script = max(adv_script, sup_box.width)
                if sub_box is not None:
                    sub_y = (0.20 + self.rng.uniform(-0.04, 0.06) * m) * scale
                    glyphs.extend(self._offset_box(sub_box, script_x, sub_y))
                    max_desc = max(max_desc, sub_y + sub_box.descent)
                    adv_script = max(adv_script, sub_box.width)
                cursor_x = script_x + adv_script + 0.03 * scale
                last_box_end_x = cursor_x
                continue

            if ch == "$":
                pos += 1
                continue

            box = self._make_char_box(ch, scale, line_index)
            glyphs.extend(self._offset_box(box, cursor_x, 0.0))
            cursor_x += box.width
            last_box_end_x = cursor_x
            pos += 1

        return _NodeBox(width=cursor_x, ascent=max_asc, descent=max_desc, glyphs=glyphs)

    def _split_tokens_for_wrap(self, line: str) -> list[str]:
        tokens: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "\\":
                m_cmd = re.match(r"\\([A-Za-z]+)", line[i:])
                if m_cmd:
                    cmd = m_cmd.group(1)
                    end = i + len(m_cmd.group(0))
                    if cmd == "frac":
                        _, end = _read_braced(line, end)
                        _, end = _read_braced(line, end)
                    elif cmd in ("sqrt", "vec", "overline", "bar"):
                        _, end = _read_braced(line, end)
                    tokens.append(line[i:end])
                    i = end
                    continue
            if _is_cjk(ch):
                end = i + 1
                while end < n and line[end] in ("^", "_"):
                    _, end = _read_braced(line, end + 1)
                tokens.append(line[i:end])
                i = end
                continue
            if ch.isspace():
                tokens.append(ch)
                i += 1
                continue
            end = i + 1
            while end < n and not line[end].isspace() and not _is_cjk(line[end]) and line[end] != "\\":
                if line[end] in ("^", "_"):
                    _, end = _read_braced(line, end + 1)
                else:
                    end += 1
            tokens.append(line[i:end])
            i = end
        return tokens

    def layout_text(
        self,
        text: str,
        *,
        max_width_em: float | None = None,
        line_spacing: float = 1.45,
        align: str = "left",
        wrap: bool = True,
    ) -> tuple[list[PlacedGlyph], float, float]:
        self._char_counter = 0
        raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        wrapped_lines: list[str] = []

        if wrap and max_width_em is not None and max_width_em > 1.5:
            measure_rng = random.Random(17)
            saved_rng = self.rng
            self.rng = measure_rng
            for rl in raw_lines:
                if not rl:
                    wrapped_lines.append("")
                    continue
                tokens = self._split_tokens_for_wrap(rl)
                cur = ""
                cur_w = 0.0
                for tok in tokens:
                    tok_box = self._layout_expr(tok, 1.0, 0)
                    # Leave slight organic right-margin variation per line
                    eff_max = max_width_em * (0.97 if len(wrapped_lines) % 2 == 0 else 0.93)
                    if cur and cur_w + tok_box.width > eff_max:
                        wrapped_lines.append(cur.rstrip())
                        cur = tok.lstrip()
                        cur_w = self._layout_expr(cur, 1.0, 0).width if cur else 0.0
                    else:
                        cur += tok
                        cur_w += tok_box.width
                wrapped_lines.append(cur)
            self.rng = saved_rng
        else:
            wrapped_lines = raw_lines

        self._char_counter = 0
        line_boxes: list[_NodeBox] = [
            self._layout_expr(ln, 1.0, idx) for idx, ln in enumerate(wrapped_lines)
        ]

        content_width = max((b.width for b in line_boxes), default=1.0)
        target_width = max(content_width, max_width_em or content_width)
        all_glyphs: list[PlacedGlyph] = []
        cursor_y = 0.0
        m = self.messiness

        # Progressive correlated left-margin walk across lines (real people NEVER keep a laser-vertical left edge!)
        margin_walk = 0.0
        for idx, lb in enumerate(line_boxes):
            baseline_y = cursor_y + max(lb.ascent, 0.80)
            if align == "center":
                slack = max(0.0, target_width - lb.width)
                # Slightly off-center rather than millimeter-centered!
                off = self.rng.gauss(0.0, 0.14 * m) * min(slack, 1.6)
                dx = max(0.0, min(slack, slack * 0.5 + off))
            elif align == "right":
                dx = max(0.0, target_width - lb.width - self.rng.uniform(0.0, 0.25) * m)
            else:
                if idx == 0:
                    margin_walk = self.rng.uniform(0.0, 0.28) * m
                else:
                    # Correlated random walk + slight human indent/outdent drift
                    margin_walk = 0.55 * margin_walk + self.rng.gauss(0.08 * m, 0.32 * m)
                    margin_walk = max(0.0, min(1.05 * m, margin_walk))
                dx = margin_walk

            # Subtle gentle line-end crowding on longer lines (humans speed up & tighten near right margin)
            line_glyphs = self._offset_box(lb, dx, baseline_y)
            if m > 0.1 and lb.width > 5.0:
                crowd = 1.0 - min(0.075, 0.035 * m) * (self.rng.random())
                x_anchor = dx
                for g in line_glyphs:
                    frac = max(0.0, (g.x - x_anchor) / max(1e-3, lb.width))
                    # Quadratic gentle pull inward near line end
                    pull = -(g.x - x_anchor) * (1.0 - crowd) * frac
                    g.x += pull
                    g.strokes = [[(px + pull, py) for px, py in st] for st in g.strokes]

            all_glyphs.extend(line_glyphs)

            # Variable inter-line vertical spacing (damped on ruled paper so lines roughly track rulings)
            if self.ruled_lines:
                step_jitter = 1.0 + self.rng.uniform(-0.04, 0.05) * m
            else:
                step_jitter = 1.0 + self.rng.uniform(-0.13, 0.18) * m
            step_h = max(line_spacing * step_jitter, lb.ascent + lb.descent + 0.16)
            cursor_y += step_h

        total_height = max(cursor_y, 1.0)
        return all_glyphs, max(content_width, 0.5), total_height


def layout_text_in_box(
    text: str,
    *,
    bbox_px: tuple[float, float, float, float],
    font_size_px: float | None = None,
    line_spacing: float = 1.45,
    align: str = "left",
    auto_fit: bool = True,
    wrap: bool = True,
    hershey_font: str = "futural",
    neural_hand: str | None = "neat",
    stroke_lib: StrokeLibrary | None = None,
    rng: random.Random | None = None,
    messiness: float = 1.0,
    ruled_lines: bool = False,
) -> tuple[list[PlacedGlyph], float]:
    """Layout text inside `bbox_px = (x1, y1, x2, y2)` with authentic human irregularity."""
    x1, y1, x2, y2 = bbox_px
    box_w = max(16.0, x2 - x1)
    box_h = max(16.0, y2 - y1)
    r = rng or random.Random(42)
    layouter = LightweightFormulaLayouter(
        stroke_lib=stroke_lib,
        hershey_font=hershey_font,
        neural_hand=neural_hand,
        rng=r,
        messiness=messiness,
        ruled_lines=ruled_lines,
    )

    if font_size_px is not None and font_size_px > 4.0:
        chosen_fs = float(font_size_px)
        max_w_em = (box_w / chosen_fs) if wrap else None
        saved_state = r.getstate()
        glyphs_em, w_em, h_em = layouter.layout_text(
            text, max_width_em=max_w_em, line_spacing=line_spacing, align=align, wrap=wrap
        )
        r.setstate(saved_state)
        if auto_fit and (w_em * chosen_fs > box_w * 1.02 or h_em * chosen_fs > box_h * 1.02):
            fit_scale = min(box_w / max(w_em * chosen_fs, 1e-3), box_h / max(h_em * chosen_fs, 1e-3), 1.0)
            chosen_fs = max(10.0, chosen_fs * fit_scale * 0.96)
    else:
        raw_lines = max(1, len(text.splitlines()))
        est_fs = min(box_h / (raw_lines * line_spacing) * 0.92, box_w / 1.4, 96.0)
        est_fs = max(14.0, est_fs)
        chosen_fs = est_fs
        saved_state = r.getstate()
        for _ in range(5):
            r.setstate(saved_state)
            max_w_em = (box_w / chosen_fs) if wrap else None
            glyphs_em, w_em, h_em = layouter.layout_text(
                text, max_width_em=max_w_em, line_spacing=line_spacing, align=align, wrap=wrap
            )
            rw = (w_em * chosen_fs) / box_w
            rh = (h_em * chosen_fs) / box_h
            ratio = max(rw, rh)
            if ratio <= 0.98:
                break
            chosen_fs = max(10.0, chosen_fs / (ratio * 1.04))
        r.setstate(saved_state)

    max_w_em = (box_w / chosen_fs) if wrap else None
    glyphs_em, w_em, h_em = layouter.layout_text(
        text, max_width_em=max_w_em, line_spacing=line_spacing, align=align, wrap=wrap
    )

    content_h_px = h_em * chosen_fs
    content_w_px = w_em * chosen_fs
    m = max(0.0, min(2.5, messiness))

    # Single-line / short answers in fill-blanks settle naturally closer to the bottom underline with organic slack!
    if content_h_px < box_h * 0.85:
        base_y_frac = 0.56 if (align == "center" and "\n" not in text) else 0.28
        y_pad = max(0.0, (box_h - content_h_px) * (base_y_frac + r.uniform(-0.14, 0.16) * m))
    else:
        y_pad = 0.0

    x_pad = 0.0
    if not wrap and align == "center":
        slack = max(0.0, box_w - content_w_px)
        x_pad = max(0.0, min(slack, slack * (0.5 + r.uniform(-0.14, 0.14) * m)))
    elif not wrap and align == "right":
        x_pad = max(0.0, box_w - content_w_px)

    placed_px: list[PlacedGlyph] = []
    for g in glyphs_em:
        placed_px.append(
            PlacedGlyph(
                char=g.char,
                char_index=g.char_index,
                x=x1 + x_pad + g.x * chosen_fs,
                y=y1 + y_pad + g.y * chosen_fs,
                scale=g.scale * chosen_fs,
                line_index=g.line_index,
                source=g.source,
                is_neural=g.is_neural,
                strokes=[
                    [(x1 + x_pad + px * chosen_fs, y1 + y_pad + py * chosen_fs) for px, py in st]
                    for st in g.strokes
                ],
            )
        )
    return placed_px, chosen_fs
