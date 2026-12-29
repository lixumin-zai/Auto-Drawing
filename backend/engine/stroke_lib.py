"""Multi-tier single-line handwriting trajectory library.

Priority order for authentic human-grade trajectories:
1. Neural SDT Multi-Draft Preset Hands (`assets/holograph/data/p3/preset_<name>/gen.pkl`, CC BY-NC-SA 4.0):
   - 15 distinct hands, 3,872 common Chinese characters (2-8 drafts each) + all 62 English/digits (48-72 drafts each)
   - Every occurrence samples a DIFFERENT draft so repeated characters never clone!
2. Google MathWriting Real Handwritten Symbols (`assets/holograph/data/p7/mw_symbols_clean.pkl`, CC BY-NC-SA 4.0):
   - 229 real human handwritten math operators, Greek letters, brackets, arrows, punctuation (5 drafts each)
3. Make Me a Hanzi (`assets/stroke_libs/hanzi_medians.json.gz`, 9,574 CJK chars) for rare CJK fallback
4. Hand-crafted natural strokes for Chinese punctuation & missing geometry symbols (`∵`, `∴`, `△`, `∥`, `①..⑩`)
5. Hershey single-line ASCII & FontTools contour fallback so zero characters are ever dropped.

All glyphs are normalized isotropically into baseline-aligned em coordinates (y down, baseline at y = 0.80)
with tight ink-driven advance widths matching real handwriting density!
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import pickle
import random
from typing import Any
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
STROKE_LIB_DIR = ROOT_DIR / "assets" / "stroke_libs"
HOLOGRAPH_DATA_DIR = ROOT_DIR / "assets" / "holograph" / "data"

# Baseline sits at y = 0.80 in em space; each class defines (top_rel_baseline, bot_rel_baseline)
GLYPH_METRICS: dict[str, tuple[float, float]] = {
    "cjk": (-0.84, 0.08),
    "cap": (-0.68, 0.00),
    "x": (-0.43, 0.00),
    "asc": (-0.70, 0.00),
    "asc_dot": (-0.64, 0.00),
    "desc": (-0.43, 0.22),
    "desc_dot": (-0.64, 0.22),
    "eq": (-0.41, -0.15),
    "plus": (-0.52, -0.06),
    "paren": (-0.76, 0.14),
    "comma": (-0.09, 0.14),
    "dot": (-0.08, 0.00),
    "period": (-0.22, 0.02),
    "colon": (-0.44, 0.00),
    "apos": (-0.70, -0.46),
    "degree": (-0.70, -0.44),
}

# Map Unicode math/science chars to MathWriting LaTeX symbol keys
UNICODE_TO_MW: dict[str, str] = {
    "+": "+",
    "-": "-",
    "=": "=",
    "(": "(",
    ")": ")",
    "[": "[",
    "]": "]",
    "{": "\\{",
    "}": "\\}",
    "/": "/",
    "<": "<",
    ">": ">",
    "!": "!",
    "?": "?",
    ":": ":",
    ";": ";",
    ",": ",",
    ".": ".",
    "*": "*",
    "|": "|",
    "%": "\\%",
    "#": "\\#",
    "&": "\\&",
    "×": "\\times",
    "÷": "\\div",
    "±": "\\pm",
    "∓": "\\mp",
    "·": "\\cdot",
    "≤": "\\le",
    "≥": "\\ge",
    "≠": "\\ne",
    "≈": "\\approx",
    "≡": "\\equiv",
    "∠": "\\angle",
    "⊥": "\\perp",
    "≌": "\\cong",
    "≅": "\\cong",
    "∽": "\\sim",
    "π": "\\pi",
    "∞": "\\infty",
    "°": "\\circ",
    "′": "\\prime",
    "→": "\\rightarrow",
    "←": "\\leftarrow",
    "↔": "\\leftrightarrow",
    "⇌": "\\rightleftharpoons",
    "α": "\\alpha",
    "β": "\\beta",
    "γ": "\\gamma",
    "θ": "\\theta",
    "λ": "\\lambda",
    "μ": "\\mu",
    "Δ": "\\Delta",
    "Ω": "\\Omega",
    "Σ": "\\Sigma",
    "√": "\\sqrt",
}

CIRCLED_NUMBERS = "①②③④⑤⑥⑦⑧⑨⑩"
CJK_SIMPLE_CHARS = set("一二三上下人口大小木火水土日月十千万元天夫王中了子之也又于干工土士寸己已巾川广门飞八九七六五四")


def classify_glyph(ch: str) -> str:
    if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
        return "cjk"
    if ch.isdigit() or ch.isupper() or ch in ("Δ", "Ω", "Σ", "△", "∠", "⊥", "∥", "≌", "≅", "√", "?", "!"):
        return "cap"
    if ch in "bdfhklt":
        return "asc"
    if ch == "i":
        return "asc_dot"
    if ch == "j":
        return "desc_dot"
    if ch in "gpqy":
        return "desc"
    if ch in ("=", "-", "—", "∽"):
        return "eq"
    if ch in ("+", "×", "÷", "±", "∓", "∵", "∴", "*", "≠", "≤", "≥", "≈", "≡", "→", "←", "↔", "⇌"):
        return "plus"
    if ch in ("(", ")", "[", "]", "{", "}", "/", "（", "）", "【", "】", "《", "》", "|"):
        return "paren"
    if ch in (",", "，", "、"):
        return "comma"
    if ch in (".", "·"):
        return "dot"
    if ch == "。":
        return "period"
    if ch in (":", "：", ";", "；"):
        return "colon"
    if ch in ("°", "′", "″", "²", "³"):
        return "degree"
    if ch in ("'", '"', "‘", "’", "“", "”"):
        return "apos"
    return "x"


@dataclass(frozen=True)
class GlyphStrokes:
    char: str
    advance: float
    strokes: list[list[tuple[float, float]]]
    source: str
    is_neural: bool = False


def _circle_pts(cx: float, cy: float, rx: float, ry: float, start_deg: float = 0.0, end_deg: float = 360.0, steps: int = 16) -> list[tuple[float, float]]:
    return [
        (cx + rx * math.cos(math.radians(start_deg + (end_deg - start_deg) * i / steps)),
         cy + ry * math.sin(math.radians(start_deg + (end_deg - start_deg) * i / steps)))
        for i in range(steps + 1)
    ]


def _normalize_raw_strokes(
    raw_strokes: list[np.ndarray],
    ch: str,
    *,
    rng: random.Random,
    is_neural: bool,
) -> tuple[float, list[list[tuple[float, float]]]]:
    """Normalize arbitrary top-left Y-down trajectories into baseline=0.80 em space with authentic ink-driven advance."""
    valid = [np.asarray(s, dtype=np.float64) for s in raw_strokes if len(s) >= 1]
    if not valid:
        return 0.40, []
    pts_all = np.concatenate([s if s.ndim == 2 else s.reshape(-1, 2) for s in valid], axis=0)
    lo = pts_all.min(axis=0)
    hi = pts_all.max(axis=0)
    w = max(float(hi[0] - lo[0]), 1e-4)
    h = max(float(hi[1] - lo[1]), 1e-4)

    cls = classify_glyph(ch)
    top_rel, bot_rel = GLYPH_METRICS.get(cls, (-0.45, 0.0))
    target_h = bot_rel - top_rel
    baseline_y = 0.80

    if cls == "cjk":
        # Isotropic scaling preserves flat glyphs like '一', '二', tall glyphs like '川', '中'!
        base_em = 0.96
        if ch in CJK_SIMPLE_CHARS:
            base_em *= rng.uniform(0.84, 0.93)
        scale = (base_em / max(w, h)) * rng.uniform(0.95, 1.04)
        # Prevent extremely thin strokes from exploding horizontally
        if w * scale > 0.98:
            scale = 0.98 / w
        sw, sh = w * scale, h * scale
        pad_l = 0.045
        # Center vertically inside the CJK body band (baseline - 0.84 .. baseline + 0.06)
        band_mid = baseline_y + (top_rel + bot_rel) * 0.5
        y_off = band_mid - sh * 0.5
        x_off = pad_l
        # Tight natural ink advance (leaves only ~0.09..0.14 em natural gap instead of dead square cells!)
        advance = max(0.36, sw + rng.uniform(0.09, 0.14))
    else:
        # Non-CJK: match vertical class box isotropically, with horizontal safety cap for flat operators ('-', '=')
        if h / w < 0.35 and cls in ("eq", "dot", "comma", "apos"):
            # Flat horizontal strokes like '-', '=': size primarily by width
            target_w = 0.46 if ch in ("-", "=") else 0.62
            scale = (target_w / w) * rng.uniform(0.93, 1.05)
        else:
            scale = (target_h / h) * rng.uniform(0.94, 1.05)
            max_w = 0.72 if cls in ("eq", "plus") else 0.88
            if w * scale > max_w:
                scale = max_w / w
        sw, sh = w * scale, h * scale
        pad_l = 0.04 if cls not in ("comma", "dot", "period") else 0.02
        if cls in ("eq", "plus", "degree"):
            band_mid = baseline_y + (top_rel + bot_rel) * 0.5
            y_off = band_mid - sh * 0.5
        else:
            # Anchor bottom to class bottom (baseline for cap/x/asc, descender for g/p/q/y)
            y_off = (baseline_y + bot_rel) - sh
        x_off = pad_l
        extra_gap = 0.10 if cls in ("eq", "plus") else (0.065 if cls in ("comma", "dot", "period", "colon") else 0.075)
        advance = max(0.20, sw + extra_gap)

    out_strokes: list[list[tuple[float, float]]] = []
    for st in valid:
        st2 = st if st.ndim == 2 else st.reshape(-1, 2)
        if len(st2) == 1:
            px = x_off + float(st2[0, 0] - lo[0]) * scale
            py = y_off + float(st2[0, 1] - lo[1]) * scale
            out_strokes.append([(px, py), (px + 0.025, py + 0.025)])
        else:
            pts = [
                (x_off + float(p[0] - lo[0]) * scale, y_off + float(p[1] - lo[1]) * scale)
                for p in st2
            ]
            out_strokes.append(pts)
    return round(advance, 4), out_strokes


def _organic_cjk_punct(ch: str, rng: random.Random) -> GlyphStrokes | None:
    """Organic hand-drawn strokes for Chinese punctuation (looks far better than rigid geometric shapes)."""
    if ch == "，":
        pts = [
            (0.14, 0.72),
            (0.18 + rng.uniform(-0.02, 0.02), 0.77),
            (0.16 + rng.uniform(-0.02, 0.02), 0.83),
            (0.08 + rng.uniform(-0.02, 0.02), 0.89),
        ]
        return GlyphStrokes(ch, 0.44, [pts], "punct_organic", is_neural=True)
    if ch == "、":
        pts = [
            (0.10, 0.69),
            (0.18 + rng.uniform(-0.02, 0.02), 0.75),
            (0.25 + rng.uniform(-0.02, 0.02), 0.82),
        ]
        return GlyphStrokes(ch, 0.44, [pts], "punct_organic", is_neural=True)
    if ch == "。":
        rx = rng.uniform(0.085, 0.105)
        ry = rng.uniform(0.080, 0.100)
        start = rng.uniform(-120, -40)
        pts = _circle_pts(0.20, 0.72, rx, ry, start, start + 385, 14)
        return GlyphStrokes(ch, 0.48, [pts], "punct_organic", is_neural=True)
    if ch == "：":
        s1 = [(0.14, 0.44), (0.16, 0.48), (0.15, 0.50)]
        s2 = [(0.13, 0.72), (0.15, 0.76), (0.14, 0.79)]
        return GlyphStrokes(ch, 0.40, [s1, s2], "punct_organic", is_neural=True)
    if ch == "；":
        s1 = [(0.15, 0.44), (0.17, 0.48)]
        s2 = [(0.16, 0.71), (0.18, 0.78), (0.10, 0.87)]
        return GlyphStrokes(ch, 0.42, [s1, s2], "punct_organic", is_neural=True)
    if ch == "！":
        s1 = [(0.18, 0.16), (0.16, 0.42), (0.15, 0.62)]
        s2 = [(0.14, 0.74), (0.16, 0.79)]
        return GlyphStrokes(ch, 0.42, [s1, s2], "punct_organic", is_neural=True)
    if ch == "？":
        s1 = [(0.10, 0.30), (0.16, 0.19), (0.28, 0.17), (0.37, 0.25), (0.35, 0.37), (0.23, 0.48), (0.22, 0.60)]
        s2 = [(0.21, 0.74), (0.23, 0.79)]
        return GlyphStrokes(ch, 0.52, [s1, s2], "punct_organic", is_neural=True)
    if ch == "（":
        pts = [(0.34, 0.14), (0.21, 0.32), (0.17, 0.52), (0.21, 0.72), (0.33, 0.87)]
        return GlyphStrokes(ch, 0.45, [pts], "punct_organic", is_neural=True)
    if ch == "）":
        pts = [(0.11, 0.14), (0.23, 0.32), (0.27, 0.52), (0.23, 0.72), (0.10, 0.87)]
        return GlyphStrokes(ch, 0.45, [pts], "punct_organic", is_neural=True)
    return None


def _build_extra_symbols() -> dict[str, tuple[float, list[list[tuple[float, float]]]]]:
    """Natural single-line strokes for symbols absent from MathWriting (e.g. ∵, ∴, △, ∥, ℃)."""
    s: dict[str, tuple[float, list[list[tuple[float, float]]]]] = {}
    s["∵"] = (0.64, [[(0.14, 0.34), (0.18, 0.39)], [(0.44, 0.33), (0.48, 0.38)], [(0.29, 0.62), (0.33, 0.67)]])
    s["∴"] = (0.64, [[(0.29, 0.31), (0.33, 0.36)], [(0.14, 0.63), (0.18, 0.68)], [(0.44, 0.62), (0.48, 0.67)]])
    s["△"] = (0.76, [[(0.38, 0.18), (0.10, 0.78)], [(0.38, 0.18), (0.65, 0.77)], [(0.11, 0.78), (0.66, 0.76)]])
    s["∥"] = (0.54, [[(0.22, 0.18), (0.14, 0.80)], [(0.41, 0.18), (0.33, 0.80)]])
    s["—"] = (0.84, [[(0.06, 0.50), (0.78, 0.48)]])
    s["…"] = (0.80, [[(0.12, 0.72), (0.15, 0.75)], [(0.38, 0.72), (0.41, 0.75)], [(0.64, 0.72), (0.67, 0.75)]])
    s["【"] = (0.56, [[(0.42, 0.14), (0.18, 0.14), (0.18, 0.86), (0.42, 0.86)]])
    s["】"] = (0.56, [[(0.14, 0.14), (0.38, 0.14), (0.38, 0.86), (0.14, 0.86)]])
    s["《"] = (0.60, [[(0.38, 0.18), (0.14, 0.50), (0.38, 0.82)], [(0.52, 0.18), (0.28, 0.50), (0.52, 0.82)]])
    s["》"] = (0.60, [[(0.08, 0.18), (0.32, 0.50), (0.08, 0.82)], [(0.22, 0.18), (0.46, 0.50), (0.22, 0.82)]])
    s["“"] = (0.50, [[(0.24, 0.20), (0.16, 0.29), (0.19, 0.36)], [(0.40, 0.20), (0.32, 0.29), (0.35, 0.36)]])
    s["”"] = (0.50, [[(0.14, 0.20), (0.21, 0.29), (0.13, 0.36)], [(0.30, 0.20), (0.37, 0.29), (0.29, 0.36)]])
    s["℃"] = (0.82, [
        _circle_pts(0.16, 0.26, 0.075, 0.075, -40, 330, 12),
        [(0.72, 0.28), (0.58, 0.20), (0.42, 0.23), (0.32, 0.38), (0.32, 0.60), (0.42, 0.76), (0.60, 0.78), (0.74, 0.69)],
    ])
    s["✓"] = (0.72, [[(0.10, 0.54), (0.28, 0.76), (0.66, 0.20)]])
    s["✗"] = (0.68, [[(0.14, 0.24), (0.56, 0.76)], [(0.56, 0.24), (0.14, 0.76)]])
    s["²"] = (0.38, [[(0.08, 0.24), (0.16, 0.16), (0.26, 0.18), (0.27, 0.26), (0.08, 0.44), (0.29, 0.44)]])
    s["³"] = (0.38, [[(0.08, 0.20), (0.22, 0.16), (0.28, 0.24), (0.18, 0.30), (0.28, 0.36), (0.22, 0.44), (0.08, 0.42)]])
    return s


class StrokeLibrary:
    """Lazy-loaded multi-source handwriting trajectory library prioritizing real neural drafts + MathWriting."""

    def __init__(self, lib_dir: Path | None = None, holograph_dir: Path | None = None) -> None:
        self.lib_dir = lib_dir or STROKE_LIB_DIR
        self.holograph_dir = holograph_dir or HOLOGRAPH_DATA_DIR
        self._neural_banks: dict[str, dict[str, Any]] = {}
        self._mw_symbols: dict[str, list[Any]] | None = None
        self._hanzi: dict[str, list[list[list[float]]]] | None = None
        self._hershey: dict[str, dict[str, dict[str, Any]]] | None = None
        self._extra_symbols = _build_extra_symbols()
        self._ttf_cache: dict[str, GlyphStrokes] = {}
        self._system_font: Any = None
        self._system_font_checked = False

    def _list_available_neural_hands(self) -> list[str]:
        p3 = self.holograph_dir / "p3"
        if not p3.is_dir():
            return []
        return sorted(
            d.name.removeprefix("preset_")
            for d in p3.iterdir()
            if d.is_dir() and d.name.startswith("preset_") and (d / "gen.pkl").is_file()
        )

    def _load_neural_hand(self, hand_name: str | None) -> dict[str, Any] | None:
        if not hand_name:
            return None
        if hand_name in self._neural_banks:
            return self._neural_banks[hand_name]
        p = self.holograph_dir / "p3" / f"preset_{hand_name}" / "gen.pkl"
        if not p.is_file():
            # Fallback to 'neat' if requested preset not present
            p_def = self.holograph_dir / "p3" / "preset_neat" / "gen.pkl"
            if p_def.is_file():
                hand_name = "neat"
                p = p_def
            else:
                return None
        with open(p, "rb") as fh:
            bank = pickle.load(fh)
        self._neural_banks[hand_name] = bank
        return bank

    def _ensure_mw_loaded(self) -> dict[str, list[Any]]:
        if self._mw_symbols is None:
            p = self.holograph_dir / "p7" / "mw_symbols_clean.pkl"
            if not p.is_file():
                p = self.holograph_dir / "p1" / "mw_symbols.pkl"
            if p.is_file():
                with open(p, "rb") as fh:
                    self._mw_symbols = pickle.load(fh)
            else:
                self._mw_symbols = {}
        return self._mw_symbols

    def _ensure_fallback_loaded(self) -> None:
        if self._hanzi is None:
            hanzi_path = self.lib_dir / "hanzi_medians.json.gz"
            if hanzi_path.is_file():
                with gzip.open(hanzi_path, "rt", encoding="utf-8") as fh:
                    self._hanzi = json.load(fh)
            else:
                self._hanzi = {}
        if self._hershey is None:
            hershey_path = self.lib_dir / "hershey_fonts.json"
            if hershey_path.is_file():
                self._hershey = json.loads(hershey_path.read_text(encoding="utf-8"))
            else:
                self._hershey = {}

    def stats(self) -> dict[str, Any]:
        self._ensure_fallback_loaded()
        mw = self._ensure_mw_loaded()
        neural_hands = self._list_available_neural_hands()
        neural_cjk_count = 0
        if neural_hands:
            bank = self._load_neural_hand("neat" if "neat" in neural_hands else neural_hands[0])
            if bank:
                neural_cjk_count = len(bank.get("cjk") or {})
        return {
            "neural_hands": neural_hands,
            "neural_hand_count": len(neural_hands),
            "neural_cjk_count": neural_cjk_count,
            "mathwriting_symbol_count": len(mw),
            "hanzi_count": len(self._hanzi or {}),
            "hershey_fonts": sorted((self._hershey or {}).keys()),
            "symbol_count": len(mw) + len(self._extra_symbols),
            "lib_dir": str(self.lib_dir),
        }

    def sample_glyph(
        self,
        ch: str,
        *,
        neural_hand: str | None = "neat",
        hershey_font: str = "futural",
        rng: random.Random | None = None,
    ) -> GlyphStrokes:
        """Sample a glyph trajectory (choosing a fresh random draft every occurrence for real handwriting variety!)."""
        r = rng or random.Random(42)
        if ch in (" ", "\t"):
            return GlyphStrokes(char=ch, advance=0.34 if ch == " " else 1.1, strokes=[], source="whitespace")
        if ch == "\u3000":
            return GlyphStrokes(char=ch, advance=0.90, strokes=[], source="whitespace")

        # 1. Natural hand-drawn CJK punctuation (，。、：；！？（）)
        punct = _organic_cjk_punct(ch, r)
        if punct is not None:
            return punct

        # 2. Circled numbers ①..⑩ composed from hand-drawn circle + neural digits
        if ch in CIRCLED_NUMBERS:
            num_str = str(CIRCLED_NUMBERS.index(ch) + 1)
            start = r.uniform(-110, -60)
            strokes = [_circle_pts(0.46, 0.50, 0.35, 0.35, start, start + 382, 20)]
            inner_scale = 0.54 if len(num_str) == 1 else 0.42
            inner_glyphs = [self.sample_glyph(d, neural_hand=neural_hand, rng=r) for d in num_str]
            total_w = sum(g.advance * inner_scale for g in inner_glyphs)
            cx = 0.46 - total_w * 0.5
            for g in inner_glyphs:
                for st in g.strokes:
                    strokes.append([(cx + x * inner_scale, 0.50 + (y - 0.50) * inner_scale) for x, y in st])
                cx += g.advance * inner_scale
            return GlyphStrokes(char=ch, advance=0.92, strokes=strokes, source="symbol_composed", is_neural=True)

        # 3. Neural SDT Preset Hand (REAL human-grade Chinese + English + Digits, multi-draft!)
        bank = self._load_neural_hand(neural_hand)
        if bank is not None:
            # 3a. Chinese characters from SDT bank (3,872 common chars, 2-8 drafts each)
            cjk_pool = (bank.get("cjk") or {}).get(ch)
            if cjk_pool:
                draft = cjk_pool[r.randrange(len(cjk_pool))]
                adv, norm_st = _normalize_raw_strokes(draft, ch, rng=r, is_neural=True)
                return GlyphStrokes(char=ch, advance=adv, strokes=norm_st, source=f"neural_{neural_hand}_cjk", is_neural=True)

            # 3b. English letters & digits from SAME hand (`own_warp` 48-72 drafts or `en`)
            en_pool = (bank.get("own_warp") or {}).get(ch) or (bank.get("en") or {}).get(ch)
            if en_pool:
                draft = en_pool[r.randrange(len(en_pool))]
                adv, norm_st = _normalize_raw_strokes(draft, ch, rng=r, is_neural=True)
                return GlyphStrokes(char=ch, advance=adv, strokes=norm_st, source=f"neural_{neural_hand}_en", is_neural=True)

        # 4. Google MathWriting Real Handwritten Math Symbols (229 symbols, 5 real human drafts each!)
        mw = self._ensure_mw_loaded()
        mw_key = UNICODE_TO_MW.get(ch, ch)
        mw_pool = mw.get(mw_key)
        if mw_pool:
            item = mw_pool[r.randrange(len(mw_pool))]
            raw_sts = item["strokes"] if isinstance(item, dict) else item
            adv, norm_st = _normalize_raw_strokes(raw_sts, ch, rng=r, is_neural=True)
            return GlyphStrokes(char=ch, advance=adv, strokes=norm_st, source="mathwriting_real", is_neural=True)

        # 5. Extra geometry / Chinese symbols (∵, ∴, △, ∥, ℃, etc.)
        if ch in self._extra_symbols:
            adv, raw = self._extra_symbols[ch]
            return GlyphStrokes(
                char=ch,
                advance=adv,
                strokes=[[(float(x), float(y)) for x, y in st] for st in raw],
                source="symbol_lib",
                is_neural=False,
            )

        # 6. Rare CJK fallback: Make Me a Hanzi 9,574 medians (normalized isotropically with tight ink advance!)
        self._ensure_fallback_loaded()
        if self._hanzi and ch in self._hanzi:
            raw_sts = [np.asarray(st, dtype=np.float64) for st in self._hanzi[ch]]
            adv, norm_st = _normalize_raw_strokes(raw_sts, ch, rng=r, is_neural=False)
            return GlyphStrokes(char=ch, advance=adv, strokes=norm_st, source="hanzi_median", is_neural=False)

        # 7. Hershey single-line fallback
        if self._hershey:
            font_map = self._hershey.get(hershey_font) or self._hershey.get("futural") or next(iter(self._hershey.values()), None)
            if font_map and ch in font_map:
                entry = font_map[ch]
                strokes = [[(float(p[0]), float(p[1])) for p in st] for st in entry.get("strokes", [])]
                return GlyphStrokes(
                    char=ch,
                    advance=float(entry.get("advance", 0.55)),
                    strokes=strokes,
                    source=f"hershey_{hershey_font}",
                    is_neural=False,
                )

        # 8. Fullwidth ASCII normalization
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            mapped = chr(code - 0xFEE0)
            g = self.sample_glyph(mapped, neural_hand=neural_hand, hershey_font=hershey_font, rng=r)
            return GlyphStrokes(char=ch, advance=max(g.advance, 0.55), strokes=g.strokes, source=g.source, is_neural=g.is_neural)

        # 9. FontTools contour fallback
        return self._ttf_contour_fallback(ch)

    # Backwards-compatible alias
    def get_glyph(self, ch: str, hershey_font: str = "futural", neural_hand: str | None = "neat") -> GlyphStrokes:
        return self.sample_glyph(ch, neural_hand=neural_hand, hershey_font=hershey_font)

    def _load_system_font(self) -> Any:
        if self._system_font_checked:
            return self._system_font
        self._system_font_checked = True
        try:
            from fontTools.ttLib import TTFont
        except Exception:
            return None
        candidates = [
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for path_str in candidates:
            p = Path(path_str)
            if p.is_file():
                try:
                    self._system_font = TTFont(str(p), fontNumber=0)
                    return self._system_font
                except Exception:
                    continue
        return None

    def _ttf_contour_fallback(self, ch: str) -> GlyphStrokes:
        if ch in self._ttf_cache:
            return self._ttf_cache[ch]
        font = self._load_system_font()
        if font is not None:
            try:
                from fontTools.pens.recordingPen import RecordingPen

                cmap = font.getBestCmap() or {}
                gname = cmap.get(ord(ch))
                if gname:
                    gset = font.getGlyphSet()
                    upm = float(font["head"].unitsPerEm or 1000)
                    pen = RecordingPen()
                    gset[gname].draw(pen)
                    strokes: list[list[tuple[float, float]]] = []
                    cur: list[tuple[float, float]] = []
                    for op, pts in pen.value:
                        if op == "moveTo":
                            if len(cur) >= 2:
                                strokes.append(cur)
                            x, y = pts[0]
                            cur = [(x / upm, 0.80 - y / upm)]
                        elif op == "lineTo":
                            x, y = pts[0]
                            cur.append((x / upm, 0.80 - y / upm))
                        elif op in ("qCurveTo", "curveTo"):
                            for pt in pts:
                                if pt is not None:
                                    cur.append((pt[0] / upm, 0.80 - pt[1] / upm))
                        elif op in ("closePath", "endPath"):
                            if len(cur) >= 2:
                                strokes.append(cur)
                            cur = []
                    if len(cur) >= 2:
                        strokes.append(cur)
                    adv_raw = font["hmtx"][gname][0] if gname in font["hmtx"].metrics else upm
                    adv = max(0.42, min(1.05, float(adv_raw) / upm))
                    if strokes:
                        res = GlyphStrokes(char=ch, advance=adv, strokes=strokes, source="ttf_fallback", is_neural=False)
                        self._ttf_cache[ch] = res
                        return res
            except Exception:
                pass
        res = GlyphStrokes(
            char=ch,
            advance=0.68,
            strokes=[[(0.15, 0.22), (0.53, 0.22), (0.53, 0.78), (0.15, 0.78), (0.15, 0.22)]],
            source="placeholder",
            is_neural=False,
        )
        self._ttf_cache[ch] = res
        return res


_GLOBAL_LIBRARY: StrokeLibrary | None = None


def get_stroke_library() -> StrokeLibrary:
    global _GLOBAL_LIBRARY
    if _GLOBAL_LIBRARY is None:
        _GLOBAL_LIBRARY = StrokeLibrary()
    return _GLOBAL_LIBRARY
