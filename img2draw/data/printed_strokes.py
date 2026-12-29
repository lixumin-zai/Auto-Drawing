"""Printed TTF font -> canonical stroke-order centerlines + Euclidean Distance Transform stroke widths.

Given ANY printed TTF/OTF font (Songti, Heiti, FZ Shaoer, Arial, etc.) and any character `ch`:
1. Renders `ch` crisply with PIL FreeType into an antialiased glyph canvas -> exact tight ink bbox & binary mask `G`.
2. Computes Euclidean Distance Transform `DT(G)` to obtain exact local half-stroke radius `r(x, y)` (capturing
   Songti thick verticals vs thin horizontals, Heiti uniform bars, serifs, etc.).
3. Loads the character's canonical human-order single-line template (from `hanzi_medians.json.gz` for 9,574 CJK chars,
   or `hershey_fonts.json` / canonical rules for ASCII & math/punctuation).
4. Maps the template onto the exact TTF glyph ink bounding box and snaps stroke points gently onto the local DT ridge
   while preserving smooth stroke geometry and 100% canonical stroke order!
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFont
try:
    from scipy.ndimage import distance_transform_edt as _scipy_dt
except ImportError:
    _scipy_dt = None


def _distance_transform(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance transform with pure-NumPy chamfer fallback when scipy is absent."""
    if _scipy_dt is not None:
        return _scipy_dt(mask).astype(np.float32)
    h, w = mask.shape
    inf = float(h + w)
    dt = np.where(mask, inf, 0.0).astype(np.float32)
    # 2-pass Chamfer 3-4 distance transform
    for y in range(h):
        for x in range(w):
            if dt[y, x] > 0:
                v = dt[y, x]
                if y > 0:
                    v = min(v, dt[y - 1, x] + 1.0)
                    if x > 0:
                        v = min(v, dt[y - 1, x - 1] + 1.414)
                    if x + 1 < w:
                        v = min(v, dt[y - 1, x + 1] + 1.414)
                if x > 0:
                    v = min(v, dt[y, x - 1] + 1.0)
                dt[y, x] = v
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            if dt[y, x] > 0:
                v = dt[y, x]
                if y + 1 < h:
                    v = min(v, dt[y + 1, x] + 1.0)
                    if x > 0:
                        v = min(v, dt[y + 1, x - 1] + 1.414)
                    if x + 1 < w:
                        v = min(v, dt[y + 1, x + 1] + 1.414)
                if x + 1 < w:
                    v = min(v, dt[y, x + 1] + 1.0)
                dt[y, x] = v
    return dt

from ..config import IMG2DRAW_ROOT, PROJECT_ROOT

# Ensure we can import auto-draw's stroke_lib cleanly
_BACKEND_DIR = str(PROJECT_ROOT / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from engine.stroke_lib import get_stroke_library  # noqa: E402

FONT_DIR = IMG2DRAW_ROOT / "assets" / "fonts"


def discover_printed_fonts() -> dict[str, Path]:
    """Discover available bundled + system + geo-rec K-12 printed fonts (8 CJK + 10+ English/Math fonts!)."""
    fonts: dict[str, Path] = {}
    geo_font_dir = Path("/mnt/cfs/theta/workers/lixumin/datasets/geo-rec/font")
    preferred = [
        ("songti", FONT_DIR / "songti_regular.ttf"),
        ("heiti", FONT_DIR / "heiti_regular.otf"),
        ("fz_shaoer", FONT_DIR / "fz_shaoer.ttf"),
        # Ubuntu / Linux system CJK fonts (Arphic Songti/Kaiti, WQY Heiti)
        ("songti", Path("/usr/share/fonts/truetype/arphic/uming.ttc")),
        ("kaiti", Path("/usr/share/fonts/truetype/arphic/ukai.ttc")),
        ("heiti", Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")),
        ("noto_cjk", Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")),
        ("noto_serif", Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")),
        # Real K-12 textbook / Gaotu handout / App CJK fonts on GPU host
        ("noto_sc", geo_font_dir / "NotoSansSC-Regular.otf"),
        ("stheiti", geo_font_dir / "STHeiti Medium.ttc"),
        ("bangkai", geo_font_dir / "SanJiBangKaiJianTi-2.ttf"),
        ("keaiti", geo_font_dir / "AaCaiYuanGunGunKeAiTi-2.ttf"),
        ("bashumo", geo_font_dir / "YeZiGongChangBaShuMoJi-2.ttf"),
        # Real English / Math exam printed fonts
        ("times", geo_font_dir / "Times New Roman.ttf"),
        ("times_bold", geo_font_dir / "Times New Roman Bold.ttf"),
        ("arial", geo_font_dir / "Arial.ttf"),
        ("arial_bold", geo_font_dir / "Arial Bold.ttf"),
        ("georgia", geo_font_dir / "Georgia.ttf"),
        ("helvetica", geo_font_dir / "Helvetica.ttc"),
        ("courier", geo_font_dir / "Courier New.ttf"),
        ("dejavu_serif", Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")),
        ("dejavu", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")),
        # macOS system fallbacks
        ("songti", Path("/System/Library/Fonts/Supplemental/Songti.ttc")),
        ("heiti", Path("/System/Library/Fonts/STHeiti Light.ttc")),
        ("arial", FONT_DIR / "arial.ttf"),
    ]
    for name, path in preferred:
        if name not in fonts and path.is_file() and path.stat().st_size > 100_000:
            fonts[name] = path
    return fonts


def _resample_2d(pts: list[tuple[float, float]], n_out: int) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 2:
        return np.repeat(arr[:1], max(2, n_out), axis=0)
    d = np.diff(arr, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-5:
        return np.repeat(arr[:1], max(2, n_out), axis=0)
    grid = np.linspace(0.0, total, max(2, n_out), dtype=np.float32)
    out = np.empty((len(grid), 2), dtype=np.float32)
    out[:, 0] = np.interp(grid, cum, arr[:, 0])
    out[:, 1] = np.interp(grid, cum, arr[:, 1])
    return out


class PrintedStrokeCompiler:
    """Fast, cached compiler mapping `(font_name, char, font_size)` -> rendered alpha + exact aligned strokes."""

    def __init__(self, fonts: dict[str, Path] | None = None) -> None:
        self.fonts = fonts if fonts is not None else discover_printed_fonts()
        self.stroke_lib = get_stroke_library()
        self._pil_fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        # Cache canonical normalized template aligned to a given font at reference size 96px
        self._aligned_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def get_cjk_font_names(self) -> list[str]:
        cjk = [
            k for k in (
                "songti", "heiti", "kaiti", "noto_sc", "stheiti",
                "bangkai", "keaiti", "bashumo", "fz_shaoer", "noto_cjk", "noto_serif",
            )
            if k in self.fonts
        ]
        return cjk or list(self.fonts.keys())

    def get_english_font_names(self) -> list[str]:
        en = [
            k for k in (
                "times", "times_bold", "arial", "arial_bold", "georgia",
                "helvetica", "courier", "dejavu_serif", "dejavu", "noto_sc", "songti",
            )
            if k in self.fonts
        ]
        return en or self.get_cjk_font_names()

    def _get_pil_font(self, font_name: str, size: int) -> ImageFont.FreeTypeFont:
        if font_name not in self.fonts:
            font_name = self.get_cjk_font_names()[0]
        key = (font_name, size)
        if key not in self._pil_fonts:
            self._pil_fonts[key] = ImageFont.truetype(str(self.fonts[font_name]), size=size)
        return self._pil_fonts[key]

    def _canonical_strokes(self, ch: str) -> list[list[tuple[float, float]]]:
        """Get canonical standard-order single-line strokes (no neural cursive perturbation!)."""
        self.stroke_lib._ensure_fallback_loaded()
        # 1. Exact CJK canonical stroke order from Make Me a Hanzi (9,574 chars, already y-down in [0, 1])
        if self.stroke_lib._hanzi and ch in self.stroke_lib._hanzi:
            return [[(float(p[0]), float(p[1])) for p in st] for st in self.stroke_lib._hanzi[ch] if len(st) >= 2]
        # 2. Hershey clean single-line printed ASCII / digits
        futural = (self.stroke_lib._hershey or {}).get("futural") or {}
        if ch in futural:
            sts = futural[ch].get("strokes", [])
            if sts:
                return [[(float(p[0]), float(p[1])) for p in st] for st in sts if len(st) >= 2]
        # 3. Fallback via sample_glyph(neural_hand=None) (handles CJK punctuation, mathwriting, extra symbols)
        glyph = self.stroke_lib.sample_glyph(ch, neural_hand=None, hershey_font="futural")
        return [list(st) for st in glyph.strokes if len(st) >= 2]

    def _compile_canonical_for_font(self, font_name: str, ch: str) -> list[dict[str, Any]]:
        """Compile aligned strokes normalized to the TTF glyph's tight ink box [0, 1] x [0, 1].
        Each stroke contains `pts_u01`: list of `[u, v, width_rel_to_size]` where u,v in [0,1].
        """
        key = (font_name, ch)
        if key in self._aligned_cache:
            return self._aligned_cache[key]

        ref_size = 96
        pad = 20
        canvas = ref_size + pad * 2
        font = self._get_pil_font(font_name, ref_size)
        im = Image.new("L", (canvas, canvas), 0)
        ImageDraw.Draw(im).text((pad, pad), ch, fill=255, font=font)
        mask = np.asarray(im, dtype=np.uint8) > 64

        ys, xs = np.where(mask)
        if len(xs) == 0:
            self._aligned_cache[key] = []
            return []

        gx0, gy0, gx1, gy1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        gw = max(2.0, gx1 - gx0)
        gh = max(2.0, gy1 - gy0)
        dt = _distance_transform(mask)

        raw_strokes = self._canonical_strokes(ch)
        if not raw_strokes:
            self._aligned_cache[key] = []
            return []

        # Compute template's own tight ink bbox
        all_tx = [p[0] for st in raw_strokes for p in st]
        all_ty = [p[1] for st in raw_strokes for p in st]
        tx0, tx1 = min(all_tx), max(all_tx)
        ty0, ty1 = min(all_ty), max(all_ty)
        tw = max(1e-4, tx1 - tx0)
        th = max(1e-4, ty1 - ty0)

        # Inset target box slightly by median half-stroke radius so centerline sits inside glyph ink
        pos_dt = dt[mask]
        med_r = float(np.percentile(pos_dt, 65)) if len(pos_dt) > 0 else 2.5
        inset_x = min(med_r * 0.72, gw * 0.14)
        inset_y = min(med_r * 0.72, gh * 0.14)
        tgt_x0 = gx0 + inset_x
        tgt_y0 = gy0 + inset_y
        tgt_w = max(1.5, gw - 2.0 * inset_x)
        tgt_h = max(1.5, gh - 2.0 * inset_y)

        compiled: list[dict[str, Any]] = []
        H_im, W_im = dt.shape

        for st in raw_strokes:
            # Map template stroke into ref_size canvas coordinates
            mapped: list[tuple[float, float]] = []
            for px, py in st:
                mx = tgt_x0 + ((px - tx0) / tw) * tgt_w if tw > 1e-3 else (gx0 + 0.5 * gw)
                my = tgt_y0 + ((py - ty0) / th) * tgt_h if th > 1e-3 else (gy0 + 0.5 * gh)
                mapped.append((mx, my))

            # Resample smoothly (~10-20 points per stroke depending on length)
            seg_l = sum(math.hypot(mapped[i][0] - mapped[i - 1][0], mapped[i][1] - mapped[i - 1][1]) for i in range(1, len(mapped)))
            n_pts = max(4, min(22, int(round(seg_l / 4.5)) + 3))
            pts = _resample_2d(mapped, n_pts)

            # Gentle local DT ridge snapping (within <= 3px window) + width readout
            snapped = pts.copy()
            widths = np.zeros(len(pts), dtype=np.float32)
            search_r = 3
            for i in range(len(pts)):
                cx_i = int(round(pts[i, 0]))
                cy_i = int(round(pts[i, 1]))
                x_lo = max(0, cx_i - search_r)
                x_hi = min(W_im - 1, cx_i + search_r)
                y_lo = max(0, cy_i - search_r)
                y_hi = min(H_im - 1, cy_i + search_r)
                patch = dt[y_lo:y_hi + 1, x_lo:x_hi + 1]
                if patch.size > 0 and float(patch.max()) > 0.4:
                    by, bx = np.unravel_index(int(np.argmax(patch)), patch.shape)
                    best_x = float(x_lo + bx)
                    best_y = float(y_lo + by)
                    # Blend 45% toward local DT ridge so lines remain crisp and never zig-zag on serifs
                    snapped[i, 0] = 0.55 * pts[i, 0] + 0.45 * best_x
                    snapped[i, 1] = 0.55 * pts[i, 1] + 0.45 * best_y
                    widths[i] = float(patch[by, bx]) * 2.0
                else:
                    widths[i] = med_r * 1.8

            # Smooth snapped interior slightly to remove any 1px discretization jitter
            if len(snapped) >= 3:
                smooth = snapped.copy()
                smooth[1:-1] = 0.25 * snapped[:-2] + 0.50 * snapped[1:-1] + 0.25 * snapped[2:]
                snapped = smooth

            # Store normalized to tight glyph ink bbox [gx0..gx1, gy0..gy1] -> [0, 1] x [0, 1]
            pts_u01: list[list[float]] = []
            for i in range(len(snapped)):
                u = float(np.clip((snapped[i, 0] - gx0) / gw, 0.0, 1.0))
                v = float(np.clip((snapped[i, 1] - gy0) / gh, 0.0, 1.0))
                w_rel = float(np.clip(widths[i] / ref_size, 0.035, 0.16))
                pts_u01.append([u, v, w_rel])
            compiled.append({"pts_u01": pts_u01})

        self._aligned_cache[key] = compiled
        return compiled

    def render_printed_char(
        self,
        ch: str,
        font_name: str,
        font_size_px: int,
        origin_xy: tuple[float, float],
        *,
        start_time_ms: float = 0.0,
    ) -> dict[str, Any] | None:
        """Render one printed char at `origin_xy = (x_left, y_top)` and return:
            - `glyph_alpha`: uint8 (H_g, W_g) tight glyph alpha
            - `paste_xy`: (int x0, int y0) top-left on target canvas where `glyph_alpha` pastes
            - `bbox_px`: (x1, y1, x2, y2) exact tight ink bbox on target canvas
            - `advance_px`: horizontal cursor advance
            - `strokes`: aligned canonical-order pixel strokes `[x_px, y_px, width_px, t_ms]`
            - `end_time_ms`: float
        """
        if ch.isspace():
            return None

        font = self._get_pil_font(font_name, font_size_px)
        pad = max(8, font_size_px // 4)
        canvas_w = int(font_size_px * 2.2) + pad * 2
        canvas_h = int(font_size_px * 2.0) + pad * 2
        im = Image.new("L", (canvas_w, canvas_h), 0)
        ImageDraw.Draw(im).text((pad, pad), ch, fill=255, font=font)
        arr = np.asarray(im, dtype=np.uint8)
        ys, xs = np.where(arr > 20)
        if len(xs) == 0:
            return None

        gx0, gy0, gx1, gy1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        tight_alpha = arr[gy0:gy1 + 1, gx0:gx1 + 1]
        ox, oy = origin_xy
        # Paste position relative to PIL text draw anchor (pad, pad)
        paste_x = int(round(ox + (gx0 - pad)))
        paste_y = int(round(oy + (gy0 - pad)))
        gw = max(1.0, float(gx1 - gx0))
        gh = max(1.0, float(gy1 - gy0))
        bbox_px = (float(paste_x), float(paste_y), float(paste_x + gw), float(paste_y + gh))

        try:
            adv = float(font.getlength(ch))
        except Exception:
            adv = gw + font_size_px * 0.12

        compiled = self._compile_canonical_for_font(font_name, ch)
        strokes: list[dict[str, Any]] = []
        t_cur = float(start_time_ms)
        speed = max(240.0, font_size_px * 9.0)

        for st in compiled:
            pts_u01 = st["pts_u01"]
            if len(pts_u01) < 2:
                continue
            pts_px: list[list[float]] = []
            w_list: list[float] = []
            for i, (u, v, w_rel) in enumerate(pts_u01):
                px = paste_x + u * gw
                py = paste_y + v * gh
                w_px = max(1.0, w_rel * font_size_px)
                if i > 0:
                    ds = math.hypot(px - pts_px[-1][0], py - pts_px[-1][1])
                    t_cur += max(1.5, (ds / speed) * 1000.0)
                w_list.append(w_px)
                pts_px.append([round(px, 2), round(py, 2), round(w_px, 2), round(t_cur, 1)])
            strokes.append({
                "pen_state": "down",
                "base_width_px": round(float(np.mean(w_list)), 2),
                "start_time_ms": pts_px[0][3],
                "end_time_ms": pts_px[-1][3],
                "points": pts_px,
            })
            t_cur += 45.0

        return {
            "char": ch,
            "glyph_alpha": tight_alpha,
            "paste_xy": (paste_x, paste_y),
            "bbox_px": bbox_px,
            "advance_px": max(adv, gw * 0.95),
            "strokes": strokes,
            "end_time_ms": t_cur,
        }


_COMPILER_SINGLETON: PrintedStrokeCompiler | None = None


def get_printed_compiler() -> PrintedStrokeCompiler:
    global _COMPILER_SINGLETON
    if _COMPILER_SINGLETON is None:
        _COMPILER_SINGLETON = PrintedStrokeCompiler()
    return _COMPILER_SINGLETON
