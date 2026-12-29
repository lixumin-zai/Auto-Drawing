#!/usr/bin/env python3
"""Download and compile compact single-line stroke-order libraries into assets/stroke_libs/.

Downloads:
1. Make Me a Hanzi (`graphics.txt`, Arphic / LGPL open stroke-order medians for ~9,500 CJK chars)
   -> compiled to `assets/stroke_libs/hanzi_medians.json.gz` in normalized [0..1] top-left coords.
2. Hershey Single-Line Vector Fonts (`futural.jhf`, `scripts.jhf`, `cursive.jhf`, `rowmans.jhf`)
   -> compiled to `assets/stroke_libs/hershey_fonts.json` in normalized top-left coords with advance widths.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "assets" / "stroke_libs"

HANZI_URLS = [
    "https://raw.githubusercontent.com/skishore/makemeahanzi/master/graphics.txt",
    "https://cdn.jsdelivr.net/gh/skishore/makemeahanzi@master/graphics.txt",
]

HOLOGRAPH_DATA_URL = (
    "https://github.com/Feynman724/holograph/releases/download/data-v1/holograph-data-v1.tar.gz"
)
HOLOGRAPH_DIR = ROOT / "assets" / "holograph"

HOLOGRAPH_DATA_URL = "https://github.com/Feynman724/holograph/releases/download/data-v1/holograph-data-v1.tar.gz"
HOLOGRAPH_DIR = ROOT / "assets" / "holograph"

HERSHEY_SOURCES: dict[str, list[str]] = {
    "futural": [
        "https://raw.githubusercontent.com/kamalmostafa/hershey-fonts/master/hershey-fonts/futural.jhf",
        "https://cdn.jsdelivr.net/gh/kamalmostafa/hershey-fonts@master/hershey-fonts/futural.jhf",
    ],
    "scripts": [
        "https://raw.githubusercontent.com/kamalmostafa/hershey-fonts/master/hershey-fonts/scripts.jhf",
        "https://cdn.jsdelivr.net/gh/kamalmostafa/hershey-fonts@master/hershey-fonts/scripts.jhf",
    ],
    "cursive": [
        "https://raw.githubusercontent.com/kamalmostafa/hershey-fonts/master/hershey-fonts/cursive.jhf",
        "https://cdn.jsdelivr.net/gh/kamalmostafa/hershey-fonts@master/hershey-fonts/cursive.jhf",
    ],
    "rowmans": [
        "https://raw.githubusercontent.com/kamalmostafa/hershey-fonts/master/hershey-fonts/rowmans.jhf",
        "https://cdn.jsdelivr.net/gh/kamalmostafa/hershey-fonts@master/hershey-fonts/rowmans.jhf",
    ],
}


def fetch_bytes(urls: list[str], label: str, timeout: int = 60) -> bytes:
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[download] {label} <- {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "auto-draw-studio/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            print(f"[ok] {label}: {len(data):,} bytes")
            return data
        except Exception as exc:
            last_err = exc
            print(f"[warn] failed {url}: {exc}", file=sys.stderr)
    raise RuntimeError(f"Unable to download {label}: {last_err}")


def compile_hanzi(raw_bytes: bytes) -> dict[str, list[list[list[float]]]]:
    """Convert Make Me a Hanzi graphics.txt medians into normalized [0..1] top-left coordinates.

    Make Me a Hanzi coordinate system:
      x in [0, 1024] left->right
      y in [-124, 900] bottom->top (transform in SVG is scale(1, -1) translate(0, -900))
    Mapping to top-left [0, 1] x [0, 1]:
      nx = round(x / 1024.0, 4)
      ny = round((900.0 - y) / 1024.0, 4)
    """
    table: dict[str, list[list[list[float]]]] = {}
    for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        ch = obj.get("character")
        medians = obj.get("medians")
        if not ch or not isinstance(medians, list):
            continue
        strokes: list[list[list[float]]] = []
        for stroke in medians:
            pts: list[list[float]] = []
            for pt in stroke:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    nx = round(float(pt[0]) / 1024.0, 4)
                    ny = round((900.0 - float(pt[1])) / 1024.0, 4)
                    pts.append([nx, ny])
            if len(pts) >= 2:
                strokes.append(pts)
            elif len(pts) == 1:
                # Single-point dot -> tiny short stroke so renderers always have >=2 pts
                x0, y0 = pts[0]
                strokes.append([[x0, y0], [round(x0 + 0.015, 4), round(y0 + 0.015, 4)]])
        if strokes:
            table[ch] = strokes
    return table


def parse_jhf(text: str) -> dict[str, dict[str, object]]:
    """Parse standard Hershey .jhf file (ASCII 32..126) into normalized glyph strokes.

    JHF format:
    Each glyph starts with 5-char glyph id, 3-char vertex count (including left/right bounds pair),
    then pairs of chars encoded relative to 'R' (ASCII 82).
    First pair is (left_x, right_x). Subsequent pairs are (x, y) vertices, with ' R' meaning pen-up.
    Note: long glyphs may wrap across multiple lines!
    """
    lines = text.splitlines()
    records: list[str] = []
    for raw in lines:
        if not raw:
            continue
        # A new glyph record begins with 5 digits/spaces + 3 digits/spaces where chars 5:8 is an int
        if len(raw) >= 10 and raw[:5].strip().isdigit() and raw[5:8].strip().isdigit():
            records.append(raw)
        elif records:
            records[-1] += raw

    # First pass to collect raw strokes & global vertical metrics for ASCII 32..126
    raw_glyphs: dict[str, tuple[int, int, list[list[tuple[int, int]]]]] = {}
    all_ys: list[int] = []
    for idx, rec in enumerate(records):
        ascii_code = 32 + idx
        if ascii_code > 126:
            break
        ch = chr(ascii_code)
        try:
            n_pairs = int(rec[5:8].strip())
        except ValueError:
            continue
        payload = rec[8:]
        if len(payload) < 2:
            continue
        left_x = ord(payload[0]) - ord("R")
        right_x = ord(payload[1]) - ord("R")
        strokes: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []
        pair_count = min(n_pairs - 1, (len(payload) - 2) // 2)
        for p in range(pair_count):
            c1 = payload[2 + 2 * p]
            c2 = payload[2 + 2 * p + 1]
            if c1 == " " and c2 == "R":
                if len(current) >= 2:
                    strokes.append(current)
                elif len(current) == 1:
                    x0, y0 = current[0]
                    strokes.append([(x0, y0), (x0 + 1, y0 + 1)])
                current = []
                continue
            vx = ord(c1) - ord("R")
            vy = ord(c2) - ord("R")
            current.append((vx, vy))
            all_ys.append(vy)
        if len(current) >= 2:
            strokes.append(current)
        elif len(current) == 1:
            x0, y0 = current[0]
            strokes.append([(x0, y0), (x0 + 1, y0 + 1)])
        raw_glyphs[ch] = (left_x, right_x, strokes)

    # Hershey standard vertical bounds: cap top ~ -12, baseline ~ +9, descender ~ +16, total em ~ 32
    # Compute robust cap/baseline from uppercase 'H' or 'A' if available, else fallback to -12..+16
    cap_top = -12.0
    baseline = 9.0
    if "H" in raw_glyphs and raw_glyphs["H"][2]:
        h_ys = [y for st in raw_glyphs["H"][2] for _, y in st]
        if h_ys:
            cap_top = float(min(h_ys))
            baseline = float(max(h_ys))
    # Map cap_top -> y=0.18, baseline -> y=0.80 so em height = (baseline - cap_top) / 0.62
    cap_height = max(8.0, baseline - cap_top)
    em = cap_height / 0.62
    y_zero = cap_top - 0.18 * em

    out: dict[str, dict[str, object]] = {}
    for ch, (left_x, right_x, strokes) in raw_glyphs.items():
        adv = max(0.25, round((right_x - left_x) / em, 4))
        norm_strokes: list[list[list[float]]] = []
        for st in strokes:
            pts = [[round((x - left_x) / em, 4), round((y - y_zero) / em, 4)] for x, y in st]
            norm_strokes.append(pts)
        out[ch] = {
            "advance": adv,
            "strokes": norm_strokes,
        }
    return out


HOLOGRAPH_DATA_URL = (
    "https://github.com/Feynman724/holograph/releases/download/data-v1/holograph-data-v1.tar.gz"
)
HOLOGRAPH_DIR = ROOT / "assets" / "holograph"


def download_holograph_neural_pack(force: bool = False) -> None:
    """Download & unpack 15 neural SDT preset hands + 229 cleaned MathWriting math symbols (CC BY-NC-SA 4.0)."""
    import tarfile

    marker = HOLOGRAPH_DIR / "data" / "p3" / "preset_neat" / "gen.pkl"
    if marker.is_file() and not force:
        print(f"[skip] Holograph neural presets already present at {HOLOGRAPH_DIR / 'data'}")
        return
    HOLOGRAPH_DIR.mkdir(parents=True, exist_ok=True)
    tgz_path = HOLOGRAPH_DIR / "holograph-data-v1.tar.gz"
    raw = fetch_bytes([HOLOGRAPH_DATA_URL], "Holograph 15 neural preset hands + MathWriting (~201 MB)", timeout=240)
    tgz_path.write_bytes(raw)
    print(f"[extract] unpacking {tgz_path} ...")
    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(HOLOGRAPH_DIR)
    tgz_path.unlink(missing_ok=True)
    print(f"[saved] neural preset hands unpacked to {HOLOGRAPH_DIR / 'data'}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv
    if "--no-neural" not in sys.argv:
        download_holograph_neural_pack(force=force)

    # 1. Hanzi stroke-order medians
    hanzi_path = OUT_DIR / "hanzi_medians.json.gz"
    if not hanzi_path.exists() or "--force" in sys.argv:
        raw_hanzi = fetch_bytes(HANZI_URLS, "Make Me a Hanzi graphics.txt", timeout=90)
        hanzi_table = compile_hanzi(raw_hanzi)
        with gzip.open(hanzi_path, "wt", encoding="utf-8", compresslevel=6) as fh:
            json.dump(hanzi_table, fh, ensure_ascii=False, separators=(",", ":"))
        print(
            f"[saved] {hanzi_path} ({len(hanzi_table):,} CJK chars, "
            f"{hanzi_path.stat().st_size / 1024 / 1024:.2f} MB)"
        )
    else:
        print(f"[skip] {hanzi_path} already exists")

    # 2. Hershey single-line fonts
    hershey_path = OUT_DIR / "hershey_fonts.json"
    if not hershey_path.exists() or "--force" in sys.argv:
        fonts: dict[str, dict[str, dict[str, object]]] = {}
        for name, urls in HERSHEY_SOURCES.items():
            try:
                raw = fetch_bytes(urls, f"Hershey {name}.jhf", timeout=45)
                parsed = parse_jhf(raw.decode("ascii", errors="ignore"))
                if len(parsed) >= 80:
                    fonts[name] = parsed
                    print(f"[parsed] Hershey {name}: {len(parsed)} ASCII glyphs")
            except Exception as exc:
                print(f"[warn] skipping Hershey {name}: {exc}", file=sys.stderr)
        if fonts:
            hershey_path.write_text(
                json.dumps(fonts, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            print(
                f"[saved] {hershey_path} ({len(fonts)} fonts, "
                f"{hershey_path.stat().st_size / 1024:.1f} KB)"
            )
        else:
            print("[warn] no Hershey fonts downloaded; built-in ASCII stroke table will be used")
    else:
        print(f"[skip] {hershey_path} already exists")

    # 3. Optional / Recommended Holograph 15 Neural Preset Hands + MathWriting 229 real symbols (CC BY-NC-SA 4.0)
    if "--no-neural" not in sys.argv:
        p3_dir = HOLOGRAPH_DIR / "data" / "p3"
        if not p3_dir.is_dir() or "--force" in sys.argv:
            import tarfile
            HOLOGRAPH_DIR.mkdir(parents=True, exist_ok=True)
            tar_path = HOLOGRAPH_DIR / "holograph-data-v1.tar.gz"
            print(f"[download] Holograph 15 neural hands + MathWriting (~201 MB) <- {HOLOGRAPH_DATA_URL}")
            urllib.request.urlretrieve(HOLOGRAPH_DATA_URL, tar_path)
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(HOLOGRAPH_DIR)
            tar_path.unlink(missing_ok=True)
            hands = sorted(d.name for d in p3_dir.iterdir() if d.is_dir() and d.name.startswith("preset_"))
            print(f"[saved] {p3_dir} ({len(hands)} neural preset hands + MathWriting symbols)")
        else:
            print(f"[skip] {p3_dir} already exists")

    # 3. Optional neural multi-draft preset hands + MathWriting real symbols (CC BY-NC-SA 4.0)
    if "--no-neural" not in sys.argv:
        p3_dir = HOLOGRAPH_DIR / "data" / "p3"
        if not p3_dir.is_dir() or "--force" in sys.argv:
            import tarfile
            HOLOGRAPH_DIR.mkdir(parents=True, exist_ok=True)
            tar_path = HOLOGRAPH_DIR / "holograph-data-v1.tar.gz"
            print(f"[download] Holograph 15 preset neural hands + MathWriting (~201 MB) <- {HOLOGRAPH_DATA_URL}")
            urllib.request.urlretrieve(HOLOGRAPH_DATA_URL, tar_path)
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(HOLOGRAPH_DIR)
            tar_path.unlink(missing_ok=True)
            hands = sorted(d.name for d in p3_dir.iterdir() if d.is_dir()) if p3_dir.is_dir() else []
            print(f"[saved] {p3_dir} ({len(hands)} neural preset hands + MathWriting symbols)")
        else:
            print(f"[skip] {p3_dir} already exists")


if __name__ == "__main__":
    main()
