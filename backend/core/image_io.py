"""Image loading, EXIF normalization, data-URL encoding/decoding, and dotenv loading."""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import re
from PIL import Image, ImageOps

_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.*)$", re.DOTALL)


def load_dotenv_files(root_dir: Path | None = None) -> None:
    """Load backend/.env and repo .env into os.environ without overwriting existing env vars."""
    root = root_dir or Path(__file__).resolve().parents[2]
    for candidate in (root / "backend" / ".env", root / ".env"):
        if not candidate.is_file():
            continue
        try:
            for raw in candidate.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("\"'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            continue


def normalize_exif_orientation(img: Image.Image) -> Image.Image:
    try:
        return ImageOps.exif_transpose(img)
    except Exception:
        return img


def load_image_from_data_url_or_path(source: str) -> Image.Image:
    """Load a PIL Image from either a data:image/...;base64,... string or a local file path."""
    s = (source or "").strip()
    m = _DATA_URL_RE.match(s)
    if m:
        raw = base64.b64decode(m.group(2))
        img = Image.open(io.BytesIO(raw))
        return normalize_exif_orientation(img)
    p = Path(s)
    if p.is_file():
        img = Image.open(p)
        return normalize_exif_orientation(img)
    raise ValueError(f"Invalid image source (not a data URL or existing file): {s[:80]}")


def image_to_base64_jpeg(img: Image.Image, max_side: int = 1600, quality: int = 88) -> str:
    work = img.convert("RGB")
    w, h = work.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        work = work.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample=Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")
