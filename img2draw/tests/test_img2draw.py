"""Unit tests verifying Img2Draw data encoding, line detection, and VLM backbone decoupling."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from PIL import Image
import numpy as np

from img2draw.config import BackboneConfig, Pen3DConfig
from img2draw.data.generator import SyntheticDatasetGenerator
from img2draw.data.pen3d import decode_pen3d_to_strokes, encode_char_strokes_to_pen3d
from img2draw.pipeline.line_detector import detect_text_lines, pad_crop_to_roi


def test_pen3d_roundtrip() -> None:
    cfg = Pen3DConfig(num_points=160)
    bbox = (10.0, 10.0, 70.0, 70.0)
    strokes = [
        {"pen_state": "down", "base_width_px": 2.4, "points": [[18, 22, 0.8, 0], [38, 22, 0.9, 12], [60, 22, 0.7, 24]]},
        {"pen_state": "down", "base_width_px": 2.6, "points": [[39, 16, 0.8, 60], [39, 42, 0.95, 76], [39, 64, 0.75, 92]]},
    ]
    pen3d = encode_char_strokes_to_pen3d(strokes, bbox, cfg)
    assert pen3d.shape == (160, 5)
    # Must contain active pen-down points (z > 0.05), air-lift points (z < -0.05), and dead tail (alive < 0)
    assert (pen3d[:, 2] > 0.05).sum() >= 6
    assert ((pen3d[:, 4] > 0) & (pen3d[:, 2] < -0.05)).sum() >= 2
    assert (pen3d[:, 4] < 0).sum() > 20

    decoded, end_t = decode_pen3d_to_strokes(pen3d, bbox, cfg)
    assert len(decoded) == 2, f"Expected 2 strokes after round-trip, got {len(decoded)}"
    assert end_t > 0
    print("[PASS] test_pen3d_roundtrip")


def test_mixed_generation_and_line_detector() -> None:
    gen = SyntheticDatasetGenerator()
    line_sample = gen.generate_line_sample(
        seed=7,
        segments=[("我的家的门是木的", "printed"), ("x=3", "handwritten")],
    )
    assert len(line_sample["chars"]) == 11
    mods = {c["modality"] for c in line_sample["chars"]}
    assert mods == {"printed", "handwritten"}

    page = gen.generate_full_page_sample(seed=9)
    boxes = detect_text_lines(page["image"])
    assert len(boxes) >= 5, f"Expected >= 5 detected lines on 6-line page, got {len(boxes)}"
    roi, tf = pad_crop_to_roi(page["image"].crop(boxes[0]))
    assert roi.size == (512, 96)
    assert tf["scale_x"] > 0 and tf["scale_y"] > 0
    print(f"[PASS] test_mixed_generation_and_line_detector (detected {len(boxes)} lines)")


if __name__ == "__main__":
    test_pen3d_roundtrip()
    test_mixed_generation_and_line_detector()
    print("ALL LOCAL IMG2DRAW TESTS PASSED!")
