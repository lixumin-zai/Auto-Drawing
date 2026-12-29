#!/usr/bin/env python3
"""Generate all 3 built-in Auto-Draw demo outputs (composite, masks, trajectories, meta, ZIP) into demo_out/."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from demos import build_demo_scenario
from engine.exporters import export_bundle_to_dir
from engine.renderer import render_draw_document


def main() -> None:
    out_root = ROOT / "demo_out"
    for demo_id in ("exam_answer_and_grade", "text_formula_note", "query_synth_dataset"):
        t0 = time.perf_counter()
        doc, base_img = build_demo_scenario(demo_id, complexity="rich")
        res = render_draw_document(doc, base_image=base_img)
        paths = export_bundle_to_dir(res, out_root / demo_id, include_zip=True)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        print(
            f"[demo] {demo_id}: {len(res.layer_metas)} layers, {len(res.trajectories)} strokes, "
            f"{sum(len(s.points_px) for s in res.trajectories)} pts, "
            f"duration={res.total_duration_ms:.0f}ms, render={elapsed_ms}ms, "
            f"audit_passed={res.audit.passed} (err={res.audit.error_count}, warn={res.audit.warning_count})"
        )
        print(f"       compare={paths['preview_compare']}")


if __name__ == "__main__":
    main()
