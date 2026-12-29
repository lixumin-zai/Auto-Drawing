"""Comprehensive backend unit, trajectory, compositor, exporter, FastAPI, and mock-VLM Harness tests."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from PIL import Image
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from demos import build_demo_scenario, create_synthetic_exam_sheet
from engine.exporters import (
    build_mask_labeling_grounding_exports,
    build_trajectories_payload,
    build_trajectories_svg,
    export_bundle_to_dir,
    export_bundle_to_zip_bytes,
)
from engine.formula_layout import layout_text_in_box
from engine.ir import DrawDocument, DrawLayer
from engine.layout_analyzer import detect_writing_zones
from engine.renderer import render_draw_document
from engine.stroke_lib import get_stroke_library
from engine.svg_rough import PRIMITIVE_CATALOG, generate_primitive_strokes, parse_svg_to_strokes
from harness import run_auto_draw_harness
import main as api_main


class TestStrokeLibraryAndFormula(unittest.TestCase):
    def test_stroke_library_cjk_ascii_symbols(self) -> None:
        lib = get_stroke_library()
        stats = lib.stats()
        self.assertGreater(stats["hanzi_count"], 9000)
        self.assertGreaterEqual(len(stats["hershey_fonts"]), 3)

        g_zh = lib.get_glyph("解")
        self.assertTrue(g_zh.source.startswith("neural_") or g_zh.source == "hanzi_median")
        self.assertGreaterEqual(len(g_zh.strokes), 6)

        g_en = lib.get_glyph("A", hershey_font="futural")
        self.assertTrue(g_en.source.startswith("neural_") or g_en.source.startswith("hershey_"))
        self.assertGreaterEqual(len(g_en.strokes), 1)

        g_sym = lib.get_glyph("∠")
        self.assertIn(g_sym.source, ("mathwriting_real", "symbol_lib"))
        self.assertGreaterEqual(len(g_sym.strokes), 1)

        g_circ = lib.get_glyph("③")
        self.assertEqual(g_circ.source, "symbol_composed")
        self.assertGreaterEqual(len(g_circ.strokes), 2)

    def test_lightweight_formula_layout_zero_latex(self) -> None:
        placed, fs = layout_text_in_box(
            "解：x = \\frac{-b ± \\sqrt{b^2 - 4ac}}{2a}，∠C = 90°",
            bbox_px=(50, 50, 750, 220),
            font_size_px=36,
        )
        self.assertGreater(len(placed), 15)
        self.assertGreaterEqual(fs, 16.0)
        sources = {g.source for g in placed}
        self.assertIn("formula_bar", sources)
        self.assertIn("formula_radical", sources)
        self.assertTrue(any(s.startswith("neural_") or s == "hanzi_median" for s in sources))


class TestSvgPrimitivesAndRenderer(unittest.TestCase):
    def test_svg_parser_and_all_primitives(self) -> None:
        svg = '<svg viewBox="0 0 200 100"><rect x="5" y="5" width="60" height="40"/><circle cx="140" cy="50" r="30"/><path d="M 10 80 Q 80 60 150 85"/></svg>'
        strokes = parse_svg_to_strokes(svg, bbox_px=(100, 100, 500, 300))
        self.assertGreaterEqual(len(strokes), 6)
        for prim in PRIMITIVE_CATALOG:
            pts_in = [(120.0, 140.0), (260.0, 180.0), (320.0, 120.0)]
            p_strokes = generate_primitive_strokes(prim, bbox_px=(100, 100, 350, 240), points_px=pts_in)
            self.assertGreaterEqual(len(p_strokes), 1, f"primitive {prim} produced 0 strokes")

    def test_all_three_demo_modes_and_trajectories(self) -> None:
        for demo_id in ("exam_answer_and_grade", "text_formula_note", "query_synth_dataset"):
            doc, base_img = build_demo_scenario(demo_id)
            res = render_draw_document(doc, base_image=base_img)
            self.assertEqual(res.composite_image.size, (doc.width, doc.height))
            self.assertGreater(len(res.trajectories), 15)
            self.assertGreater(int((res.all_mask_u8 > 0).sum()), 500)
            self.assertTrue(res.audit.passed, f"{demo_id} failed audit: {res.audit.issues}")

            # Verify strict trajectory timing & ML sequence format
            traj = build_trajectories_payload(res)
            self.assertEqual(traj["total_strokes"], len(res.trajectories))
            self.assertGreater(len(traj["ml_sequence_norm"]), 100)
            last_t = -1.0
            for st in res.trajectories:
                self.assertGreaterEqual(st.start_time_ms, last_t - 0.5)
                self.assertGreaterEqual(st.end_time_ms, st.start_time_ms)
                last_t = st.end_time_ms
                self.assertEqual(len(st.points_px), len(st.points_norm))

            svg_out = build_trajectories_svg(res)
            self.assertIn("<svg", svg_out)
            self.assertIn("data-stroke-index=", svg_out)

    def test_perspective_warp_and_exporters(self) -> None:
        doc = DrawDocument(
            document_id="persp_test",
            mode="text-to-handwriting",
            width=640,
            height=480,
            paper_preset="blank_white",
            layers=[
                DrawLayer(
                    layer_id="tilted_txt",
                    kind="text",
                    text="透视测试 123",
                    bbox_norm=[120, 180, 820, 360],
                    perspective_quad_norm=[[150, 160], [840, 210], [800, 380], [110, 340]],
                )
            ],
        )
        res = render_draw_document(doc)
        self.assertTrue(res.audit.passed)
        g_proj, g_ann = build_mask_labeling_grounding_exports(res, embed_image_data_url=False)
        self.assertEqual(g_proj["task"], "grounding")
        self.assertEqual(g_ann["task"], "referring_segmentation")
        self.assertGreaterEqual(len(g_ann["images"][0]["elements"]), 1)

        with tempfile.TemporaryDirectory() as td:
            paths = export_bundle_to_dir(res, Path(td), include_zip=True)
            self.assertTrue(Path(paths["composite"]).is_file())
            self.assertTrue(Path(paths["trajectories_json"]).is_file())
            self.assertTrue(Path(paths["trajectories_svg"]).is_file())
            self.assertTrue(Path(paths["all_mask"]).is_file())
            self.assertTrue(Path(paths["grounding_project"]).is_file())
            self.assertTrue(Path(paths["zip"]).is_file())
            with zipfile.ZipFile(io.BytesIO(export_bundle_to_zip_bytes(res)), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("composite.png", names)
                self.assertIn("trajectories.json", names)
                self.assertIn("masks/all_handwriting.png", names)
                self.assertIn("exports/grounding_project.json", names)

    def test_detect_writing_zones_on_exam_sheet(self) -> None:
        exam = create_synthetic_exam_sheet()
        info = detect_writing_zones(exam, bbox_norm=[50, 100, 950, 420])
        self.assertGreaterEqual(info["zone_count"], 2)
        zone_types = {z["zone_type"] for z in info["zones"]}
        self.assertIn("blank_line", zone_types)


class TestFastAPIAndMockHarness(unittest.TestCase):
    def test_fastapi_endpoints(self) -> None:
        client = TestClient(api_main.app)
        r_health = client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_presets = client.get("/api/presets")
        self.assertEqual(r_presets.status_code, 200)
        self.assertIn("student_neat", r_presets.json()["writer_profiles"])

        r_demo = client.get("/api/draw/demo/text_formula_note?complexity=rich")
        self.assertEqual(r_demo.status_code, 200)
        demo_data = r_demo.json()
        self.assertGreater(demo_data["trajectories"]["total_strokes"], 20)
        self.assertTrue(demo_data["composite_image"].startswith("data:image/png;base64,"))
        self.assertTrue(demo_data["audit"]["passed"])

        r_simple = client.get("/api/draw/demo/exam_answer_and_grade?complexity=simple")
        self.assertEqual(r_simple.status_code, 200)
        self.assertLess(len(r_simple.json()["document"]["layers"]), 12)

        r_txt = client.post("/api/draw/text", json={"text": "测试手写 x^2 + y^2 = r^2", "paper_preset": "grid_paper"})
        self.assertEqual(r_txt.status_code, 200)
        self.assertTrue(r_txt.json()["audit"]["passed"])

        r_zip = client.post("/api/draw/export-zip", json={"document": demo_data["document"]})
        self.assertEqual(r_zip.status_code, 200)
        self.assertEqual(r_zip.headers["content-type"], "application/zip")

    def test_closed_loop_harness_with_mock_vlm(self) -> None:
        exam = create_synthetic_exam_sheet()
        turn_counter = {"n": 0}

        async def mock_vlm(messages: list[dict], tools: list[dict]) -> dict:
            turn_counter["n"] += 1
            n = turn_counter["n"]
            if n == 1:
                return {
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 180, "prompt_tokens_details": {"cached_tokens": 400}},
                    "choices": [{
                        "message": {
                            "content": "先规划任务并写入答案与打勾",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "plan_draw_task", "arguments": json.dumps({"mode": "image-annotate", "writer_profile": "student_neat"})}},
                                {"id": "c2", "type": "function", "function": {"name": "upsert_text_layer", "arguments": json.dumps({"layer_id": "a1", "text": "3", "bbox_norm": [475, 118, 575, 152], "pen_preset": "gel_blue"})}},
                                {"id": "c3", "type": "function", "function": {"name": "upsert_primitive_layer", "arguments": json.dumps({"layer_id": "t1", "primitive": "checkmark", "bbox_norm": [912, 112, 975, 162], "pen_preset": "gel_red", "allow_overlap_printed": True})}},
                                {"id": "c4", "type": "function", "function": {"name": "render_and_verify", "arguments": "{}"}},
                            ],
                        }
                    }],
                }
            # Turn 2: confirm visual review & finish
            return {
                "usage": {"prompt_tokens": 1600, "completion_tokens": 90, "prompt_tokens_details": {"cached_tokens": 1000}},
                "choices": [{
                    "message": {
                        "content": "三联自检图准确，确认完成。",
                        "tool_calls": [
                            {"id": "c5", "type": "function", "function": {"name": "confirm_visual_review", "arguments": json.dumps({"preview_revision": 3, "note": "位置精准无压字，轨迹完整。"})}},
                            {"id": "c6", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "已完成作答与红笔打勾"})}},
                        ],
                    }
                }],
            }

        res = asyncio.run(
            run_auto_draw_harness(
                instruction="填写第1题并红笔打勾",
                mode="image-annotate",
                base_image=exam,
                max_turns=4,
                llm_caller=mock_vlm,
            )
        )
        self.assertEqual(res["stop_reason"], "finished")
        self.assertTrue(res["finished"])
        self.assertTrue(res["audit"]["passed"])
        self.assertGreater(res["trajectories"]["total_strokes"], 1)
        self.assertGreater(res["cost"]["total_cost"], 0.0)


if __name__ == "__main__":
    unittest.main()
