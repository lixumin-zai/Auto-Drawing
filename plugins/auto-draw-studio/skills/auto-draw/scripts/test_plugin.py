"""End-to-end tests for the $auto-draw deterministic Agent plugin CLI."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent / "run.py"
ROOT = SCRIPT.parents[4]


def run_cli(*args: str, expect_ok: bool = True) -> dict:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--project-root", str(ROOT)],
        capture_output=True,
        text=True,
    )
    if expect_ok and proc.returncode != 0:
        raise AssertionError(f"CLI failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout)


class TestAutoDrawPluginCLI(unittest.TestCase):
    def test_full_plugin_workflow_and_visual_guardrail(self) -> None:
        chk = run_cli("check")
        self.assertTrue(chk["ok"])
        self.assertGreater(chk["stroke_library"]["hanzi_count"], 9000)

        with tempfile.TemporaryDirectory() as td:
            sess = Path(td) / "sess_text"
            init_res = run_cli("init", "--mode", "text-to-handwriting", "-o", str(sess), "--title", "插件端到端测试")
            self.assertTrue(init_res["ok"])

            t1 = run_cli(
                "tool", str(sess), "--name", "upsert_text_layer",
                "--args", json.dumps({"layer_id": "l1", "text": "勾股定理：a^2 + b^2 = c^2", "bbox_norm": [120, 120, 880, 260]}),
            )
            self.assertTrue(t1["ok"])

            t2 = run_cli(
                "tool", str(sess), "--name", "upsert_primitive_layer",
                "--args", json.dumps({"layer_id": "m1", "primitive": "checkmark", "bbox_norm": [820, 140, 900, 220], "pen_preset": "gel_red"}),
            )
            self.assertTrue(t2["ok"])

            # Guardrail: finish before render_and_verify & confirm_visual_review must fail!
            bad_fin = run_cli("tool", str(sess), "--name", "finish", "--args", '{"summary":"early"}', expect_ok=False)
            self.assertFalse(bad_fin["ok"])

            rv = run_cli("tool", str(sess), "--name", "render_and_verify", "--args", "{}")
            self.assertTrue(rv["ok"])
            rev = rv["data"]["preview_revision"]
            self.assertTrue(Path(rv["visual_path"]).is_file())

            cfm = run_cli(
                "tool", str(sess), "--name", "confirm_visual_review",
                "--args", json.dumps({"preview_revision": rev, "note": "已审图，字迹自然无压字，轨迹完整。"}),
            )
            self.assertTrue(cfm["ok"])

            fin = run_cli("tool", str(sess), "--name", "finish", "--args", '{"summary":"完成插件端到端合成"}')
            self.assertTrue(fin["ok"])

            rev_info = run_cli("review", str(sess))
            self.assertTrue(rev_info["finished"])
            self.assertGreater(rev_info["total_strokes"], 10)

            exp = run_cli("export", str(sess))
            self.assertTrue(exp["ok"])
            self.assertTrue(Path(exp["paths"]["trajectories_json"]).is_file())
            self.assertTrue(Path(exp["paths"]["all_mask"]).is_file())
            self.assertTrue(Path(exp["paths"]["zip"]).is_file())


if __name__ == "__main__":
    unittest.main()
