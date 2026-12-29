#!/usr/bin/env python3
"""Deterministic session CLI for Current-Agent-Driven Auto-Draw ($auto-draw).

Never invokes external LLM APIs. Automatically re-executes inside `<project-root>/backend/.venv/bin/python`
when available, matching Grounding Studio plugin conventions.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any


def _find_project_root(explicit: str | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    if os.getenv("AUTODRAW_STUDIO_ROOT"):
        candidates.append(Path(os.environ["AUTODRAW_STUDIO_ROOT"]).expanduser().resolve())
    candidates.append(Path.cwd().resolve())
    here = Path(__file__).resolve()
    for p in here.parents:
        candidates.append(p)
    for c in candidates:
        if (c / "backend" / "session.py").is_file() and (c / "backend" / "engine" / "renderer.py").is_file():
            return c
    raise RuntimeError("Could not locate Auto-Draw Studio project root. Pass --project-root or set AUTODRAW_STUDIO_ROOT.")


def _maybe_reexec_venv(root: Path) -> None:
    if os.environ.get("AUTODRAW_VENV_REEXEC") == "1":
        return
    venv_py = root / "backend" / ".venv" / "bin" / "python"
    if venv_py.is_file() and Path(sys.executable).resolve() != venv_py.resolve():
        env = dict(os.environ)
        env["AUTODRAW_VENV_REEXEC"] = "1"
        os.execve(str(venv_py), [str(venv_py), *sys.argv], env)


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main() -> None:
    # Pre-scan --project-root before importing backend packages so we can hop into .venv seamlessly
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--project-root", default=None)
    known, _ = pre.parse_known_args()
    root = _find_project_root(known.project_root)
    _maybe_reexec_venv(root)

    backend_dir = root / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    from engine.stroke_lib import get_stroke_library
    from session import AutoDrawSession, TOOL_NAMES

    parser = argparse.ArgumentParser(description="Auto-Draw Studio deterministic Agent Skill CLI ($auto-draw)")
    parser.add_argument("--project-root", default=None, help="Path to Auto-Draw Studio repo")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Check Python environment and offline stroke libraries")
    p_check.add_argument("--project-root", default=None)

    p_init = sub.add_parser("init", help="Initialize a new Auto-Draw session directory")
    p_init.add_argument("--image", default=None, help="Optional base image path (Mode A / C)")
    p_init.add_argument("--mode", choices=["image-annotate", "text-to-handwriting", "query-synth"], default=None)
    p_init.add_argument("--output-dir", "-o", required=True, help="Session directory path")
    p_init.add_argument("--title", default="Auto-Draw Session")
    p_init.add_argument("--writer-profile", default="student_neat")
    p_init.add_argument("--paper-preset", default="lined_paper")
    p_init.add_argument("--width", type=int, default=1050)
    p_init.add_argument("--height", type=int, default=1400)
    p_init.add_argument("--seed", type=int, default=42)
    p_init.add_argument("--project-root", default=None)

    p_tool = sub.add_parser("tool", help="Execute one deterministic Auto-Draw tool against a session")
    p_tool.add_argument("session_dir", help="Session directory")
    p_tool.add_argument("--name", required=True, choices=list(TOOL_NAMES))
    p_tool.add_argument("--args", default=None, help="Inline JSON arguments")
    p_tool.add_argument("--args-file", default=None, help="Path to JSON arguments file")
    p_tool.add_argument("--project-root", default=None)

    p_rev = sub.add_parser("review", help="Inspect current session state, audit report, and trajectory stats")
    p_rev.add_argument("session_dir", help="Session directory")
    p_rev.add_argument("--project-root", default=None)

    p_exp = sub.add_parser("export", help="Export composite image, masks, trajectories, meta, and ZIP bundle")
    p_exp.add_argument("session_dir", help="Session directory")
    p_exp.add_argument("--output-dir", "-o", default=None, help="Export directory (default: <session_dir>/export)")
    p_exp.add_argument("--no-zip", action="store_true")
    p_exp.add_argument("--project-root", default=None)

    args = parser.parse_args()

    if args.cmd == "check":
        stats = get_stroke_library().stats()
        _print_json({
            "ok": True,
            "plugin": "auto-draw-studio",
            "version": "0.1.0",
            "project_root": str(root),
            "python": sys.executable,
            "tools": list(TOOL_NAMES),
            "stroke_library": stats,
        })
        return

    if args.cmd == "init":
        sess_dir = Path(args.output_dir).expanduser().resolve()
        img_path = str(Path(args.image).expanduser().resolve()) if args.image else None
        mode = args.mode or ("image-annotate" if img_path else "text-to-handwriting")
        from engine.ir import DrawDocument

        doc = DrawDocument(
            document_id=sess_dir.name,
            mode=mode,  # type: ignore[arg-type]
            title=args.title,
            width=args.width,
            height=args.height,
            paper_preset=args.paper_preset,
            writer_profile=args.writer_profile,
            seed=args.seed,
        )
        sess = AutoDrawSession(document=doc, base_image_path=img_path, work_dir=sess_dir)
        sess.save_state(sess_dir)
        _print_json({
            "ok": True,
            "session_dir": str(sess_dir),
            "mode": sess.document.mode,
            "width": sess.document.width,
            "height": sess.document.height,
            "base_image_path": sess.base_image_path,
        })
        return

    if args.cmd == "tool":
        sess_dir = Path(args.session_dir).expanduser().resolve()
        sess = AutoDrawSession.load_state(sess_dir)
        if args.args_file:
            tool_args = json.loads(Path(args.args_file).read_text(encoding="utf-8"))
        elif args.args:
            tool_args = json.loads(args.args)
        else:
            tool_args = {}
        out = sess.execute_tool(args.name, tool_args)
        out.pop("visual_image", None)
        sess.save_state(sess_dir)
        _print_json(out)
        if not out.get("ok"):
            sys.exit(2)
        return

    if args.cmd == "review":
        sess_dir = Path(args.session_dir).expanduser().resolve()
        sess = AutoDrawSession.load_state(sess_dir)
        _print_json({
            "ok": True,
            "session_dir": str(sess_dir),
            "mode": sess.document.mode,
            "doc_revision": sess.doc_revision,
            "preview_revision": sess.preview_revision,
            "confirmed_revision": sess.confirmed_revision,
            "finished": sess.finished,
            "review_note": sess.review_note,
            "layer_count": len(sess.document.layers),
            "query_count": len(sess.document.queries),
            "repair_count": sess.repair_count,
            "audit": sess.last_render.audit.model_dump() if sess.last_render else None,
            "total_strokes": len(sess.last_render.trajectories) if sess.last_render else 0,
            "total_duration_ms": sess.last_render.total_duration_ms if sess.last_render else 0.0,
        })
        return

    if args.cmd == "export":
        sess_dir = Path(args.session_dir).expanduser().resolve()
        sess = AutoDrawSession.load_state(sess_dir)
        exp_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (sess_dir / "export")
        paths = sess.export(exp_dir, include_zip=not args.no_zip)
        _print_json({
            "ok": True,
            "export_dir": str(exp_dir),
            "finished": sess.finished,
            "paths": paths,
        })
        return


if __name__ == "__main__":
    main()
