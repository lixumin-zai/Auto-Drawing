#!/usr/bin/env python3
"""Concurrent batch Auto-Draw synthesis CLI with --resume and hard CNY budget caps (aligned with mask-labeling/backend/batch_label.py).

Supports:
1. A directory of base images + shared `--instruction` (Mode A / Mode C)
2. A JSONL task manifest (each line: `{"id", "mode", "image"?, "instruction", "writer_profile"?, "paper_preset"?}`)
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.image_io import load_dotenv_files, load_image_from_data_url_or_path
from engine.exporters import export_bundle_to_dir
from harness import run_auto_draw_harness

load_dotenv_files()

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_tasks(input_path: Path, default_mode: str, default_instruction: str) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if input_path.is_file() and input_path.suffix.lower() == ".jsonl":
        for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            item = json.loads(line)
            tasks.append({
                "id": str(item.get("id") or f"item_{idx:04d}"),
                "mode": item.get("mode") or default_mode,
                "image": item.get("image"),
                "instruction": item.get("instruction") or default_instruction,
            })
        return tasks

    if input_path.is_file() and input_path.suffix.lower() in IMAGE_EXTS:
        return [{"id": input_path.stem, "mode": default_mode, "image": str(input_path), "instruction": default_instruction}]

    if input_path.is_dir():
        imgs = sorted(p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for idx, img_p in enumerate(imgs, start=1):
            tasks.append({
                "id": f"{idx:04d}_{img_p.stem}",
                "mode": default_mode,
                "image": str(img_p),
                "instruction": default_instruction,
            })
        return tasks

    raise FileNotFoundError(f"Input path not found or unsupported: {input_path}")


async def run_batch(args: argparse.Namespace) -> None:
    tasks = collect_tasks(Path(args.input), args.mode, args.instruction)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    out_root = Path(args.output_dir)
    records_dir = out_root / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    lock = asyncio.Lock()
    total_cost = 0.0
    summary_items: list[dict[str, Any]] = []

    async def process_one(task: dict[str, Any]) -> None:
        nonlocal total_cost
        tid = task["id"]
        rec_path = records_dir / f"{tid}.json"
        if args.resume and rec_path.is_file():
            prev = json.loads(rec_path.read_text(encoding="utf-8"))
            if prev.get("ok"):
                print(f"[resume-skip] {tid}")
                summary_items.append(prev)
                return

        async with sem:
            async with lock:
                if total_cost >= args.max_total_cost:
                    print(f"[budget-stop] skipping {tid} (total_cost={total_cost:.4f} >= {args.max_total_cost})")
                    return

            print(f"[start] {tid} ({task['mode']})")
            try:
                base_img = load_image_from_data_url_or_path(task["image"]) if task.get("image") else None
                res = await run_auto_draw_harness(
                    instruction=task["instruction"],
                    mode=task["mode"],
                    base_image=base_img,
                    max_turns=args.max_turns,
                    max_cost_cny=args.max_cost_per_item,
                    model=args.model,
                )
                item_dir = out_root / "items" / tid
                paths = export_bundle_to_dir(res["_render_result"], item_dir, include_zip=True)
                cost = float(res["cost"]["total_cost"])
                async with lock:
                    total_cost += cost
                record = {
                    "id": tid,
                    "ok": True,
                    "stop_reason": res["stop_reason"],
                    "audit_passed": res["audit"]["passed"],
                    "total_strokes": res["trajectories"]["total_strokes"],
                    "cost_cny": cost,
                    "output_dir": str(item_dir),
                    "zip": paths.get("zip"),
                }
            except Exception as exc:
                record = {"id": tid, "ok": False, "error": str(exc)}
            rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            summary_items.append(record)
            print(f"[done] {tid}: ok={record['ok']}")

    await asyncio.gather(*(process_one(t) for t in tasks))

    summary = {
        "total_tasks": len(tasks),
        "succeeded": sum(1 for x in summary_items if x.get("ok")),
        "failed": sum(1 for x in summary_items if not x.get("ok")),
        "total_cost_cny": round(total_cost, 5),
        "items": summary_items,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[batch-complete] {summary['succeeded']}/{summary['total_tasks']} succeeded, cost=¥{summary['total_cost_cny']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-Draw concurrent batch synthesis CLI")
    parser.add_argument("input", help="Image directory, single image, or .jsonl task manifest")
    parser.add_argument("-o", "--output-dir", default="batch_out")
    parser.add_argument("--mode", choices=["image-annotate", "text-to-handwriting", "query-synth"], default="image-annotate")
    parser.add_argument("--instruction", default="在图中空白答题处模拟真实学生手写作答并保持无压字")
    parser.add_argument("--model", default=None)
    parser.add_argument("-c", "--concurrency", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-cost-per-item", type=float, default=1.0)
    parser.add_argument("--max-total-cost", type=float, default=20.0)
    args = parser.parse_args()
    asyncio.run(run_batch(args))


if __name__ == "__main__":
    main()
