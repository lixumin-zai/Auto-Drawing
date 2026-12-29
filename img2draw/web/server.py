"""FastAPI Web Showcase Server for Img2Draw on port 10009.

Serves:
- Interactive dark-mode Studio UI (`/`)
- Live GPU full-image & line inference (`POST /api/predict`)
- Custom mixed printed+handwritten test image synthesis & live inference (`POST /api/generate-and-predict`)
- Held-out full-page & validation sample browser (`GET /api/samples`)
- Real training history curves, eval metrics, and decoupled VLM backbone inspector (`GET /api/status`, `/api/training`)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import random
from typing import Any
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch
import uvicorn

from ..data.generator import SyntheticDatasetGenerator
from ..evaluate import load_model_from_checkpoint
from ..models.backbones import list_backbones
from ..pipeline.predictor import FullPageTrajectoryPredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(
    *,
    ckpt_path: str | Path,
    data_dir: str | Path,
    eval_dir: str | Path | None = None,
    device: str = "cuda:0",
) -> FastAPI:
    app = FastAPI(title="Img2Draw Studio — Full-Image Writing Trajectory Recovery", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ckpt_path = Path(ckpt_path)
    data_dir = Path(data_dir)
    eval_dir = Path(eval_dir) if eval_dir else ckpt_path.parent / "eval_out"

    print(f"[Web] Loading trained Img2Draw checkpoint from {ckpt_path} onto {device}...", flush=True)
    model = load_model_from_checkpoint(ckpt_path, device=device)
    predictor = FullPageTrajectoryPredictor(model)
    synth_gen = SyntheticDatasetGenerator(
        roi_width=model.cfg.roi_width,
        roi_height=model.cfg.roi_height,
        pen3d_cfg=model.cfg.pen3d,
    )
    print(f"[Web] Ready! Active backbone: {model.backbone.backbone_name}", flush=True)

    # Locate training_history.json (either next to ckpt_path or its parent dir)
    def _load_json_if_exists(candidates: list[Path]) -> dict[str, Any]:
        for p in candidates:
            if p.is_file():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
        return {}

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(
            p.numel()
            for n, p in model.named_parameters()
            if (not n.startswith("backbone.")) or ("lora_" in n)
        )
        return {
            "status": "ready",
            "active_backbone": model.backbone.backbone_name,
            "backbone_type": model.cfg.backbone.backbone_type,
            "model_path": model.cfg.backbone.model_path,
            "registered_backbones": list_backbones(),
            "checkpoint": str(ckpt_path),
            "device": str(next(model.gate_head.parameters()).device),
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "total_params_m": round(total_p / 1e6, 2),
            "adapter_and_heads_m": round(train_p / 1e6, 2),
            "pen3d_points": model.cfg.pen3d.num_points,
            "flow_steps_default": model.cfg.flow.num_infer_steps,
        }

    @app.get("/api/training")
    def api_training() -> dict[str, Any]:
        hist = _load_json_if_exists([
            ckpt_path / "training_history.json",
            ckpt_path.parent / "training_history.json",
            ckpt_path.parent.parent / "training_history.json",
        ])
        ev = _load_json_if_exists([
            eval_dir / "eval_summary.json",
            ckpt_path.parent / "eval_out" / "eval_summary.json",
        ])
        ds_sum = _load_json_if_exists([data_dir / "dataset_summary.json"])
        return {"training_history": hist, "eval_summary": ev, "dataset_summary": ds_sum}

    @app.get("/api/samples")
    def api_samples() -> dict[str, Any]:
        kind_labels = {
            "real_exam_question": "真实考卷+2D公式",
            "diagram_math_problem": "几何/函数图题",
            "english_and_bilingual": "英文/双语试卷",
            "notebook_handwriting": "横格手写作业本",
            "textbook_table_blank": "教材表格填空",
            "digital_screenshot": "App/手机PDF截图",
            "cluttered_small_multi_q": "远拍小字多题+杂物",
            "custom": "标准混合整页",
        }
        pages: list[dict[str, Any]] = []
        fp_dir = data_dir / "full_pages"
        if fp_dir.is_dir():
            for img_p in sorted(fp_dir.glob("page_*.png"))[:16]:
                gt_p = img_p.with_name(img_p.stem + "_gt.json")
                gt_txt = ""
                pg_kind = "custom"
                if gt_p.is_file():
                    try:
                        gt_obj = json.loads(gt_p.read_text(encoding="utf-8"))
                        gt_txt = gt_obj.get("text", "")
                        pg_kind = gt_obj.get("kind", "custom")
                    except Exception:
                        pass
                pages.append({
                    "id": img_p.stem,
                    "kind": "page",
                    "label": f"{kind_labels.get(pg_kind, '整页混合')} · {img_p.stem}",
                    "text_preview": gt_txt.replace("\n", " | ")[:64],
                    "image_url": f"/api/sample-image/page/{img_p.stem}",
                })

        val_lines: list[dict[str, Any]] = []
        val_manifest = data_dir / "val_manifest.jsonl"
        if val_manifest.is_file():
            with val_manifest.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx >= 20:
                        break
                    rec = json.loads(line)
                    mods = set(rec.get("modalities", []))
                    if "symbol" in mods:
                        tag = "图文+图形/标注"
                    elif len(mods) > 1:
                        tag = "印刷+手写"
                    else:
                        tag = "纯印刷" if "printed" in mods else "纯手写"
                    val_lines.append({
                        "id": rec["id"],
                        "kind": "val",
                        "label": f"[{tag}] {rec['text'].replace(chr(10), ' ')[:20]}",
                        "text_preview": rec["text"],
                        "image_url": f"/api/sample-image/val/{rec['id']}",
                    })

        return {"pages": pages, "val_lines": val_lines}

    @app.get("/api/sample-image/{kind}/{sample_id}")
    def api_sample_image(kind: str, sample_id: str) -> FileResponse:
        safe_id = Path(sample_id).name
        if kind == "page":
            p = data_dir / "full_pages" / f"{safe_id}.png"
        elif kind == "val":
            p = data_dir / "val" / "images" / f"{safe_id}.png"
        else:
            raise HTTPException(status_code=400, detail="Invalid kind")
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Sample not found")
        return FileResponse(p, media_type="image/png")

    @app.post("/api/predict")
    async def api_predict(
        file: UploadFile | None = File(default=None),
        sample_kind: str = Form(default=""),
        sample_id: str = Form(default=""),
        flow_steps: int = Form(default=12),
        force_single_line: bool = Form(default=False),
    ) -> JSONResponse:
        img: Image.Image | None = None
        source_label = "upload"
        gt_text = ""

        if file is not None:
            raw = await file.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            source_label = file.filename or "upload.png"
        elif sample_kind and sample_id:
            safe_id = Path(sample_id).name
            if sample_kind == "page":
                p = data_dir / "full_pages" / f"{safe_id}.png"
                gt_p = data_dir / "full_pages" / f"{safe_id}_gt.json"
                if gt_p.is_file():
                    gt_text = json.loads(gt_p.read_text(encoding="utf-8")).get("text", "")
            elif sample_kind == "val":
                p = data_dir / "val" / "images" / f"{safe_id}.png"
                val_manifest = data_dir / "val_manifest.jsonl"
                if val_manifest.is_file():
                    with val_manifest.open("r", encoding="utf-8") as f:
                        for ln in f:
                            r = json.loads(ln)
                            if r["id"] == safe_id:
                                gt_text = r.get("text", "")
                                break
            else:
                raise HTTPException(status_code=400, detail="Invalid sample_kind")
            if not p.is_file():
                raise HTTPException(status_code=404, detail="Sample image not found")
            img = Image.open(p).convert("RGB")
            source_label = f"{sample_kind}:{safe_id}"
        else:
            raise HTTPException(status_code=400, detail="Provide either `file` or `sample_kind`+`sample_id`.")

        steps = max(2, min(24, int(flow_steps)))
        pred = predictor.predict_image(img, force_single_line=bool(force_single_line), flow_steps=steps)
        pred["source_label"] = source_label
        pred["gt_text"] = gt_text
        pred["image_data_url"] = _pil_to_data_url(img)
        return JSONResponse(pred)

    @app.post("/api/generate-and-predict")
    def api_generate_and_predict(
        mode: str = Form(default="page"),
        printed_text: str = Form(default="1.解方程2x-5=1，得"),
        handwritten_text: str = Form(default="x=3"),
        flow_steps: int = Form(default=12),
    ) -> JSONResponse:
        seed = random.randint(1, 999_999)
        steps = max(2, min(24, int(flow_steps)))
        if mode == "line":
            segs = []
            if printed_text.strip():
                segs.append((printed_text.strip(), "printed"))
            if handwritten_text.strip():
                segs.append((handwritten_text.strip(), "handwritten"))
            if not segs:
                segs = [("1.计算3+5=", "printed"), ("8", "handwritten")]
            sample = synth_gen.generate_line_sample(seed=seed, segments=segs)
            img = sample["image"]
            gt_text = sample["text"]
            pred = predictor.predict_image(img, flow_steps=steps)
            pred["source_label"] = f"live_line_seed_{seed}"
        else:
            pg = synth_gen.generate_full_page_sample(seed=seed)
            img = pg["image"]
            gt_text = pg["text"]
            pred = predictor.predict_image(img, flow_steps=steps)
            pred["source_label"] = f"live_page_seed_{seed}"

        pred["gt_text"] = gt_text
        pred["image_data_url"] = _pil_to_data_url(img)
        return JSONResponse(pred)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Img2Draw Web Showcase Server on port 10009.")
    parser.add_argument("--ckpt", type=str, required=True, help="Trained checkpoint dir (e.g. checkpoints/.../best)")
    parser.add_argument("--data-dir", type=str, default="img2draw/data_out")
    parser.add_argument("--eval-dir", type=str, default="img2draw/eval_out")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10009)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    app = create_app(ckpt_path=args.ckpt, data_dir=args.data_dir, eval_dir=args.eval_dir, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
