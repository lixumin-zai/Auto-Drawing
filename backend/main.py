"""FastAPI backend for Auto-Draw Studio (port 8175).

Provides:
- Instant deterministic rendering (`/api/draw/render`, `/api/draw/text`, `/api/draw/export-zip`)
- Zero-cost built-in demos for all 3 modes (`/api/draw/demo/{demo_id}`)
- Blank-line / bracket / whitespace zone analyzer (`/api/draw/analyze-zones`)
- Multi-turn closed-loop VLM Agent Harness (sync `/api/harness/auto-draw` + NDJSON streaming `/api/harness/auto-draw/stream`)
- Multi-workspace SQLite persistence + SHA-256 AssetStore + async background JobManager
"""
from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import sys
from typing import Any
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.image_io import load_dotenv_files, load_image_from_data_url_or_path
from core.jobs import job_manager
from core.storage import asset_store, workspace_store
from demos import build_demo_scenario
from engine.exporters import (
    build_mask_labeling_grounding_exports,
    build_meta_payload,
    build_question_det_handwriting_export,
    build_trajectories_payload,
    build_trajectories_svg,
    export_bundle_to_zip_bytes,
    image_to_data_url,
)
from engine.ir import (
    DEFAULT_PEN_PRESETS,
    DEFAULT_WRITER_PROFILES,
    PAPER_PRESETS,
    QUERY_TYPES,
    DrawDocument,
    DrawLayer,
)
from engine.layout_analyzer import detect_writing_zones
from engine.renderer import render_draw_document
from engine.stroke_lib import get_stroke_library
from engine.svg_rough import PRIMITIVE_CATALOG
from harness import resolve_vlm_config, run_auto_draw_harness

load_dotenv_files()

app = FastAPI(title="Auto-Draw Studio API", version="0.1.0")

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5175,http://127.0.0.1:5175").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_base_image(image_data_url: str | None = None, base_asset_id: str | None = None) -> Image.Image | None:
    if image_data_url:
        return load_image_from_data_url_or_path(image_data_url)
    if base_asset_id:
        img = asset_store.load_pil_image(base_asset_id)
        if img is None:
            raise HTTPException(status_code=404, detail=f"Asset not found: {base_asset_id}")
        return img
    return None


def _pack_render_response(
    res: Any,
    *,
    include_base: bool = False,
    include_layer_masks: bool = False,
) -> dict[str, Any]:
    g_proj, g_ann = build_mask_labeling_grounding_exports(res, embed_image_data_url=False)
    payload: dict[str, Any] = {
        "document": res.document.model_dump(),
        "meta": build_meta_payload(res),
        "trajectories": build_trajectories_payload(res),
        "trajectories_svg": build_trajectories_svg(res),
        "audit": res.audit.model_dump(),
        "composite_image": image_to_data_url(res.composite_image, "PNG"),
        "ink_alpha_image": image_to_data_url(res.ink_alpha_image, "PNG"),
        "all_mask_image": image_to_data_url(Image.fromarray(res.all_mask_u8, mode="L"), "PNG"),
        "layer_masks": (
            {
                lid: image_to_data_url(Image.fromarray(m_u8, mode="L"), "PNG")
                for lid, m_u8 in res.layer_masks_u8.items()
            }
            if include_layer_masks
            else {}
        ),
        "mask_overlay_image": image_to_data_url(res.mask_overlay_image, "JPEG", quality=88),
        "trajectory_preview_image": image_to_data_url(res.trajectory_preview_image, "JPEG", quality=86),
        "compare_grid_image": image_to_data_url(res.compare_grid_image, "JPEG", quality=85),
        "grounding_annotations": g_ann,
        "question_det_handwriting": build_question_det_handwriting_export(res),
    }
    if include_base:
        payload["base_image"] = image_to_data_url(res.base_image, "PNG")
    return payload


class RenderRequest(BaseModel):
    document: DrawDocument
    base_image: str | None = None
    base_asset_id: str | None = None
    include_layer_masks: bool = False


class QuickTextRequest(BaseModel):
    text: str
    width: int = 1000
    height: int = 1280
    paper_preset: str = "lined_paper"
    writer_profile: str = "student_neat"
    writer_overrides: dict[str, Any] = Field(default_factory=dict)
    pen_preset: str = "gel_blue"
    color_override: str | None = None
    font_size_px: float | None = 42.0
    line_spacing: float = 1.55
    align: str = "left"
    seed: int = 42


class AnalyzeZonesRequest(BaseModel):
    base_image: str | None = None
    base_asset_id: str | None = None
    bbox_norm: list[float] | None = None
    kind: str = "auto"


class HarnessAPIRequest(BaseModel):
    instruction: str
    mode: str = "image-annotate"
    base_image: str | None = None
    base_asset_id: str | None = None
    document: DrawDocument | None = None
    max_turns: int = 10
    max_cost_cny: float = 1.0
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None


class WorkspaceSaveRequest(BaseModel):
    id: str | None = None
    mode: str = "image-annotate"
    name: str
    base_asset_id: str | None = None
    document: dict[str, Any]


@app.get("/api/health")
def health() -> dict[str, Any]:
    vlm = resolve_vlm_config()
    lib_stats = get_stroke_library().stats()
    return {
        "status": "ok",
        "service": "auto-draw-studio",
        "vlm_configured": bool(vlm["base_url"] and vlm["api_key"]),
        "default_model": vlm["model"],
        "pricing": vlm["pricing"],
        "stroke_library": lib_stats,
    }


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    return {
        "writer_profiles": {k: v.model_dump() for k, v in DEFAULT_WRITER_PROFILES.items()},
        "pen_presets": {k: v.model_dump() for k, v in DEFAULT_PEN_PRESETS.items()},
        "paper_presets": PAPER_PRESETS,
        "primitives": PRIMITIVE_CATALOG,
        "query_types": list(QUERY_TYPES),
        "stroke_library": get_stroke_library().stats(),
    }


@app.post("/api/draw/render")
def render_endpoint(req: RenderRequest) -> dict[str, Any]:
    base_img = _resolve_base_image(req.base_image, req.base_asset_id)
    res = render_draw_document(req.document, base_image=base_img)
    return _pack_render_response(res, include_base=True, include_layer_masks=req.include_layer_masks)


@app.post("/api/draw/text")
def quick_text_endpoint(req: QuickTextRequest) -> dict[str, Any]:
    doc = DrawDocument(
        document_id=f"text_{req.seed}",
        mode="text-to-handwriting",
        title="手写文本生成",
        width=max(256, min(4096, req.width)),
        height=max(256, min(4096, req.height)),
        paper_preset=req.paper_preset,
        writer_profile=req.writer_profile,
        writer_overrides=req.writer_overrides,
        seed=req.seed,
        layers=[
            DrawLayer(
                layer_id="text_main",
                kind="text",
                label="正文手写内容",
                semantic_role="text_body",
                bbox_norm=[125, 95, 915, 920] if req.paper_preset == "lined_paper" else [70, 70, 930, 930],
                text=req.text,
                font_size_px=req.font_size_px,
                line_spacing=req.line_spacing,
                align=req.align,  # type: ignore[arg-type]
                pen_preset=req.pen_preset,
                color_override=req.color_override,
            )
        ],
    )
    res = render_draw_document(doc, base_image=None)
    return _pack_render_response(res, include_base=True)


@app.post("/api/draw/analyze-zones")
def analyze_zones_endpoint(req: AnalyzeZonesRequest) -> dict[str, Any]:
    base_img = _resolve_base_image(req.base_image, req.base_asset_id)
    if base_img is None:
        raise HTTPException(status_code=400, detail="analyze-zones requires base_image or base_asset_id")
    info = detect_writing_zones(base_img, bbox_norm=req.bbox_norm, kind=req.kind)
    prev = info.pop("preview_image")
    info["preview_image"] = image_to_data_url(prev, "JPEG", quality=88)
    return info


@app.get("/api/draw/demo/{demo_id}")
def demo_endpoint(demo_id: str, complexity: str = "standard") -> dict[str, Any]:
    if demo_id not in ("exam_answer_and_grade", "text_formula_note", "query_synth_dataset"):
        raise HTTPException(status_code=404, detail=f"Unknown demo_id: {demo_id}")
    doc, base_img = build_demo_scenario(demo_id, complexity=complexity)
    res = render_draw_document(doc, base_image=base_img)
    return _pack_render_response(res, include_base=True)


@app.post("/api/draw/export-zip")
def export_zip_endpoint(req: RenderRequest) -> Response:
    base_img = _resolve_base_image(req.base_image, req.base_asset_id)
    res = render_draw_document(req.document, base_image=base_img)
    zip_bytes = export_bundle_to_zip_bytes(res)
    fname = f"{res.document.document_id}-autodraw.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/harness/auto-draw")
async def harness_sync_endpoint(req: HarnessAPIRequest) -> dict[str, Any]:
    base_img = _resolve_base_image(req.base_image, req.base_asset_id)
    try:
        res = await run_auto_draw_harness(
            instruction=req.instruction,
            mode=req.mode,
            base_image=base_img,
            initial_document=req.document,
            max_turns=req.max_turns,
            max_cost_cny=req.max_cost_cny,
            base_url=req.base_url,
            api_key=req.api_key,
            model=req.model,
        )
        res.pop("_render_result", None)
        return res
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/harness/auto-draw/stream")
async def harness_stream_endpoint(req: HarnessAPIRequest) -> StreamingResponse:
    base_img = _resolve_base_image(req.base_image, req.base_asset_id)
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def _emit(ev: dict[str, Any]) -> None:
        await queue.put(ev)

    async def _worker() -> None:
        try:
            await run_auto_draw_harness(
                instruction=req.instruction,
                mode=req.mode,
                base_image=base_img,
                initial_document=req.document,
                max_turns=req.max_turns,
                max_cost_cny=req.max_cost_cny,
                base_url=req.base_url,
                api_key=req.api_key,
                model=req.model,
                on_event=_emit,
            )
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            await queue.put(None)

    task = asyncio.create_task(_worker())

    async def gen() -> Any:
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Assets ---
@app.post("/api/assets")
async def upload_asset(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    rec = asset_store.save_image_bytes(raw, name=file.filename or "upload.png", mime=file.content_type or "image/png")
    return rec.model_dump()


@app.get("/api/assets/{asset_id}")
def get_asset(asset_id: str) -> FileResponse:
    info = asset_store.get_asset_path(asset_id)
    if not info:
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(info[0], media_type=info[1])


@app.get("/api/assets/{asset_id}/thumb")
def get_asset_thumb(asset_id: str) -> Response:
    img = asset_store.load_pil_image(asset_id)
    if img is None:
        raise HTTPException(status_code=404, detail="Asset not found")
    img.thumbnail((320, 320))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


# --- Workspaces ---
@app.get("/api/workspaces")
def list_workspaces() -> dict[str, Any]:
    return {"workspaces": workspace_store.list_workspaces()}


@app.get("/api/workspaces/{workspace_id}")
def get_workspace(workspace_id: str) -> dict[str, Any]:
    ws = workspace_store.get_workspace(workspace_id)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return ws


@app.post("/api/workspaces")
def save_workspace(req: WorkspaceSaveRequest) -> dict[str, Any]:
    return workspace_store.save_workspace(
        workspace_id=req.id,
        mode=req.mode,
        name=req.name,
        document=req.document,
        base_asset_id=req.base_asset_id,
    )


@app.delete("/api/workspaces/{workspace_id}")
def delete_workspace(workspace_id: str) -> dict[str, Any]:
    if not workspace_store.delete_workspace(workspace_id):
        raise HTTPException(status_code=404, detail="Workspace not found")
    return {"deleted": True, "id": workspace_id}


# --- Async Background Jobs ---
@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": [j.model_dump() for j in job_manager.list_jobs()]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    j = job_manager.get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return j.model_dump()


@app.post("/api/jobs/auto-draw")
async def create_auto_draw_job(req: HarnessAPIRequest) -> dict[str, Any]:
    base_img = _resolve_base_image(req.base_image, req.base_asset_id)
    summary = job_manager.create_job(
        mode=req.mode,
        title=req.instruction[:64] or "Auto-Draw 任务",
        config={"mode": req.mode, "model": req.model, "max_turns": req.max_turns, "max_cost_cny": req.max_cost_cny},
    )

    async def _runner(emit: Any) -> dict[str, Any]:
        res = await run_auto_draw_harness(
            instruction=req.instruction,
            mode=req.mode,
            base_image=base_img,
            initial_document=req.document,
            max_turns=req.max_turns,
            max_cost_cny=req.max_cost_cny,
            base_url=req.base_url,
            api_key=req.api_key,
            model=req.model,
            on_event=emit,
        )
        res.pop("_render_result", None)
        return res

    job_manager.start_job(summary.id, _runner)
    return summary.model_dump()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    return {"cancelled": job_manager.cancel_job(job_id), "id": job_id}


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str) -> StreamingResponse:
    async def gen() -> Any:
        async for ev in job_manager.subscribe(job_id):
            yield (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")

    return StreamingResponse(gen(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("SERVER_HOST", "0.0.0.0"),
        port=int(os.getenv("SERVER_PORT", "8175")),
        reload=False,
    )
