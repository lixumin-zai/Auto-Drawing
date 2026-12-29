"""Shared deterministic tool execution session (`AutoDrawSession`) used by BOTH:
1. Standalone VLM closed-loop Agent Harness (`backend/harness.py`)
2. Current-Agent-driven Codex/Antigravity Skill (`plugins/auto-draw-studio/skills/auto-draw/scripts/run.py`)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw

from core.image_io import load_image_from_data_url_or_path
from core.sandbox import execute_draw_python
from engine.exporters import export_bundle_to_dir
from engine.ir import (
    DEFAULT_PEN_PRESETS,
    DEFAULT_WRITER_PROFILES,
    PAPER_PRESETS,
    DrawDocument,
    DrawLayer,
    QuerySpec,
)
from engine.layout_analyzer import detect_writing_zones
from engine.renderer import RenderResult, render_draw_document
from engine.svg_rough import PRIMITIVE_CATALOG

TOOL_NAMES = (
    "plan_draw_task",
    "crop_zoom",
    "detect_writing_zones",
    "upsert_text_layer",
    "upsert_svg_layer",
    "upsert_primitive_layer",
    "upsert_freehand_layer",
    "run_python_draw",
    "delete_layer",
    "render_and_verify",
    "confirm_visual_review",
    "finish",
)


def _draw_ruler_crop(img: Image.Image, bbox_norm: list[float]) -> Image.Image:
    """Crop region from base image with 0-1000 coordinate ruler ticks along top and left edges."""
    w, h = img.size
    nx1, ny1, nx2, ny2 = [max(0.0, min(1000.0, float(v))) for v in bbox_norm]
    x1 = int(round(min(nx1, nx2) / 1000.0 * w))
    y1 = int(round(min(ny1, ny2) / 1000.0 * h))
    x2 = max(x1 + 16, int(round(max(nx1, nx2) / 1000.0 * w)))
    y2 = max(y1 + 16, int(round(max(ny1, ny2) / 1000.0 * h)))
    crop = img.crop((x1, y1, x2, y2)).convert("RGB")
    cw, ch = crop.size
    # Upscale small crops so VLM sees fine details clearly
    scale = 1.0
    if max(cw, ch) < 640:
        scale = min(2.5, 640.0 / max(1, max(cw, ch)))
        crop = crop.resize((int(cw * scale), int(ch * scale)), resample=Image.Resampling.LANCZOS)
    rw, rh = crop.size
    margin = 26
    canvas = Image.new("RGB", (rw + margin, rh + margin), (26, 30, 38))
    canvas.paste(crop, (margin, margin))
    draw = ImageDraw.Draw(canvas)
    x_span = max(1e-3, abs(nx2 - nx1))
    y_span = max(1e-3, abs(ny2 - ny1))
    for k in range(5):
        frac = k / 4.0
        gx = int(margin + frac * rw)
        gy = int(margin + frac * rh)
        vx = int(round(min(nx1, nx2) + frac * x_span))
        vy = int(round(min(ny1, ny2) + frac * y_span))
        draw.line([(gx, margin - 5), (gx, margin)], fill=(140, 210, 255), width=1)
        draw.text((max(margin, gx - 12), 5), str(vx), fill=(210, 235, 255))
        draw.line([(margin - 5, gy), (margin, gy)], fill=(140, 210, 255), width=1)
        draw.text((2, max(margin, gy - 6)), str(vy), fill=(210, 235, 255))
    return canvas


class AutoDrawSession:
    """Stateful deterministic Auto-Draw tool session."""

    def __init__(
        self,
        *,
        document: DrawDocument | None = None,
        base_image: Image.Image | None = None,
        base_image_path: str | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self.base_image: Image.Image | None = base_image
        self.base_image_path: str | None = base_image_path
        if self.base_image is None and base_image_path:
            self.base_image = load_image_from_data_url_or_path(base_image_path)

        if document is not None:
            self.document = document
        else:
            w, h = self.base_image.size if self.base_image is not None else (1050, 1400)
            self.document = DrawDocument(
                mode="image-annotate" if self.base_image is not None else "text-to-handwriting",
                width=w,
                height=h,
            )
        if self.base_image is not None:
            self.document = self.document.model_copy(
                update={"width": self.base_image.width, "height": self.base_image.height}
            )

        self.work_dir = Path(work_dir) if work_dir else None
        self.doc_revision: int = 0
        self.preview_revision: int = 0
        self.confirmed_revision: int = -1
        self.review_note: str = ""
        self.repair_count: int = 0
        self.finished: bool = False
        self.finish_summary: str = ""
        self.last_render: RenderResult | None = None
        self.history: list[dict[str, Any]] = []
        self._visual_counter: int = 0

    def _bump_doc(self) -> None:
        self.doc_revision += 1
        self.finished = False

    def _save_visual(self, img: Image.Image, prefix: str) -> str | None:
        if self.work_dir is None:
            return None
        vdir = self.work_dir / "visuals"
        vdir.mkdir(parents=True, exist_ok=True)
        self._visual_counter += 1
        p = vdir / f"{self._visual_counter:03d}_{prefix}.jpg"
        img.convert("RGB").save(p, format="JPEG", quality=90)
        return str(p)

    def _upsert_layer(self, layer: DrawLayer) -> tuple[bool, int]:
        replaced = False
        new_layers = list(self.document.layers)
        for i, existing in enumerate(new_layers):
            if existing.layer_id == layer.layer_id:
                new_layers[i] = layer
                replaced = True
                self.repair_count += 1
                break
        if not replaced:
            new_layers.append(layer)
        self.document = self.document.model_copy(update={"layers": new_layers})
        self._bump_doc()
        return replaced, len(new_layers)

    def execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute a deterministic Auto-Draw tool and return `{ok, summary, data, visual_image?, visual_path?}`."""
        args = args or {}
        if name == "plan_draw_task":
            updates: dict[str, Any] = {}
            if args.get("mode") in ("image-annotate", "text-to-handwriting", "query-synth"):
                updates["mode"] = args["mode"]
            if args.get("title"):
                updates["title"] = str(args["title"])
            if args.get("instruction") is not None:
                updates["instruction"] = str(args["instruction"])
            if args.get("paper_preset") in PAPER_PRESETS:
                updates["paper_preset"] = str(args["paper_preset"])
            if args.get("writer_profile") in DEFAULT_WRITER_PROFILES:
                updates["writer_profile"] = str(args["writer_profile"])
            if isinstance(args.get("writer_overrides"), dict):
                updates["writer_overrides"] = args["writer_overrides"]
            if args.get("layout_messiness") is not None:
                ov = dict(updates.get("writer_overrides") or self.document.writer_overrides or {})
                ov["layout_messiness"] = max(0.0, min(2.5, float(args["layout_messiness"])))
                updates["writer_overrides"] = ov
            if args.get("photo_look") in ("clean", "photo", "scan"):
                updates["compositor_config"] = self.document.compositor_config.model_copy(
                    update={"photo_look": args["photo_look"]}
                )
            if args.get("photo_look") in ("clean", "photo", "scan"):
                updates["compositor_config"] = self.document.compositor_config.model_copy(
                    update={"photo_look": args["photo_look"]}
                )
            if args.get("seed") is not None:
                updates["seed"] = int(args["seed"])
            if self.base_image is None:
                if args.get("width"):
                    updates["width"] = max(256, min(4096, int(args["width"])))
                if args.get("height"):
                    updates["height"] = max(256, min(4096, int(args["height"])))
            if isinstance(args.get("queries"), list):
                updates["queries"] = [QuerySpec(**q) for q in args["queries"]]
            if isinstance(args.get("answer_slots"), list):
                updates["answer_slots"] = args["answer_slots"]
            self.document = self.document.model_copy(update=updates)
            self._bump_doc()
            res = {
                "ok": True,
                "summary": f"已规划任务 [{self.document.mode}] writer={self.document.writer_profile}, queries={len(self.document.queries)}",
                "data": {
                    "mode": self.document.mode,
                    "title": self.document.title,
                    "width": self.document.width,
                    "height": self.document.height,
                    "writer_profile": self.document.writer_profile,
                    "query_count": len(self.document.queries),
                },
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "crop_zoom":
            bbox = args.get("bbox_norm") or args.get("bbox")
            if isinstance(bbox, dict):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            if not bbox or len(bbox) != 4:
                return {"ok": False, "summary": "crop_zoom 需要 4 元素 bbox_norm [xmin, ymin, xmax, ymax]。"}
            target_img = self.base_image
            if args.get("source") == "composite" and self.last_render is not None:
                target_img = self.last_render.composite_image
            if target_img is None:
                if self.last_render is not None:
                    target_img = self.last_render.composite_image
                else:
                    return {"ok": False, "summary": "当前无底图或已渲染图可供裁切放大。"}
            crop_img = _draw_ruler_crop(target_img, bbox)
            vpath = self._save_visual(crop_img, "crop_zoom")
            res = {
                "ok": True,
                "summary": f"已裁切放大局部区域 {bbox} (带 0-1000 标尺)",
                "data": {"bbox_norm": bbox, "visual_path": vpath},
                "visual_image": crop_img,
                "visual_path": vpath,
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "detect_writing_zones":
            if self.base_image is None:
                return {"ok": False, "summary": "detect_writing_zones 需要底图（纯文本模式可直接按纸张边距排版）。"}
            bbox = args.get("bbox_norm") or args.get("bbox")
            if isinstance(bbox, dict):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            kind = str(args.get("kind", "auto"))
            info = detect_writing_zones(self.base_image, bbox_norm=bbox, kind=kind)
            prev_img = info.pop("preview_image")
            vpath = self._save_visual(prev_img, "writing_zones")
            info["visual_path"] = vpath
            res = {
                "ok": True,
                "summary": f"检测到 {info['zone_count']} 个候选书写区 (印刷占比={info['printed_ink_ratio']:.3f})",
                "data": info,
                "visual_image": prev_img,
                "visual_path": vpath,
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "upsert_text_layer":
            layer_id = str(args.get("layer_id") or f"txt_{len(self.document.layers) + 1}")
            text = str(args.get("text") or "")
            if not text.strip():
                return {"ok": False, "summary": "upsert_text_layer 的 text 不能为空。"}
            bbox = args.get("bbox_norm") or args.get("bbox")
            if isinstance(bbox, dict):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            layer = DrawLayer(
                layer_id=layer_id,
                kind="text",
                label=str(args.get("label") or text.strip()[:28]),
                semantic_role=str(args.get("semantic_role") or "handwritten_answer"),
                bind_target=args.get("bind_target"),
                query_refs=list(args.get("query_refs") or []),
                bbox_norm=bbox,
                anchor_norm=args.get("anchor_norm"),
                text=text,
                font_size_px=float(args["font_size_px"]) if args.get("font_size_px") else None,
                line_spacing=float(args.get("line_spacing", 1.45)),
                align=str(args.get("align", "left")),  # type: ignore[arg-type]
                auto_fit=bool(args.get("auto_fit", True)),
                wrap=bool(args.get("wrap", True)),
                pen_preset=str(args.get("pen_preset") or "gel_blue"),
                color_override=args.get("color_override"),
                width_override_px=float(args["width_override_px"]) if args.get("width_override_px") else None,
                writer_profile=args.get("writer_profile"),
                jitter_scale=float(args.get("jitter_scale", 1.0)),
                ligature_override=float(args["ligature_override"]) if args.get("ligature_override") is not None else None,
                rotation_deg=float(args.get("rotation_deg", 0.0)),
                perspective_quad_norm=args.get("perspective_quad_norm"),
                allow_overlap_printed=bool(args.get("allow_overlap_printed", False)),
                seed_offset=int(args.get("seed_offset", 0)),
            )
            replaced, count = self._upsert_layer(layer)
            res = {
                "ok": True,
                "summary": f"{'更新' if replaced else '新增'}文本图层 `{layer_id}` ({text.strip()[:24]}), 共 {count} 个图层",
                "data": {"layer_id": layer_id, "replaced": replaced, "layer_count": count},
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "upsert_svg_layer":
            layer_id = str(args.get("layer_id") or f"svg_{len(self.document.layers) + 1}")
            svg = str(args.get("svg") or "").strip()
            if not svg:
                return {"ok": False, "summary": "upsert_svg_layer 的 svg 内容不能为空。"}
            bbox = args.get("bbox_norm") or args.get("bbox")
            if isinstance(bbox, dict):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            layer = DrawLayer(
                layer_id=layer_id,
                kind="svg",
                label=str(args.get("label") or f"SVG图形 {layer_id}"),
                semantic_role=str(args.get("semantic_role") or "annotation"),
                bind_target=args.get("bind_target"),
                query_refs=list(args.get("query_refs") or []),
                bbox_norm=bbox,
                svg=svg,
                primitive_params=dict(args.get("primitive_params") or {}),
                pen_preset=str(args.get("pen_preset") or "gel_black"),
                color_override=args.get("color_override"),
                width_override_px=float(args["width_override_px"]) if args.get("width_override_px") else None,
                writer_profile=args.get("writer_profile"),
                jitter_scale=float(args.get("jitter_scale", 1.0)),
                rotation_deg=float(args.get("rotation_deg", 0.0)),
                perspective_quad_norm=args.get("perspective_quad_norm"),
                allow_overlap_printed=bool(args.get("allow_overlap_printed", True)),
                seed_offset=int(args.get("seed_offset", 0)),
            )
            replaced, count = self._upsert_layer(layer)
            res = {
                "ok": True,
                "summary": f"{'更新' if replaced else '新增'} SVG 图层 `{layer_id}`, 共 {count} 个图层",
                "data": {"layer_id": layer_id, "replaced": replaced, "layer_count": count},
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "upsert_primitive_layer":
            layer_id = str(args.get("layer_id") or f"prim_{len(self.document.layers) + 1}")
            primitive = str(args.get("primitive") or "checkmark").strip().lower()
            if primitive not in PRIMITIVE_CATALOG:
                return {
                    "ok": False,
                    "summary": f"未知原语 `{primitive}`，支持: {', '.join(sorted(PRIMITIVE_CATALOG.keys()))}",
                }
            bbox = args.get("bbox_norm") or args.get("bbox")
            if isinstance(bbox, dict):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            layer = DrawLayer(
                layer_id=layer_id,
                kind="primitive",
                primitive=primitive,
                primitive_params=dict(args.get("primitive_params") or {}),
                label=str(args.get("label") or f"{primitive}_{layer_id}"),
                semantic_role=str(args.get("semantic_role") or "annotation"),
                bind_target=args.get("bind_target"),
                query_refs=list(args.get("query_refs") or []),
                bbox_norm=bbox,
                points_norm=list(args.get("points_norm") or []),
                pen_preset=str(args.get("pen_preset") or ("gel_red" if primitive in ("checkmark", "half_check", "cross") else "gel_blue")),
                color_override=args.get("color_override"),
                width_override_px=float(args["width_override_px"]) if args.get("width_override_px") else None,
                writer_profile=args.get("writer_profile"),
                jitter_scale=float(args.get("jitter_scale", 1.0)),
                rotation_deg=float(args.get("rotation_deg", 0.0)),
                allow_overlap_printed=bool(args.get("allow_overlap_printed", True)),
                seed_offset=int(args.get("seed_offset", 0)),
            )
            replaced, count = self._upsert_layer(layer)
            res = {
                "ok": True,
                "summary": f"{'更新' if replaced else '新增'}原语图层 `{layer_id}` ({primitive}), 共 {count} 个图层",
                "data": {"layer_id": layer_id, "primitive": primitive, "replaced": replaced, "layer_count": count},
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "upsert_freehand_layer":
            layer_id = str(args.get("layer_id") or f"fh_{len(self.document.layers) + 1}")
            strokes = args.get("freehand_strokes_norm") or args.get("strokes_norm") or []
            if not strokes:
                return {"ok": False, "summary": "upsert_freehand_layer 需要非空的 freehand_strokes_norm。"}
            layer = DrawLayer(
                layer_id=layer_id,
                kind="freehand",
                label=str(args.get("label") or f"手绘轨迹 {layer_id}"),
                semantic_role=str(args.get("semantic_role") or "freehand_note"),
                bind_target=args.get("bind_target"),
                query_refs=list(args.get("query_refs") or []),
                freehand_strokes_norm=strokes,
                pen_preset=str(args.get("pen_preset") or "gel_blue"),
                color_override=args.get("color_override"),
                width_override_px=float(args["width_override_px"]) if args.get("width_override_px") else None,
                writer_profile=args.get("writer_profile"),
                jitter_scale=float(args.get("jitter_scale", 0.6)),
                allow_overlap_printed=bool(args.get("allow_overlap_printed", True)),
                seed_offset=int(args.get("seed_offset", 0)),
            )
            replaced, count = self._upsert_layer(layer)
            res = {
                "ok": True,
                "summary": f"{'更新' if replaced else '新增'}自由手绘轨迹图层 `{layer_id}` ({len(strokes)} 笔)",
                "data": {"layer_id": layer_id, "replaced": replaced, "layer_count": count},
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "run_python_draw":
            code = str(args.get("code") or "")
            if not code.strip():
                return {"ok": False, "summary": "run_python_draw 需要提供 Python 代码。"}
            bbox = args.get("bbox_norm") or args.get("bbox")
            if isinstance(bbox, dict):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            try:
                out = execute_draw_python(
                    code,
                    width=self.document.width,
                    height=self.document.height,
                    bbox_norm=bbox,
                )
            except Exception as exc:
                return {"ok": False, "summary": f"Python 绘图沙箱报错: {exc}"}

            added_ids: list[str] = []
            if isinstance(out.get("layers"), list):
                for ldict in out["layers"]:
                    layer = DrawLayer(**ldict)
                    self._upsert_layer(layer)
                    added_ids.append(layer.layer_id)
            elif isinstance(out.get("strokes_norm"), list):
                lid = str(args.get("layer_id") or f"py_{len(self.document.layers) + 1}")
                layer = DrawLayer(
                    layer_id=lid,
                    kind="freehand",
                    label=str(args.get("label") or f"Python图形 {lid}"),
                    semantic_role=str(args.get("semantic_role") or "annotation"),
                    freehand_strokes_norm=out["strokes_norm"],
                    pen_preset=str(args.get("pen_preset") or "gel_black"),
                    jitter_scale=float(args.get("jitter_scale", 0.7)),
                    allow_overlap_printed=bool(args.get("allow_overlap_printed", True)),
                )
                self._upsert_layer(layer)
                added_ids.append(lid)
            elif isinstance(out.get("svg"), str):
                lid = str(args.get("layer_id") or f"pysvg_{len(self.document.layers) + 1}")
                layer = DrawLayer(
                    layer_id=lid,
                    kind="svg",
                    label=str(args.get("label") or f"Python SVG {lid}"),
                    semantic_role=str(args.get("semantic_role") or "annotation"),
                    bbox_norm=bbox or [100, 100, 900, 900],
                    svg=out["svg"],
                    pen_preset=str(args.get("pen_preset") or "gel_black"),
                    allow_overlap_printed=bool(args.get("allow_overlap_printed", True)),
                )
                self._upsert_layer(layer)
                added_ids.append(lid)
            else:
                return {"ok": False, "summary": "沙箱 result 必须包含 `layers`、`strokes_norm` 或 `svg` 之一。"}

            res = {
                "ok": True,
                "summary": f"Python 绘图沙箱成功写入 {len(added_ids)} 个图层: {', '.join(added_ids)}",
                "data": {"layer_ids": added_ids},
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "delete_layer":
            lid = str(args.get("layer_id") or "")
            new_layers = [l for l in self.document.layers if l.layer_id != lid]
            if len(new_layers) == len(self.document.layers):
                return {"ok": False, "summary": f"未找到图层 `{lid}`。"}
            self.document = self.document.model_copy(update={"layers": new_layers})
            self._bump_doc()
            res = {"ok": True, "summary": f"已删除图层 `{lid}`，剩余 {len(new_layers)} 个图层", "data": {"layer_id": lid}}
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "render_and_verify":
            render_res = render_draw_document(self.document, base_image=self.base_image)
            self.last_render = render_res
            self.preview_revision = self.doc_revision
            cmp_path = self._save_visual(render_res.compare_grid_image, f"compare_rev{self.preview_revision}")
            comp_path = self._save_visual(render_res.composite_image, f"composite_rev{self.preview_revision}")
            traj_path = self._save_visual(render_res.trajectory_preview_image, f"trajectory_rev{self.preview_revision}")
            res = {
                "ok": True,
                "summary": (
                    f"渲染完成 rev={self.preview_revision}：{len(render_res.layer_metas)} 图层，"
                    f"{len(render_res.trajectories)} 笔画 ({render_res.total_duration_ms:.0f}ms)，"
                    f"审计 passed={render_res.audit.passed} (errors={render_res.audit.error_count}, warnings={render_res.audit.warning_count})"
                ),
                "data": {
                    "preview_revision": self.preview_revision,
                    "layer_count": len(render_res.layer_metas),
                    "total_strokes": len(render_res.trajectories),
                    "total_points": sum(len(s.points_px) for s in render_res.trajectories),
                    "total_duration_ms": render_res.total_duration_ms,
                    "audit": render_res.audit.model_dump(),
                    "layers": [
                        {
                            "layer_id": m.layer_id,
                            "bbox_norm": m.bbox_norm,
                            "mask_area_px": m.mask_area_px,
                            "stroke_count": m.stroke_count,
                        }
                        for m in render_res.layer_metas
                    ],
                    "visual_paths": {
                        "compare": cmp_path,
                        "composite": comp_path,
                        "trajectory": traj_path,
                    },
                },
                "visual_image": render_res.compare_grid_image,
                "visual_path": cmp_path,
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "confirm_visual_review":
            rev = int(args.get("preview_revision", -1))
            if self.last_render is None or rev != self.preview_revision or rev != self.doc_revision:
                return {
                    "ok": False,
                    "summary": f"预览版本不匹配（传入={rev}, 当前预览={self.preview_revision}, 文档={self.doc_revision}），请先调用 render_and_verify 并查看最新渲染图。",
                }
            note = str(args.get("note") or args.get("review_note") or "").strip()
            if not note:
                return {"ok": False, "summary": "confirm_visual_review 需要提供具体的看图核验结论 note。"}
            self.confirmed_revision = rev
            self.review_note = note
            res = {"ok": True, "summary": f"已确认审图 rev={rev}: {note[:80]}", "data": {"confirmed_revision": rev}}
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        if name == "finish":
            allow_partial = bool(args.get("allow_partial", False))
            if not self.document.layers and not allow_partial:
                return {"ok": False, "summary": "当前没有任何手写图层，无法结束任务。"}
            if self.last_render is None or self.preview_revision != self.doc_revision:
                return {"ok": False, "summary": "修改图层后尚未重新 render_and_verify，请先渲染验收再 finish。"}
            if self.confirmed_revision != self.doc_revision and not allow_partial:
                return {
                    "ok": False,
                    "summary": f"尚未对最新预览 rev={self.doc_revision} 调用 confirm_visual_review，请先看图确认再 finish。",
                }
            if not self.last_render.audit.passed and not allow_partial:
                errs = "; ".join(i.message for i in self.last_render.audit.issues if i.severity == "error")
                return {"ok": False, "summary": f"确定性审计仍有错误未修复: {errs}"}
            self.finished = True
            self.finish_summary = str(args.get("summary") or "已完成手写合成与验收")
            res = {
                "ok": True,
                "summary": f"任务完成: {self.finish_summary}",
                "data": {"finished": True, "summary": self.finish_summary, "repair_count": self.repair_count},
            }
            self.history.append({"tool": name, "ok": True, "summary": res["summary"]})
            return res

        return {"ok": False, "summary": f"未知工具 `{name}`"}

    def save_state(self, session_dir: Path) -> None:
        session_dir = Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "base_image_path": self.base_image_path,
            "document": self.document.model_dump(),
            "doc_revision": self.doc_revision,
            "preview_revision": self.preview_revision,
            "confirmed_revision": self.confirmed_revision,
            "review_note": self.review_note,
            "repair_count": self.repair_count,
            "finished": self.finished,
            "finish_summary": self.finish_summary,
            "history": self.history,
            "visual_counter": self._visual_counter,
        }
        (session_dir / "session.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_state(cls, session_dir: Path) -> "AutoDrawSession":
        session_dir = Path(session_dir)
        raw = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
        sess = cls(
            document=DrawDocument(**raw["document"]),
            base_image_path=raw.get("base_image_path"),
            work_dir=session_dir,
        )
        sess.doc_revision = int(raw.get("doc_revision", 0))
        sess.preview_revision = int(raw.get("preview_revision", 0))
        sess.confirmed_revision = int(raw.get("confirmed_revision", -1))
        sess.review_note = str(raw.get("review_note", ""))
        sess.repair_count = int(raw.get("repair_count", 0))
        sess.finished = bool(raw.get("finished", False))
        sess.finish_summary = str(raw.get("finish_summary", ""))
        sess.history = list(raw.get("history", []))
        sess._visual_counter = int(raw.get("visual_counter", 0))
        if sess.document.layers:
            sess.last_render = render_draw_document(sess.document, base_image=sess.base_image)
        return sess

    def export(self, output_dir: Path, *, include_zip: bool = True) -> dict[str, str]:
        if self.last_render is None or self.preview_revision != self.doc_revision:
            self.last_render = render_draw_document(self.document, base_image=self.base_image)
            self.preview_revision = self.doc_revision
        return export_bundle_to_dir(self.last_render, output_dir, include_zip=include_zip)
