"""Multi-format exporters: composite image, layered binary masks, timestamped writing trajectories
(JSON + ML delta sequence + ordered SVG), meta.json, and 100% mask-labeling compatible Grounding/Question-Det packages.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape
import zipfile
from PIL import Image

from .ir import StrokeTrajectory
from .renderer import LAYER_BADGE_COLORS, RenderResult


def image_to_data_url(img: Image.Image, fmt: str = "PNG", quality: int = 92) -> str:
    buf = io.BytesIO()
    if fmt.upper() in ("JPEG", "JPG"):
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_trajectories_payload(res: RenderResult) -> dict[str, Any]:
    """Build first-class writing trajectory dataset payload (structured strokes + ML delta sequence)."""
    strokes_json = [st.model_dump() for st in res.trajectories]
    # Compact sequential ML array: [dx_norm, dy_norm, pen_down (1|0), dt_ms, pressure]
    # Directly usable by SketchRNN / online handwriting recognition / robot trajectory controllers!
    ml_seq: list[list[float]] = []
    prev_x, prev_y, prev_t = 0.0, 0.0, 0.0
    for st in res.trajectories:
        for i, pt in enumerate(st.points_norm):
            xn, yn, pr, t_ms = pt[0], pt[1], pt[2], pt[3]
            if i == 0:
                # Pen travel jump to stroke start (pen_down = 0)
                ml_seq.append([round(xn - prev_x, 3), round(yn - prev_y, 3), 0, round(max(0.0, t_ms - prev_t), 1), 0.0])
            else:
                # Pen drawing step (pen_down = 1, or 0.5 for faint air-stroke ligature)
                p_flag = 1 if st.pen_state == "down" else 0.5
                ml_seq.append([round(xn - prev_x, 3), round(yn - prev_y, 3), p_flag, round(max(0.0, t_ms - prev_t), 1), pr])
            prev_x, prev_y, prev_t = xn, yn, t_ms

    return {
        "schema_version": "1.0",
        "document_id": res.document.document_id,
        "width": res.document.width,
        "height": res.document.height,
        "coordinate_systems": {
            "points_px": "[x_px, y_px, pressure_0_to_1, time_ms]",
            "points_norm": "[x_0_to_1000, y_0_to_1000, pressure_0_to_1, time_ms]",
            "ml_sequence_norm": "[dx_0_to_1000, dy_0_to_1000, pen_state(0=up,0.5=ligature,1=down), dt_ms, pressure]",
        },
        "total_strokes": len(res.trajectories),
        "total_points": sum(len(st.points_px) for st in res.trajectories),
        "total_duration_ms": res.total_duration_ms,
        "strokes": strokes_json,
        "ml_sequence_norm": ml_seq,
    }


def build_trajectories_svg(res: RenderResult) -> str:
    """Export ordered vector SVG encoding every stroke trajectory, timing, and character attribution."""
    w, h = res.document.width, res.document.height
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
    ]
    by_layer: dict[str, list[StrokeTrajectory]] = {}
    for st in res.trajectories:
        by_layer.setdefault(st.layer_id, []).append(st)

    for layer in res.document.layers:
        lid = escape(layer.layer_id)
        role = escape(layer.semantic_role)
        lines.append(f'  <g id="{lid}" data-semantic-role="{role}" data-kind="{escape(layer.kind)}">')
        for st in by_layer.get(layer.layer_id, []):
            if len(st.points_px) < 2:
                continue
            d_parts = [f"M {st.points_px[0][0]:.2f} {st.points_px[0][1]:.2f}"]
            for pt in st.points_px[1:]:
                d_parts.append(f"L {pt[0]:.2f} {pt[1]:.2f}")
            d_str = " ".join(d_parts)
            op = "0.35" if st.pen_state == "ligature" else "0.92"
            ch_attr = f' data-char="{escape(st.char)}"' if st.char else ""
            lines.append(
                f'    <path id="{escape(st.stroke_id)}" data-stroke-index="{st.stroke_index}" '
                f'data-pen-state="{st.pen_state}" data-start-ms="{st.start_time_ms:.1f}" '
                f'data-end-ms="{st.end_time_ms:.1f}"{ch_attr} '
                f'd="{d_str}" fill="none" stroke="{escape(st.color_hex)}" '
                f'stroke-width="{st.base_width_px:.2f}" stroke-linecap="round" stroke-linejoin="round" opacity="{op}" />'
            )
        lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines)


def build_meta_payload(res: RenderResult) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "document_id": res.document.document_id,
        "mode": res.document.mode,
        "title": res.document.title,
        "instruction": res.document.instruction,
        "width": res.document.width,
        "height": res.document.height,
        "writer_profile": res.document.writer_profile,
        "seed": res.document.seed,
        "total_layers": len(res.layer_metas),
        "total_strokes": len(res.trajectories),
        "total_points": sum(len(st.points_px) for st in res.trajectories),
        "total_duration_ms": res.total_duration_ms,
        "masks": {
            "all_handwriting": "masks/all_handwriting.png",
            "layers": {m.layer_id: f"masks/layers/{m.layer_id}.png" for m in res.layer_metas},
        },
        "layers": [m.model_dump() for m in res.layer_metas],
        "queries": [q.model_dump() for q in res.document.queries],
        "audit": res.audit.model_dump(),
    }


def build_mask_labeling_grounding_exports(
    res: RenderResult,
    *,
    embed_image_data_url: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build 100% mask-labeling compatible Grounding Studio `project.json` and `annotations.json`."""
    img_id = f"im-{res.document.document_id}"
    file_name = "composite.png"
    elements: list[dict[str, Any]] = []
    layer_to_el: dict[str, str] = {}

    for idx, meta in enumerate(res.layer_metas):
        el_id = f"el-{meta.layer_id}"
        layer_to_el[meta.layer_id] = el_id
        col = LAYER_BADGE_COLORS[idx % len(LAYER_BADGE_COLORS)]
        # Build polygon shape (or line shape for pure line primitives when appropriate)
        shapes: list[dict[str, Any]] = []
        if len(meta.polygon_px) >= 3:
            shapes.append({
                "kind": "polygon",
                "operation": "add",
                "points": [{"x": p[0], "y": p[1]} for p in meta.polygon_px],
            })
        elif len(meta.bbox_px) == 4:
            x1, y1, x2, y2 = meta.bbox_px
            shapes.append({
                "kind": "polygon",
                "operation": "add",
                "points": [{"x": x1, "y": y1}, {"x": x2, "y": y1}, {"x": x2, "y": y2}, {"x": x1, "y": y2}],
            })
        elements.append({
            "id": el_id,
            "name": meta.label or meta.layer_id,
            "color": col,
            "shapes": shapes,
            "mask": f"masks/layers/{meta.layer_id}.png",
            "semantic_role": meta.semantic_role,
            "text_gt": meta.text,
        })

    expressions: list[dict[str, Any]] = []
    if res.document.queries:
        for q in res.document.queries:
            expressions.append({
                "id": q.query_id,
                "text": q.query,
                "category": q.query_type,
                "elementIds": [layer_to_el[lid] for lid in q.target_layer_ids if lid in layer_to_el],
            })
    else:
        # Auto-derive baseline expressions for every handwritten layer + whole-page handwriting
        if elements:
            expressions.append({
                "id": "ex-all-hw",
                "text": "图中的所有手写笔迹",
                "category": "basic_category",
                "elementIds": [e["id"] for e in elements],
            })
        for idx, meta in enumerate(res.layer_metas):
            el_id = layer_to_el[meta.layer_id]
            if meta.kind == "text" and meta.text.strip():
                expressions.append({
                    "id": f"ex-{idx + 1}",
                    "text": f'手写文本"{meta.text.strip()[:40]}"',
                    "category": "text",
                    "elementIds": [el_id],
                })
            else:
                expressions.append({
                    "id": f"ex-{idx + 1}",
                    "text": meta.label or meta.layer_id,
                    "category": "basic_category",
                    "elementIds": [el_id],
                })

    img_record_ann = {
        "id": img_id,
        "file_name": file_name,
        "width": res.document.width,
        "height": res.document.height,
        "status": "done" if res.audit.passed else "in_progress",
        "description": res.document.instruction or res.document.title,
        "elements": elements,
        "expressions": expressions,
    }
    annotations_json = {
        "version": 1,
        "coordinate_system": "image_pixels",
        "task": "referring_segmentation",
        "source": "auto-draw-studio",
        "images": [img_record_ann],
    }

    img_record_proj = {
        "id": img_id,
        "name": file_name,
        "src": image_to_data_url(res.composite_image, "PNG") if embed_image_data_url else file_name,
        "width": res.document.width,
        "height": res.document.height,
        "status": "done" if res.audit.passed else "in_progress",
        "description": res.document.instruction or res.document.title,
        "elements": elements,
        "expressions": expressions,
    }
    project_json = {
        "version": 1,
        "task": "grounding",
        "name": res.document.title,
        "images": [img_record_proj],
    }
    return project_json, annotations_json


def build_question_det_handwriting_export(res: RenderResult) -> dict[str, Any]:
    """Build mask-labeling Question-Det + answer_slots compatible handwriting regions payload."""
    regions: list[dict[str, Any]] = []
    for idx, meta in enumerate(res.layer_metas):
        if len(meta.polygon_norm) < 3:
            continue
        regions.append({
            "region_id": f"p0_hw_{meta.layer_id}",
            "page_index": 0,
            "q_label": f"H{idx + 1}",
            "bind_id": f"bind_p0_{meta.layer_id}",
            "parent_bind_id": meta.bind_target,
            "category": "handwritten_answer",
            "geometry_type": "polygon",
            "polygon_norm": meta.polygon_norm,
            "polygon_px": meta.polygon_px,
            "bbox_norm": meta.bbox_norm,
            "bbox_px": meta.bbox_px,
            "text_gt": meta.text,
            "semantic_role": meta.semantic_role,
            "completeness": "complete",
            "color": meta.color_hex,
        })
    return {
        "schema_version": "1.0",
        "source": "auto-draw-studio",
        "document_id": res.document.document_id,
        "document_name": res.document.title,
        "pages": [
            {
                "page_index": 0,
                "image_id": f"im-{res.document.document_id}",
                "image_name": "composite.png",
                "width": res.document.width,
                "height": res.document.height,
                "regions": regions,
                "answer_slots": res.document.answer_slots,
            }
        ],
    }


def export_bundle_to_dir(
    res: RenderResult,
    output_dir: Path,
    *,
    include_zip: bool = True,
) -> dict[str, str]:
    """Write complete deliverable package (images, masks, trajectories, meta, Studio exports, optional ZIP) to disk."""
    out = Path(output_dir)
    masks_layers_dir = out / "masks" / "layers"
    exports_dir = out / "exports"
    masks_layers_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, str] = {}

    comp_path = out / "composite.png"
    res.composite_image.save(comp_path, format="PNG")
    paths["composite"] = str(comp_path)

    ink_path = out / "ink_alpha.png"
    res.ink_alpha_image.save(ink_path, format="PNG")
    paths["ink_alpha"] = str(ink_path)

    all_mask_path = out / "masks" / "all_handwriting.png"
    Image.fromarray(res.all_mask_u8, mode="L").save(all_mask_path, format="PNG")
    paths["all_mask"] = str(all_mask_path)

    for lid, m_u8 in res.layer_masks_u8.items():
        lp = masks_layers_dir / f"{lid}.png"
        Image.fromarray(m_u8, mode="L").save(lp, format="PNG")

    traj_payload = build_trajectories_payload(res)
    traj_json_path = out / "trajectories.json"
    traj_json_path.write_text(json.dumps(traj_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["trajectories_json"] = str(traj_json_path)

    traj_svg_path = out / "trajectories.svg"
    traj_svg_path.write_text(build_trajectories_svg(res), encoding="utf-8")
    paths["trajectories_svg"] = str(traj_svg_path)

    doc_path = out / "draw_document.json"
    doc_path.write_text(json.dumps(res.document.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["draw_document"] = str(doc_path)

    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(build_meta_payload(res), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["meta"] = str(meta_path)

    audit_path = out / "audit.json"
    audit_path.write_text(json.dumps(res.audit.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["audit"] = str(audit_path)

    cmp_path = out / "preview_compare.jpg"
    res.compare_grid_image.save(cmp_path, format="JPEG", quality=92)
    paths["preview_compare"] = str(cmp_path)

    mask_ov_path = out / "preview_mask.jpg"
    res.mask_overlay_image.save(mask_ov_path, format="JPEG", quality=92)
    paths["preview_mask"] = str(mask_ov_path)

    traj_prev_path = out / "preview_trajectory.jpg"
    res.trajectory_preview_image.save(traj_prev_path, format="JPEG", quality=92)
    paths["preview_trajectory"] = str(traj_prev_path)

    g_proj, g_ann = build_mask_labeling_grounding_exports(res, embed_image_data_url=True)
    gp_path = exports_dir / "grounding_project.json"
    ga_path = exports_dir / "annotations.json"
    gp_path.write_text(json.dumps(g_proj, ensure_ascii=False, indent=2), encoding="utf-8")
    ga_path.write_text(json.dumps(g_ann, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["grounding_project"] = str(gp_path)
    paths["annotations"] = str(ga_path)

    qd_path = exports_dir / "questions_handwriting.json"
    qd_path.write_text(
        json.dumps(build_question_det_handwriting_export(res), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["questions_handwriting"] = str(qd_path)

    if include_zip:
        zip_path = out / f"{res.document.document_id}-autodraw.zip"
        zip_bytes = export_bundle_to_zip_bytes(res)
        zip_path.write_bytes(zip_bytes)
        paths["zip"] = str(zip_path)

    return paths


def export_bundle_to_zip_bytes(res: RenderResult) -> bytes:
    """Package all deliverables (composite, ink_alpha, masks, trajectories, meta, Studio exports) into an in-memory ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _put_img(arcname: str, img: Image.Image, fmt: str = "PNG") -> None:
            ib = io.BytesIO()
            if fmt == "JPEG":
                img.convert("RGB").save(ib, format="JPEG", quality=92)
            else:
                img.save(ib, format="PNG")
            zf.writestr(arcname, ib.getvalue())

        _put_img("composite.png", res.composite_image, "PNG")
        _put_img("ink_alpha.png", res.ink_alpha_image, "PNG")
        _put_img("masks/all_handwriting.png", Image.fromarray(res.all_mask_u8, mode="L"), "PNG")
        for lid, m_u8 in res.layer_masks_u8.items():
            _put_img(f"masks/layers/{lid}.png", Image.fromarray(m_u8, mode="L"), "PNG")

        _put_img("preview_compare.jpg", res.compare_grid_image, "JPEG")
        _put_img("preview_mask.jpg", res.mask_overlay_image, "JPEG")
        _put_img("preview_trajectory.jpg", res.trajectory_preview_image, "JPEG")

        zf.writestr("trajectories.json", json.dumps(build_trajectories_payload(res), ensure_ascii=False, indent=2))
        zf.writestr("trajectories.svg", build_trajectories_svg(res))
        zf.writestr("draw_document.json", json.dumps(res.document.model_dump(), ensure_ascii=False, indent=2))
        zf.writestr("meta.json", json.dumps(build_meta_payload(res), ensure_ascii=False, indent=2))
        zf.writestr("audit.json", json.dumps(res.audit.model_dump(), ensure_ascii=False, indent=2))

        g_proj, g_ann = build_mask_labeling_grounding_exports(res, embed_image_data_url=True)
        zf.writestr("exports/grounding_project.json", json.dumps(g_proj, ensure_ascii=False, indent=2))
        zf.writestr("exports/annotations.json", json.dumps(g_ann, ensure_ascii=False, indent=2))
        zf.writestr(
            "exports/questions_handwriting.json",
            json.dumps(build_question_det_handwriting_export(res), ensure_ascii=False, indent=2),
        )
    return buf.getvalue()
