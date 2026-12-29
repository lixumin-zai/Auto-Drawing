"""End-to-end deterministic handwriting, SVG, trajectory, mask, and optical composite render orchestrator."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any
import numpy as np
from PIL import Image, ImageDraw

from .brush import extract_tight_polygon_from_mask, hex_to_rgb01, rasterize_trajectories_to_layer
from .compositor import composite_ink_layers, generate_paper_image, warp_trajectories_perspective
from .formula_layout import layout_text_in_box
from .ir import (
    AuditReport,
    CharBoxMeta,
    DrawDocument,
    DrawLayer,
    LayerRenderMeta,
    StrokeTrajectory,
    resolve_pen_preset,
    resolve_writer_profile,
)
from .layout_analyzer import audit_draw_document
from .perturbation import perturb_placed_glyphs, perturb_vector_strokes
from .stroke_lib import get_stroke_library
from .svg_rough import generate_primitive_strokes, parse_svg_to_strokes

LAYER_BADGE_COLORS = [
    "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6", "#f97316"
]


@dataclass
class RenderResult:
    document: DrawDocument
    base_image: Image.Image
    composite_image: Image.Image
    ink_alpha_image: Image.Image
    all_mask_u8: np.ndarray
    layer_masks_u8: dict[str, np.ndarray]
    trajectories: list[StrokeTrajectory]
    layer_metas: list[LayerRenderMeta]
    audit: AuditReport
    mask_overlay_image: Image.Image
    trajectory_preview_image: Image.Image
    compare_grid_image: Image.Image
    total_duration_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def _resolve_layer_bbox_px(layer: DrawLayer, width: int, height: int) -> tuple[float, float, float, float]:
    if layer.bbox_norm and len(layer.bbox_norm) == 4:
        x1, y1, x2, y2 = layer.bbox_norm
        return (
            min(x1, x2) / 1000.0 * width,
            min(y1, y2) / 1000.0 * height,
            max(x1, x2) / 1000.0 * width,
            max(y1, y2) / 1000.0 * height,
        )
    if layer.points_norm and len(layer.points_norm) >= 2:
        xs = [p[0] / 1000.0 * width for p in layer.points_norm]
        ys = [p[1] / 1000.0 * height for p in layer.points_norm]
        pad = 12.0
        return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    if layer.anchor_norm and len(layer.anchor_norm) >= 2:
        ax = layer.anchor_norm[0] / 1000.0 * width
        ay = layer.anchor_norm[1] / 1000.0 * height
        w_est = max(120.0, width * 0.45)
        h_est = max(48.0, (layer.font_size_px or 36.0) * 2.0)
        return (ax, ay, min(float(width - 12), ax + w_est), min(float(height - 12), ay + h_est))
    # Default safe centered margin box
    return (width * 0.08, height * 0.08, width * 0.92, height * 0.92)


def _render_mask_overlay(
    composite: Image.Image,
    layer_masks: dict[str, np.ndarray],
    layer_metas: list[LayerRenderMeta],
) -> Image.Image:
    base = composite.convert("RGBA")
    arr = np.asarray(base, dtype=np.float32) / 255.0
    for idx, meta in enumerate(layer_metas):
        mask = layer_masks.get(meta.layer_id)
        if mask is None:
            continue
        r, g, b = hex_to_rgb01(LAYER_BADGE_COLORS[idx % len(LAYER_BADGE_COLORS)])
        m_bool = mask > 0
        # Highlight exact handwritten pixels softly
        arr[m_bool, 0] = arr[m_bool, 0] * 0.40 + r * 0.60
        arr[m_bool, 1] = arr[m_bool, 1] * 0.40 + g * 0.60
        arr[m_bool, 2] = arr[m_bool, 2] * 0.40 + b * 0.60
    out = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="RGBA").convert("RGB")
    draw = ImageDraw.Draw(out)
    for idx, meta in enumerate(layer_metas):
        col = LAYER_BADGE_COLORS[idx % len(LAYER_BADGE_COLORS)]
        if len(meta.polygon_px) >= 3:
            pts = [(p[0], p[1]) for p in meta.polygon_px] + [(meta.polygon_px[0][0], meta.polygon_px[0][1])]
            draw.line(pts, fill=col, width=2)
        if len(meta.bbox_px) == 4:
            bx1, by1, _bx2, _by2 = meta.bbox_px
            tag = f"{meta.layer_id} ({meta.stroke_count}笔)"
            tx, ty = int(max(2, bx1)), int(max(2, by1 - 16))
            tw = len(tag) * 7 + 12
            draw.rectangle([tx, ty, tx + tw, ty + 15], fill=col)
            draw.text((tx + 4, ty + 2), tag, fill="#ffffff")
    return out


def _time_gradient_color(frac: float) -> tuple[int, int, int]:
    """Blue -> Cyan -> Emerald -> Amber -> Red gradient encoding chronological stroke order."""
    stops = [
        (0.0, (37, 99, 235)),
        (0.30, (6, 182, 212)),
        (0.55, (16, 185, 129)),
        (0.80, (245, 158, 11)),
        (1.0, (239, 68, 68)),
    ]
    f = max(0.0, min(1.0, frac))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if f <= t1:
            u = (f - t0) / max(1e-6, t1 - t0)
            return (
                int(c0[0] + (c1[0] - c0[0]) * u),
                int(c0[1] + (c1[1] - c0[1]) * u),
                int(c0[2] + (c1[2] - c0[2]) * u),
            )
    return stops[-1][1]


def _render_trajectory_preview(
    base_image: Image.Image,
    trajectories: list[StrokeTrajectory],
) -> Image.Image:
    """Visualize exact writing trajectories colored by time order with pen-down start markers & air-travel links."""
    # Dim base slightly so colored trajectory order pops clearly
    if base_image.mode == "RGBA" and np.asarray(base_image)[..., 3].max() == 0:
        bg = Image.new("RGB", base_image.size, (250, 250, 248))
    else:
        arr = np.asarray(base_image.convert("RGB"), dtype=np.float32) * 0.45 + 255.0 * 0.55
        bg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    draw = ImageDraw.Draw(bg)
    total = max(1, len(trajectories) - 1)
    prev_end: tuple[float, float] | None = None

    for idx, st in enumerate(trajectories):
        pts = [(p[0], p[1]) for p in st.points_px]
        if len(pts) < 2:
            continue
        # Light dashed travel line between strokes showing pen-up movement
        if prev_end is not None:
            x0, y0 = prev_end
            x1, y1 = pts[0]
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist > 4.0:
                steps = max(2, int(dist / 8.0))
                for k in range(0, steps, 2):
                    a0 = k / steps
                    a1 = min(1.0, (k + 1) / steps)
                    draw.line(
                        [(x0 + (x1 - x0) * a0, y0 + (y1 - y0) * a0), (x0 + (x1 - x0) * a1, y0 + (y1 - y0) * a1)],
                        fill=(185, 195, 210),
                        width=1,
                    )
        col = _time_gradient_color(idx / total)
        w_line = 1 if st.pen_state == "ligature" else 2
        draw.line(pts, fill=col, width=w_line)
        # Green start dot for pen-down
        if st.pen_state == "down":
            sx, sy = pts[0]
            draw.ellipse([sx - 2.5, sy - 2.5, sx + 2.5, sy + 2.5], fill=(22, 163, 74), outline=(255, 255, 255))
        prev_end = pts[-1]

    # Legend bar
    draw.rectangle([8, 8, 310, 30], fill=(20, 24, 34))
    draw.text((14, 13), f"Trajectory Order: {len(trajectories)} strokes (Blue -> Red)", fill=(245, 248, 255))
    return bg


def _build_compare_grid(
    base_image: Image.Image,
    composite: Image.Image,
    mask_overlay: Image.Image,
    traj_preview: Image.Image,
) -> Image.Image:
    """Create a crisp 3-panel visual QA strip: Composite | Mask Overlay | Trajectory Order."""
    panels = [
        ("Composite Handwriting", composite.convert("RGB")),
        ("Exact Masks & Polygons", mask_overlay.convert("RGB")),
        ("Writing Trajectories", traj_preview.convert("RGB")),
    ]
    # Resize panels to fit cleanly within max 1800px total width
    w, h = composite.size
    panel_w = min(w, 560)
    scale = panel_w / max(1, w)
    panel_h = max(120, int(round(h * scale)))
    header_h = 28
    pad = 10
    total_w = len(panels) * panel_w + (len(panels) + 1) * pad
    total_h = panel_h + header_h + pad * 2
    grid = Image.new("RGB", (total_w, total_h), (24, 27, 36))
    draw = ImageDraw.Draw(grid)
    for i, (title, img) in enumerate(panels):
        px = pad + i * (panel_w + pad)
        py = pad + header_h
        resized = img.resize((panel_w, panel_h), resample=Image.Resampling.LANCZOS)
        grid.paste(resized, (px, py))
        draw.text((px + 4, pad + 6), title, fill=(235, 240, 250))
    return grid


def render_draw_document(
    doc: DrawDocument,
    base_image: Image.Image | None = None,
) -> RenderResult:
    """Deterministically render a DrawDocument into composite image, masks, trajectories, metadata, and audit report."""
    if base_image is not None:
        base = base_image.copy()
        w, h = base.size
        doc = doc.model_copy(update={"width": w, "height": h})
    else:
        w, h = int(doc.width), int(doc.height)
        base = generate_paper_image(w, h, preset=doc.paper_preset, params=doc.paper_params, seed=doc.seed)

    stroke_lib = get_stroke_library()
    all_trajectories: list[StrokeTrajectory] = []
    layer_metas: list[LayerRenderMeta] = []
    layer_masks_u8: dict[str, np.ndarray] = {}
    rendered_rgba_layers: list[tuple[np.ndarray, Any]] = []
    all_mask_u8 = np.zeros((h, w), dtype=np.uint8)

    stroke_idx = 0
    cur_t_ms = 0.0
    inv_w = 1000.0 / max(1, w)
    inv_h = 1000.0 / max(1, h)

    for l_idx, layer in enumerate(doc.layers):
        rng = random.Random(doc.seed * 7919 + l_idx * 1009 + layer.seed_offset)
        profile_id = layer.writer_profile or doc.writer_profile
        profile = resolve_writer_profile(profile_id, doc.writer_overrides)
        pen = resolve_pen_preset(
            layer.pen_preset,
            color_override=layer.color_override,
            width_override_px=layer.width_override_px,
        )
        bbox_px = _resolve_layer_bbox_px(layer, w, h)
        pts_in_px = [(p[0] / 1000.0 * w, p[1] / 1000.0 * h) for p in layer.points_norm if len(p) >= 2]

        # Inter-layer movement pause
        if l_idx > 0:
            cur_t_ms += 320.0

        layer_trajs: list[StrokeTrajectory] = []
        char_boxes: list[CharBoxMeta] = []

        is_ruled = (base_image is None and doc.paper_preset == "lined_paper")
        eff_messy = max(0.0, min(2.5, profile.layout_messiness * layer.jitter_scale))

        if layer.kind == "text":
            req_fs = (layer.font_size_px * profile.scale_mult) if layer.font_size_px is not None else None
            placed_glyphs, chosen_fs = layout_text_in_box(
                layer.text,
                bbox_px=bbox_px,
                font_size_px=req_fs,
                line_spacing=layer.line_spacing,
                align=layer.align,
                auto_fit=layer.auto_fit,
                wrap=layer.wrap,
                hershey_font=profile.hershey_font,
                neural_hand=profile.neural_hand,
                stroke_lib=stroke_lib,
                rng=rng,
                messiness=eff_messy,
                ruled_lines=is_ruled,
            )
            # Keep physical pen tip thickness realistic & nearly constant across page sizes
            if layer.width_override_px is None and pen.pen_type != "highlighter":
                auto_w = max(1.35, min(3.6, (chosen_fs / 34.0) ** 0.45 * pen.base_width_px))
                pen = pen.model_copy(update={"base_width_px": round(auto_w, 2)})

            layer_trajs, stroke_idx, cur_t_ms = perturb_placed_glyphs(
                placed_glyphs,
                layer_id=layer.layer_id,
                semantic_role=layer.semantic_role,
                profile=profile,
                pen=pen,
                canvas_w=w,
                canvas_h=h,
                jitter_scale=layer.jitter_scale,
                ligature_override=layer.ligature_override,
                rotation_deg=layer.rotation_deg,
                ruled_lines=is_ruled,
                start_stroke_index=stroke_idx,
                start_time_ms=cur_t_ms,
                rng=rng,
            )
        elif layer.kind == "svg":
            raw_strokes = parse_svg_to_strokes(layer.svg, bbox_px=bbox_px, rng=rng, messiness=eff_messy)
            ref_scale = max(24.0, min(bbox_px[2] - bbox_px[0], bbox_px[3] - bbox_px[1]) * 0.35)
            passes = int(layer.primitive_params.get("passes", 1))
            is_ruler = bool(layer.primitive_params.get("ruler", False))
            layer_trajs, stroke_idx, cur_t_ms = perturb_vector_strokes(
                raw_strokes,
                layer_id=layer.layer_id,
                semantic_role=layer.semantic_role,
                source="svg_path",
                profile=profile,
                pen=pen,
                canvas_w=w,
                canvas_h=h,
                ref_scale_px=ref_scale,
                jitter_scale=layer.jitter_scale,
                is_ruler=is_ruler,
                passes=passes,
                rotation_deg=layer.rotation_deg,
                start_stroke_index=stroke_idx,
                start_time_ms=cur_t_ms,
                rng=rng,
            )
        elif layer.kind == "primitive":
            prim = (layer.primitive or "checkmark").strip().lower()
            raw_strokes = generate_primitive_strokes(
                prim,
                bbox_px=bbox_px,
                points_px=pts_in_px,
                params=layer.primitive_params,
                rng=rng,
            )
            ref_scale = max(22.0, min(bbox_px[2] - bbox_px[0], bbox_px[3] - bbox_px[1]) * 0.42)
            is_ruler = prim in ("dashed_line", "right_angle") or bool(layer.primitive_params.get("ruler", False))
            passes = int(layer.primitive_params.get("passes", 1))
            layer_trajs, stroke_idx, cur_t_ms = perturb_vector_strokes(
                raw_strokes,
                layer_id=layer.layer_id,
                semantic_role=layer.semantic_role,
                source=f"primitive_{prim}",
                profile=profile,
                pen=pen,
                canvas_w=w,
                canvas_h=h,
                ref_scale_px=ref_scale,
                jitter_scale=layer.jitter_scale,
                is_ruler=is_ruler,
                passes=passes,
                rotation_deg=layer.rotation_deg,
                start_stroke_index=stroke_idx,
                start_time_ms=cur_t_ms,
                rng=rng,
            )
        elif layer.kind == "freehand":
            raw_strokes = [
                [(p[0] / 1000.0 * w, p[1] / 1000.0 * h) for p in st if len(p) >= 2]
                for st in layer.freehand_strokes_norm
            ]
            if not raw_strokes and len(pts_in_px) >= 2:
                raw_strokes = [pts_in_px]
            layer_trajs, stroke_idx, cur_t_ms = perturb_vector_strokes(
                raw_strokes,
                layer_id=layer.layer_id,
                semantic_role=layer.semantic_role,
                source="freehand",
                profile=profile,
                pen=pen,
                canvas_w=w,
                canvas_h=h,
                ref_scale_px=36.0,
                jitter_scale=layer.jitter_scale,
                rotation_deg=layer.rotation_deg,
                start_stroke_index=stroke_idx,
                start_time_ms=cur_t_ms,
                rng=rng,
            )

        # Optional 4-point perspective homography warp applied BEFORE rasterization so trajectories & masks match 100%!
        if layer.perspective_quad_norm and len(layer.perspective_quad_norm) == 4 and layer_trajs:
            dst_quad_px = [(p[0] / 1000.0 * w, p[1] / 1000.0 * h) for p in layer.perspective_quad_norm]
            layer_trajs = warp_trajectories_perspective(layer_trajs, bbox_px, dst_quad_px, w, h)

        # Group char boxes from final trajectories (post-perturbation & post-perspective!)
        by_char: dict[int, list[StrokeTrajectory]] = {}
        for st in layer_trajs:
            if st.char_index is not None and st.pen_state == "down":
                by_char.setdefault(st.char_index, []).append(st)
        for c_idx in sorted(by_char.keys()):
            c_sts = by_char[c_idx]
            cxs = [p[0] for st in c_sts for p in st.points_px]
            cys = [p[1] for st in c_sts for p in st.points_px]
            if cxs and cys:
                cbx = [round(min(cxs), 2), round(min(cys), 2), round(max(cxs), 2), round(max(cys), 2)]
                char_boxes.append(
                    CharBoxMeta(
                        char_index=c_idx,
                        char=c_sts[0].char or "",
                        source=c_sts[0].source,
                        bbox_px=cbx,
                        bbox_norm=[
                            round(cbx[0] * inv_w, 2),
                            round(cbx[1] * inv_h, 2),
                            round(cbx[2] * inv_w, 2),
                            round(cbx[3] * inv_h, 2),
                        ],
                        stroke_ids=[st.stroke_id for st in c_sts],
                    )
                )

        # Rasterize trajectories into physical brush RGBA + pixel-exact binary mask
        rgba_layer, mask_u8 = rasterize_trajectories_to_layer(
            layer_trajs, pen, w, h, seed=doc.seed + l_idx * 97 + layer.seed_offset
        )
        rendered_rgba_layers.append((rgba_layer, pen))
        layer_masks_u8[layer.layer_id] = mask_u8
        all_mask_u8 = np.maximum(all_mask_u8, mask_u8)
        all_trajectories.extend(layer_trajs)

        nz_ys, nz_xs = np.nonzero(mask_u8 > 0)
        if nz_xs.size > 0:
            mbx = [float(nz_xs.min()), float(nz_ys.min()), float(nz_xs.max()), float(nz_ys.max())]
            poly_px = extract_tight_polygon_from_mask(mask_u8, pad_px=3.0)
            poly_norm = [[round(p[0] * inv_w, 2), round(p[1] * inv_h, 2)] for p in poly_px]
        else:
            mbx = [round(bbox_px[0], 1), round(bbox_px[1], 1), round(bbox_px[2], 1), round(bbox_px[3], 1)]
            poly_px = []
            poly_norm = []

        layer_metas.append(
            LayerRenderMeta(
                layer_id=layer.layer_id,
                label=layer.label or layer.text[:24] or layer.primitive or layer.kind,
                kind=layer.kind,
                semantic_role=layer.semantic_role,
                text=layer.text,
                bind_target=layer.bind_target,
                query_refs=list(layer.query_refs),
                pen_preset=pen.pen_id,
                color_hex=pen.color_hex,
                bbox_px=[round(v, 2) for v in mbx],
                bbox_norm=[
                    round(mbx[0] * inv_w, 2),
                    round(mbx[1] * inv_h, 2),
                    round(mbx[2] * inv_w, 2),
                    round(mbx[3] * inv_h, 2),
                ],
                polygon_px=poly_px,
                polygon_norm=poly_norm,
                mask_area_px=int((mask_u8 > 0).sum()),
                stroke_count=len(layer_trajs),
                point_count=sum(len(st.points_px) for st in layer_trajs),
                start_time_ms=layer_trajs[0].start_time_ms if layer_trajs else 0.0,
                end_time_ms=layer_trajs[-1].end_time_ms if layer_trajs else 0.0,
                char_boxes=char_boxes,
            )
        )

    composite_img, pure_ink_img = composite_ink_layers(base, rendered_rgba_layers, doc.compositor_config)
    audit = audit_draw_document(
        doc,
        base_image if base_image is not None else None,
        layer_masks_u8,
        layer_metas,
        all_trajectories,
    )
    mask_overlay = _render_mask_overlay(composite_img, layer_masks_u8, layer_metas)
    traj_preview = _render_trajectory_preview(base, all_trajectories)
    compare_grid = _build_compare_grid(base, composite_img, mask_overlay, traj_preview)

    return RenderResult(
        document=doc,
        base_image=base,
        composite_image=composite_img,
        ink_alpha_image=pure_ink_img,
        all_mask_u8=all_mask_u8,
        layer_masks_u8=layer_masks_u8,
        trajectories=all_trajectories,
        layer_metas=layer_metas,
        audit=audit,
        mask_overlay_image=mask_overlay,
        trajectory_preview_image=traj_preview,
        compare_grid_image=compare_grid,
        total_duration_ms=round(cur_t_ms, 1),
    )
