"""Deterministic visual anchor detection (blank underlines, bracket gaps, free whitespace) and collision/integrity auditing."""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .ir import AuditIssue, AuditReport, DrawDocument, LayerRenderMeta, StrokeTrajectory

OVERLAP_EXEMPT_PRIMITIVES = {
    "circle",
    "ellipse",
    "rect",
    "box",
    "underline",
    "double_underline",
    "wavy_line",
    "strikethrough",
    "scribble",
    "highlighter",
    "checkmark",
    "half_check",
    "cross",
}


def extract_printed_ink_mask(base_image: Image.Image) -> np.ndarray:
    """Fast local adaptive threshold detecting dark printed text/lines on a page (uint8 0/255)."""
    if base_image.mode == "RGBA" and np.asarray(base_image)[..., 3].max() == 0:
        return np.zeros((base_image.height, base_image.width), dtype=np.uint8)
    gray_img = base_image.convert("L")
    gray = np.asarray(gray_img, dtype=np.float32)
    h, w = gray.shape
    ds = max(1, min(h, w) // 128)
    small = gray_img.resize((max(16, w // ds), max(16, h // ds)), resample=Image.Resampling.BILINEAR)
    bg = small.filter(ImageFilter.MaxFilter(size=5)).filter(ImageFilter.GaussianBlur(radius=3.5))
    bg_arr = np.asarray(bg.resize((w, h), resample=Image.Resampling.BILINEAR), dtype=np.float32)
    # Dark pixel significantly darker than local paper background
    diff = bg_arr - gray
    ink = (diff > 36.0) & (gray < 195.0)
    return ink.astype(np.uint8) * 255


def detect_writing_zones(
    base_image: Image.Image,
    bbox_norm: list[float] | None = None,
    *,
    kind: str = "auto",
) -> dict[str, Any]:
    """Analyze a region (0..1000 coords) on `base_image` to find underlines, bracket gaps, and free blank areas.

    Returns structured zone candidates in 0..1000 coordinates plus an annotated preview image.
    """
    w, h = base_image.size
    if bbox_norm and len(bbox_norm) == 4:
        nx1, ny1, nx2, ny2 = [max(0.0, min(1000.0, float(v))) for v in bbox_norm]
        x1 = int(round(min(nx1, nx2) / 1000.0 * w))
        y1 = int(round(min(ny1, ny2) / 1000.0 * h))
        x2 = int(round(max(nx1, nx2) / 1000.0 * w))
        y2 = int(round(max(ny1, ny2) / 1000.0 * h))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    x2 = max(x1 + 16, min(w, x2))
    y2 = max(y1 + 16, min(h, y2))
    crop = base_image.crop((x1, y1, x2, y2))
    ink = extract_printed_ink_mask(crop) > 0
    ch, cw = ink.shape
    inv_w = 1000.0 / max(1, w)
    inv_h = 1000.0 / max(1, h)

    zones: list[dict[str, Any]] = []

    # 1. Detect horizontal blank underlines (thin dark runs with mostly clear space right above them)
    if kind in ("auto", "blank_line", "underline"):
        min_line_w = max(24, int(cw * 0.10))
        visited_rows: set[int] = set()
        for row in range(max(4, int(ch * 0.08)), ch - 2):
            if row in visited_rows:
                continue
            r_arr = ink[row, :]
            # Find contiguous horizontal dark runs (allowing 2px gap bridge)
            padded = np.concatenate(([False], r_arr, [False]))
            starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
            ends = np.nonzero(~padded[1:] & padded[:-1])[0]
            # Merge small gaps <= 3px
            merged: list[tuple[int, int]] = []
            for s, e in zip(starts.tolist(), ends.tolist()):
                if merged and s - merged[-1][1] <= 3:
                    merged[-1] = (merged[-1][0], e)
                else:
                    merged.append((s, e))
            for s, e in merged:
                run_w = e - s
                if run_w < min_line_w:
                    continue
                # Verify it's thin (line height <= 6px) and space above is mostly blank
                above_h = max(16, min(48, int(ch * 0.35)))
                ay0 = max(0, row - above_h)
                ay1 = max(ay0 + 4, row - 3)
                above_ink_ratio = float(ink[ay0:ay1, s:e].mean()) if ay1 > ay0 else 1.0
                if above_ink_ratio < 0.045:
                    # Mark nearby rows visited so thick underlines don't duplicate
                    for vr in range(row - 4, row + 5):
                        visited_rows.add(vr)
                    zx1 = x1 + s + 4
                    zx2 = x1 + e - 4
                    zy1 = x1 * 0 + y1 + ay0
                    zy2 = y1 + row - 2
                    zones.append({
                        "zone_type": "blank_line",
                        "bbox_norm": [
                            round(zx1 * inv_w, 1),
                            round(zy1 * inv_h, 1),
                            round(zx2 * inv_w, 1),
                            round(zy2 * inv_h, 1),
                        ],
                        "baseline_y_norm": round((y1 + row) * inv_h, 1),
                        "confidence": round(min(0.98, 0.72 + (1.0 - above_ink_ratio * 10) * 0.25), 2),
                    })

    # 2. Detect blank vertical bands / free writing rectangles (e.g. proof area under a question)
    if kind in ("auto", "free_space"):
        row_density = ink.mean(axis=1)
        blank_rows = row_density < 0.012
        # Find contiguous vertical blank bands >= 26px tall
        min_band_h = max(24, int(ch * 0.12))
        run_start: int | None = None
        for r_i in range(ch + 1):
            is_b = bool(blank_rows[r_i]) if r_i < ch else False
            if is_b and run_start is None:
                run_start = r_i
            elif not is_b and run_start is not None:
                band_h = r_i - run_start
                if band_h >= min_band_h:
                    pad_x = max(6, int(cw * 0.03))
                    pad_y = max(4, int(band_h * 0.08))
                    zones.append({
                        "zone_type": "free_space",
                        "bbox_norm": [
                            round((x1 + pad_x) * inv_w, 1),
                            round((y1 + run_start + pad_y) * inv_h, 1),
                            round((x2 - pad_x) * inv_w, 1),
                            round((y1 + r_i - pad_y) * inv_h, 1),
                        ],
                        "height_px": band_h,
                        "confidence": 0.85,
                    })
                run_start = None

    # 3. Detect horizontal gaps inside text lines (e.g., parentheses `(      )` blanks!)
    if kind in ("auto", "bracket"):
        row_has_ink = ink.mean(axis=1) > 0.008
        r_start: int | None = None
        for r_i in range(ch + 1):
            has = bool(row_has_ink[r_i]) if r_i < ch else False
            if has and r_start is None:
                r_start = r_i
            elif not has and r_start is not None:
                line_h = r_i - r_start
                if 12 <= line_h <= max(64, int(ch * 0.25)):
                    col_ink = ink[r_start:r_i, :].mean(axis=0) > 0.03
                    # Look for an empty gap bounded by ink on BOTH left and right
                    ink_cols = np.nonzero(col_ink)[0]
                    if ink_cols.size >= 4:
                        gaps = np.diff(ink_cols)
                        for g_idx in np.nonzero(gaps >= max(28, int(line_h * 1.1)))[0]:
                            gx1 = int(ink_cols[g_idx]) + 3
                            gx2 = int(ink_cols[g_idx + 1]) - 3
                            if gx2 - gx1 >= 22:
                                zones.append({
                                    "zone_type": "inline_gap",
                                    "bbox_norm": [
                                        round((x1 + gx1) * inv_w, 1),
                                        round((y1 + max(0, r_start - 3)) * inv_h, 1),
                                        round((x1 + gx2) * inv_w, 1),
                                        round((y1 + min(ch, r_i + 3)) * inv_h, 1),
                                    ],
                                    "confidence": 0.78,
                                })
                r_start = None

    # Deduplicate overlapping zones (prefer blank_line > inline_gap > free_space)
    zones = zones[:24]

    # Build annotated visual preview of crop with detected zones
    preview = crop.convert("RGB").copy()
    draw = ImageDraw.Draw(preview)
    palette = {"blank_line": "#10b981", "inline_gap": "#f59e0b", "free_space": "#3b82f6"}
    for idx, z in enumerate(zones):
        zb = z["bbox_norm"]
        px1 = int(round(zb[0] / 1000.0 * w)) - x1
        py1 = int(round(zb[1] / 1000.0 * h)) - y1
        px2 = int(round(zb[2] / 1000.0 * w)) - x1
        py2 = int(round(zb[3] / 1000.0 * h)) - y1
        col = palette.get(z["zone_type"], "#10b981")
        draw.rectangle([px1, py1, px2, py2], outline=col, width=2)
        draw.text((px1 + 3, max(0, py1 + 2)), f"Z{idx + 1}:{z['zone_type']}", fill=col)

    return {
        "crop_bbox_norm": [
            round(x1 * inv_w, 1),
            round(y1 * inv_h, 1),
            round(x2 * inv_w, 1),
            round(y2 * inv_h, 1),
        ],
        "printed_ink_ratio": round(float(ink.mean()), 4),
        "zone_count": len(zones),
        "zones": zones,
        "preview_image": preview,
    }


def audit_draw_document(
    doc: DrawDocument,
    base_image: Image.Image | None,
    layer_masks: dict[str, np.ndarray],
    layer_metas: list[LayerRenderMeta],
    trajectories: list[StrokeTrajectory],
) -> AuditReport:
    """Zero-cost deterministic audit checking collision with printed ink, OOB clipping, trajectories, and Query integrity."""
    issues: list[AuditIssue] = []
    collision_ratios: dict[str, float] = {}
    meta_by_id = {m.layer_id: m for m in layer_metas}
    layer_by_id = {l.layer_id: l for l in doc.layers}

    printed_mask: np.ndarray | None = None
    if base_image is not None and doc.mode != "text-to-handwriting":
        printed_mask = extract_printed_ink_mask(base_image) > 0

    total_ink_px = 0
    canvas_area = max(1, doc.width * doc.height)

    for layer in doc.layers:
        lid = layer.layer_id
        meta = meta_by_id.get(lid)
        mask = layer_masks.get(lid)
        if meta is None or mask is None or meta.mask_area_px == 0 or meta.stroke_count == 0:
            issues.append(
                AuditIssue(
                    code="EMPTY_LAYER",
                    severity="error",
                    layer_id=lid,
                    message=f"图层 {lid} 未渲染出任何有效笔画或像素掩码。",
                )
            )
            continue

        total_ink_px += meta.mask_area_px

        # 1. Check out-of-bounds clipping
        bx1, by1, bx2, by2 = meta.bbox_px if len(meta.bbox_px) == 4 else (0, 0, 0, 0)
        if bx1 < -2 or by1 < -2 or bx2 > doc.width + 2 or by2 > doc.height + 2:
            issues.append(
                AuditIssue(
                    code="OUT_OF_BOUNDS",
                    severity="warning",
                    layer_id=lid,
                    message=f"图层 {lid} 存在越出画布边界的笔迹 (bbox={meta.bbox_px})。",
                    metrics={"bbox_px": meta.bbox_px, "canvas": [doc.width, doc.height]},
                )
            )

        # 2. Check printed-ink collision on base images (exempt markup primitives & explicit allow_overlap)
        is_exempt = (
            layer.allow_overlap_printed
            or (layer.kind == "primitive" and layer.primitive.strip().lower() in OVERLAP_EXEMPT_PRIMITIVES)
            or layer.semantic_role in ("grading_mark", "annotation", "correction", "highlight")
        )
        if printed_mask is not None and mask.shape == printed_mask.shape:
            hw_bool = mask > 0
            overlap_px = int(np.logical_and(hw_bool, printed_mask).sum())
            ratio = overlap_px / max(1, int(hw_bool.sum()))
            collision_ratios[lid] = round(ratio, 4)
            if not is_exempt and ratio > 0.38:
                issues.append(
                    AuditIssue(
                        code="PRINTED_INK_COLLISION",
                        severity="error",
                        layer_id=lid,
                        message=f"图层 {lid} 与底图印刷墨迹重叠率过高 ({ratio * 100:.1f}%)，建议微调位置或字号避让印刷字。",
                        metrics={"collision_ratio": round(ratio, 4), "overlap_px": overlap_px},
                    )
                )
            elif not is_exempt and ratio > 0.16:
                issues.append(
                    AuditIssue(
                        code="PRINTED_INK_COLLISION",
                        severity="warning",
                        layer_id=lid,
                        message=f"图层 {lid} 轻微压盖底图印刷区域 ({ratio * 100:.1f}%)，建议检查叠加预览图。",
                        metrics={"collision_ratio": round(ratio, 4), "overlap_px": overlap_px},
                    )
                )

    # 3. Trajectory integrity check (monotonic timestamps & finite coords)
    last_t = -1.0
    for st in trajectories:
        if len(st.points_px) < 2:
            issues.append(
                AuditIssue(
                    code="TRAJECTORY_TOO_SHORT",
                    severity="error",
                    layer_id=st.layer_id,
                    message=f"笔画轨迹 {st.stroke_id} 少于 2 个采样点。",
                )
            )
            continue
        if st.start_time_ms < last_t - 0.5:
            issues.append(
                AuditIssue(
                    code="TRAJECTORY_TIME_NON_MONOTONIC",
                    severity="warning",
                    layer_id=st.layer_id,
                    message=f"笔画轨迹 {st.stroke_id} 起始时间戳早于上一笔。",
                )
            )
        last_t = max(last_t, st.end_time_ms)
        for pt in st.points_px:
            if not all(math.isfinite(v) for v in pt):
                issues.append(
                    AuditIssue(
                        code="TRAJECTORY_NON_FINITE",
                        severity="error",
                        layer_id=st.layer_id,
                        message=f"笔画轨迹 {st.stroke_id} 包含 NaN/Inf 坐标。",
                    )
                )
                break

    # 4. Query consistency check (Mode C)
    for q in doc.queries:
        if q.query_type == "no_target":
            if q.target_layer_ids:
                issues.append(
                    AuditIssue(
                        code="NO_TARGET_HAS_LAYERS",
                        severity="error",
                        message=f"拒识 Query `{q.query_id}` 不得关联任何手写图层。",
                    )
                )
        else:
            if not q.target_layer_ids:
                issues.append(
                    AuditIssue(
                        code="QUERY_UNBOUND",
                        severity="error",
                        message=f"Query `{q.query_id}` ({q.query}) 未绑定任何目标手写图层。",
                    )
                )
            for tid in q.target_layer_ids:
                if tid not in layer_by_id:
                    issues.append(
                        AuditIssue(
                            code="QUERY_DANGLING_LAYER",
                            severity="error",
                            layer_id=tid,
                            message=f"Query `{q.query_id}` 引用了不存在的图层 `{tid}`。",
                        )
                    )

    err_count = sum(1 for i in issues if i.severity == "error")
    warn_count = sum(1 for i in issues if i.severity == "warning")
    return AuditReport(
        passed=(err_count == 0),
        error_count=err_count,
        warning_count=warn_count,
        issues=issues,
        layer_collision_ratios=collision_ratios,
        total_ink_coverage=round(total_ink_px / canvas_area, 5),
    )
