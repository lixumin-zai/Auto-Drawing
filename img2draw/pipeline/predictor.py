"""Pure End-to-End Full-Image Writing Trajectory Predictor (ZERO Line Detector, ZERO Box Detector!).

Takes ANY arbitrary image (single-line crop, multi-line paragraph, full exam page, giant title/wide-span handwriting):
1. Aspect-preserving fits & background-pads into the model's canonical `768 x 768` canvas (or runs directly if already `768 x 768`).
2. Runs ONE single end-to-end forward pass (`VLM + 2D Center Cursor + Stride-2 FPN + Dual-Scale Flow Matching`).
3. Maps all predicted global strokes & 2D centers directly back to exact original image pixel coordinates `(W, H)`!
"""
from __future__ import annotations

import time
from typing import Any
from xml.sax.saxutils import escape
import numpy as np
from PIL import Image, ImageDraw

from ..models.img2draw_model import Img2DrawModel
from .line_detector import compute_foreground_ink_mask, estimate_background_rgb


def resize_dynamic_native(
    img: Image.Image,
    *,
    min_pixels: int = 384 * 512,
    max_pixels: int = 1024 * 1024,
    align: int = 32,
) -> tuple[Image.Image, dict[str, float]]:
    """True Native Multi-Resolution Aspect-Preserving Resize (ZERO letterbox padding, ZERO cropping!).

    Snaps ANY uploaded image `(W, H)` to the nearest `align`-divisible resolution preserving its exact
    aspect ratio inside `[min_pixels, max_pixels]`. Returns exact inverse scale back to original `(W, H)`.
    """
    import math

    rgb = img.convert("RGB")
    W, H = rgb.size
    area = max(1.0, float(W * H))
    scale = 1.0
    if area > float(max_pixels):
        scale = math.sqrt(float(max_pixels) / area)
    elif area < float(min_pixels):
        scale = math.sqrt(float(min_pixels) / area)
    new_w = max(align * 8, min(1408, int(round(W * scale / align)) * align))
    new_h = max(align * 8, min(1408, int(round(H * scale / align)) * align))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS) if (new_w, new_h) != (W, H) else rgb
    return resized, {
        "scale_x": new_w / max(1.0, float(W)),
        "scale_y": new_h / max(1.0, float(H)),
        "off_x": 0.0,
        "off_y": 0.0,
    }


def pad_image_to_canvas(
    img: Image.Image,
    canvas_width: int = 768,
    canvas_height: int = 768,
    bg_rgb: tuple[int, int, int] | None = None,
) -> tuple[Image.Image, dict[str, float]]:
    """Aspect-preserving fit + natural paper/canvas background padding into `(canvas_width, canvas_height)`.
    NO line splitting, NO cropping! Returns exact inverse affine transform back to original `(W, H)`.
    """
    rgb = img.convert("RGB")
    W, H = rgb.size
    if W == canvas_width and H == canvas_height:
        return rgb, {"scale": 1.0, "off_x": 0.0, "off_y": 0.0}

    if bg_rgb is None:
        bg_rgb = estimate_background_rgb(rgb)

    scale = min(canvas_width / max(1.0, float(W)), canvas_height / max(1.0, float(H)))
    new_w = max(8, min(canvas_width, int(round(W * scale))))
    new_h = max(8, min(canvas_height, int(round(H * scale))))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (canvas_width, canvas_height), bg_rgb)
    off_x = (canvas_width - new_w) // 2
    off_y = (canvas_height - new_h) // 2
    canvas.paste(resized, (off_x, off_y))

    return canvas, {
        "scale_x": new_w / max(1.0, float(W)),
        "scale_y": new_h / max(1.0, float(H)),
        "off_x": float(off_x),
        "off_y": float(off_y),
    }


def _sample_stroke_color_hex(
    img_arr: np.ndarray,
    points_px: list[list[float]],
    bg_rgb: tuple[int, int, int],
) -> str:
    H, W, _ = img_arr.shape
    bg = np.array(bg_rgb, dtype=np.float32)
    samples: list[np.ndarray] = []
    for pt in points_px:
        x = int(round(pt[0]))
        y = int(round(pt[1]))
        if 0 <= x < W and 0 <= y < H:
            patch = img_arr[max(0, y - 1):min(H, y + 2), max(0, x - 1):min(W, x + 2)].reshape(-1, 3)
            dists = np.linalg.norm(patch - bg[None, :], axis=-1)
            best = patch[int(np.argmax(dists))]
            if dists.max() > 28.0:
                samples.append(best)
    if not samples:
        return "#1e293b" if sum(bg_rgb) > 300 else "#f1f5f9"
    med = np.median(np.stack(samples, axis=0), axis=0)
    return "#{:02x}{:02x}{:02x}".format(
        int(np.clip(med[0], 0, 255)),
        int(np.clip(med[1], 0, 255)),
        int(np.clip(med[2], 0, 255)),
    )


def build_svg_from_trajectories(
    width: int,
    height: int,
    strokes: list[dict[str, Any]],
) -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '  <g id="predicted_trajectories">',
    ]
    for st in strokes:
        pts = st.get("points_px") or []
        if len(pts) < 2:
            continue
        d_parts = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"] + [f"L {p[0]:.2f} {p[1]:.2f}" for p in pts[1:]]
        src = escape(str(st.get("source_type", "handwritten")))
        ch = escape(str(st.get("char", "")))
        col = escape(str(st.get("color_hex", "#1e293b")))
        sw = float(st.get("base_width_px", 2.0))
        op = "0.35" if st.get("pen_state") == "ligature" else "0.95"
        lines.append(
            f'    <path id="{escape(str(st.get("stroke_id", "s")))}" data-source="{src}" data-char="{ch}" '
            f'data-start-ms="{float(st.get("start_time_ms", 0)):.1f}" '
            f'd="{" ".join(d_parts)}" fill="none" stroke="{col}" stroke-width="{sw:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{op}" />'
        )
    lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines)


def build_ml_sequence_norm(strokes: list[dict[str, Any]], width: int, height: int) -> list[list[float]]:
    ml_seq: list[list[float]] = []
    prev_x, prev_y, prev_t = 0.0, 0.0, 0.0
    inv_w = 1000.0 / max(1, width)
    inv_h = 1000.0 / max(1, height)
    for st in strokes:
        p_flag = 0.5 if st.get("pen_state") == "ligature" else 1.0
        for i, pt in enumerate(st.get("points_px") or []):
            xn = pt[0] * inv_w
            yn = pt[1] * inv_h
            pr = pt[2] if len(pt) >= 3 else 0.8
            t_ms = pt[3] if len(pt) >= 4 else prev_t + 5.0
            if i == 0:
                ml_seq.append([round(xn - prev_x, 3), round(yn - prev_y, 3), 0, round(max(0.0, t_ms - prev_t), 1), 0.0])
            else:
                ml_seq.append([round(xn - prev_x, 3), round(yn - prev_y, 3), p_flag, round(max(0.0, t_ms - prev_t), 1), round(pr, 3)])
            prev_x, prev_y, prev_t = xn, yn, t_ms
    return ml_seq


def render_trajectory_binary_mask(width: int, height: int, strokes: list[dict[str, Any]]) -> np.ndarray:
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for st in strokes:
        if st.get("pen_state") == "ligature":
            continue
        pts = [(p[0], p[1]) for p in (st.get("points_px") or [])]
        if len(pts) < 2:
            continue
        w_px = max(2, int(round(float(st.get("base_width_px", 2.2)))))
        draw.line(pts, fill=255, width=w_px)
        r = w_px * 0.45
        for px, py in pts:
            draw.ellipse([px - r, py - r, px + r, py + r], fill=255)
    return np.asarray(im, dtype=np.uint8) > 127


class FullPageTrajectoryPredictor:
    """Pure End-to-End Full-Image Writing Trajectory Predictor — ZERO Line Detection, ZERO Box Detection!"""

    def __init__(self, model: Img2DrawModel) -> None:
        self.model = model

    def predict_image(
        self,
        pil_image: Image.Image,
        *,
        force_single_line: bool = False,  # Retained purely for API signature compatibility (unused — always full-image E2E!)
        flow_steps: int | None = None,
        max_tokens: int = 320,
        seed: int = 42,
    ) -> dict[str, Any]:
        _ = force_single_line
        t0 = time.perf_counter()
        img = pil_image.convert("RGB")
        W, H = img.size
        img_arr = np.asarray(img, dtype=np.float32)
        bg_rgb = estimate_background_rgb(img)

        if getattr(self.model.cfg, "dynamic_resolution", False):
            canvas_img, tf = resize_dynamic_native(
                img,
                min_pixels=int(getattr(self.model.cfg, "dynamic_min_pixels", 384 * 512)),
                max_pixels=int(getattr(self.model.cfg, "dynamic_max_pixels", 1024 * 1024)),
                align=int(getattr(self.model.cfg, "dynamic_align", 32)),
            )
        else:
            canvas_img, tf = pad_image_to_canvas(
                img,
                canvas_width=self.model.cfg.roi_width,
                canvas_height=self.model.cfg.roi_height,
                bg_rgb=bg_rgb,
            )

        # ONE single end-to-end pass over the ENTIRE image!
        res = self.model.predict_image(
            canvas_img,
            max_tokens=max_tokens,
            flow_steps=flow_steps,
            seed=seed,
        )

        sx = tf.get("scale_x", tf.get("scale", 1.0))
        sy = tf.get("scale_y", tf.get("scale", 1.0))
        ox = tf["off_x"]
        oy = tf["off_y"]
        mean_s = max(0.25, 0.5 * (sx + sy))
        inv_w = 1000.0 / max(1, W)
        inv_h = 1000.0 / max(1, H)

        all_chars: list[dict[str, Any]] = []
        for idx, c in enumerate(res["chars"]):
            cx_c, cy_c = c["center_px"]
            gx_c = float(np.clip((cx_c - ox) / sx, 0.0, W))
            gy_c = float(np.clip((cy_c - oy) / sy, 0.0, H))
            bx1, by1, bx2, by2 = c["bbox_px"]
            gx1 = float(np.clip((bx1 - ox) / sx, 0.0, W))
            gy1 = float(np.clip((by1 - oy) / sy, 0.0, H))
            gx2 = float(np.clip((bx2 - ox) / sx, 0.0, W))
            gy2 = float(np.clip((by2 - oy) / sy, 0.0, H))
            all_chars.append({
                "char_index": idx,
                "line_index": c.get("line_index", 0),
                "char": c["char"],
                "modality": c["modality"],
                "confidence": c["confidence"],
                "center_px": [round(gx_c, 2), round(gy_c, 2)],
                "bbox_px": [round(gx1, 2), round(gy1, 2), round(gx2, 2), round(gy2, 2)],
                "stroke_count": c["stroke_count"],
            })

        all_strokes: list[dict[str, Any]] = []
        for s_idx, st in enumerate(res["strokes"]):
            pts_global: list[list[float]] = []
            pts_norm: list[list[float]] = []
            for pt in st["points_px"]:
                gx = float(np.clip((pt[0] - ox) / sx, 0.0, W))
                gy = float(np.clip((pt[1] - oy) / sy, 0.0, H))
                pts_global.append([round(gx, 2), round(gy, 2), pt[2], pt[3]])
                pts_norm.append([round(gx * inv_w, 2), round(gy * inv_h, 2), pt[2], pt[3]])

            color_hex = _sample_stroke_color_hex(img_arr, pts_global, bg_rgb)
            all_strokes.append({
                "stroke_id": f"s{s_idx:04d}",
                "stroke_index": s_idx,
                "line_index": st.get("line_index", 0),
                "char_index": int(st["char_index"]),
                "char": st["char"],
                "source_type": st["source_type"],
                "confidence": st["confidence"],
                "pen_state": st["pen_state"],
                "color_hex": color_hex,
                "base_width_px": round(max(1.0, float(st["base_width_px"]) / mean_s), 2),
                "start_time_ms": pts_global[0][3],
                "end_time_ms": pts_global[-1][3],
                "points_px": pts_global,
                "points_norm": pts_norm,
            })

        # Summarize logical lines purely from VLM `\n` output (NO line detector!)
        text_lines = res["text"].split("\n") if res["text"] else []
        lines_out = [
            {
                "line_index": li,
                "text": lt,
                "char_count": sum(1 for c in all_chars if c["line_index"] == li),
                "stroke_count": sum(1 for st in all_strokes if st["line_index"] == li),
            }
            for li, lt in enumerate(text_lines)
        ]

        fg_mask = compute_foreground_ink_mask(img)
        pred_mask = render_trajectory_binary_mask(W, H, all_strokes)
        inter = int(np.logical_and(fg_mask, pred_mask).sum())
        union = int(np.logical_or(fg_mask, pred_mask).sum())
        pixel_iou = round(inter / max(1, union), 4)
        pred_prec = round(inter / max(1, int(pred_mask.sum())), 4)
        pred_rec = round(inter / max(1, int(fg_mask.sum())), 4)

        printed_cnt = sum(1 for c in all_chars if c["modality"] == "printed")
        hw_cnt = sum(1 for c in all_chars if c["modality"] == "handwritten")
        sym_cnt = sum(1 for c in all_chars if c["modality"] == "symbol")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "schema_version": "6.0-universal-1024",
            "backbone": self.model.backbone.backbone_name,
            "width": W,
            "height": H,
            "net_resolution": [int(canvas_img.width), int(canvas_img.height)],
            "bg_rgb": list(bg_rgb),
            "full_text": res["text"],
            "raw_decoded": res.get("raw_decoded", res["text"]),
            "raw_token_ids": res.get("raw_token_ids", []),
            "raw_tokens": res.get("raw_tokens", []),
            "total_lines": len(lines_out),
            "total_chars": len(all_chars),
            "printed_chars": printed_cnt,
            "handwritten_chars": hw_cnt,
            "symbol_chars": sym_cnt,
            "total_strokes": len(all_strokes),
            "total_points": sum(len(s["points_px"]) for s in all_strokes),
            "total_duration_ms": res["total_duration_ms"],
            "inference_ms": elapsed_ms,
            "alignment_metrics": {
                "pixel_iou": pixel_iou,
                "precision": pred_prec,
                "recall": pred_rec,
            },
            "lines": lines_out,
            "chars": all_chars,
            "strokes": all_strokes,
            "ml_sequence_norm": build_ml_sequence_norm(all_strokes, W, H),
            "svg": build_svg_from_trajectories(W, H, all_strokes),
        }
