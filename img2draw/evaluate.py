"""Real Full-Image Autoregressive + Flow Matching Evaluation Suite for Img2Draw V4
(Zero-Box, Zero-Line-Detector, Direct End-to-End Full-Page & Multi-Regime Benchmark).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image, ImageDraw
import torch

from .config import BackboneConfig, FlowHeadConfig, ModelConfig, Pen3DConfig
from .data.dataset import Img2DrawFullImageDataset
from .models.img2draw_model import Img2DrawModel
from .pipeline.predictor import FullPageTrajectoryPredictor, render_trajectory_binary_mask


def _edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


@torch.no_grad()
def evaluate_model_on_val(
    model: Img2DrawModel,
    val_ds: Img2DrawFullImageDataset,
    *,
    max_samples: int = 40,
    flow_steps: int | None = None,
) -> dict[str, Any]:
    """Run REAL full-image autoregressive `predict_image(...)` inference on held-out validation images."""
    model.eval()
    steps = int(flow_steps or model.cfg.flow.num_infer_steps)
    n = min(max_samples, len(val_ds))
    W, H = model.cfg.roi_width, model.cfg.roi_height

    total_edits = 0
    total_gt_chars = 0
    exact_matches = 0
    center_errs_px: list[float] = []
    mod_correct = 0
    mod_total = 0
    pixel_ious: list[float] = []
    sample_preview = {"gt": "", "pred": ""}

    for i in range(n):
        item = val_ds[i]
        W, H = item["pil_image"].size
        pred = model.predict_image(item["pil_image"], flow_steps=steps, seed=100 + i)
        gt_text = item["text"]
        pr_text = pred["text"]
        if i == 0:
            sample_preview = {"gt": gt_text, "pred": pr_text}

        gt_clean = gt_text.replace("\n", "").replace(" ", "")
        pr_clean = pr_text.replace("\n", "").replace(" ", "")
        ed = _edit_distance(gt_clean, pr_clean)
        total_edits += ed
        total_gt_chars += max(1, len(gt_clean))
        if gt_clean == pr_clean:
            exact_matches += 1

        # Match aligned inked characters to measure 2D Center Cursor error (px) & Modality Acc
        is_ink = item["is_ink"].numpy() > 0.5
        gt_ink_chars = [c for c, f in zip(item["chars"], is_ink) if f]
        gt_ink_centers = item["centers"].numpy()[is_ink]
        gt_ink_mods = item["modalities"].numpy()[is_ink]
        pr_chars = pred["chars"]

        m_len = min(len(gt_ink_chars), len(pr_chars))
        for j in range(m_len):
            if pr_chars[j]["char"] == gt_ink_chars[j]:
                pc = pr_chars[j]["center_norm"]
                gc = gt_ink_centers[j]
                err_px = float(np.hypot((pc[0] - gc[0]) * W, (pc[1] - gc[1]) * H))
                center_errs_px.append(err_px)
                gt_mod_name = "printed" if gt_ink_mods[j] == 0 else ("handwritten" if gt_ink_mods[j] == 1 else "symbol")
                if pr_chars[j]["modality"] == gt_mod_name:
                    mod_correct += 1
                mod_total += 1

        gt_mask = item["ink_mask"].numpy() > 0.20
        pred_mask = render_trajectory_binary_mask(pred["width"], pred["height"], pred["strokes"])
        inter = int(np.logical_and(gt_mask, pred_mask).sum())
        union = int(np.logical_or(gt_mask, pred_mask).sum())
        pixel_ious.append(inter / max(1, union))

    cer = total_edits / max(1, total_gt_chars)
    return {
        "num_samples": n,
        "cer": round(cer, 4),
        "char_acc": round(max(0.0, 1.0 - cer), 4),
        "exact_match_acc": round(exact_matches / max(1, n), 4),
        "mean_center_err_px": round(float(np.mean(center_errs_px)) if center_errs_px else 999.0, 2),
        "median_center_err_px": round(float(np.median(center_errs_px)) if center_errs_px else 999.0, 2),
        "modality_acc": round(mod_correct / max(1, mod_total), 4),
        "mean_pixel_iou": round(float(np.mean(pixel_ious)) if pixel_ious else 0.0, 4),
        "sample_preview": sample_preview,
    }


def render_comparison_image(orig: Image.Image, result: dict[str, Any]) -> Image.Image:
    """Create a 2-panel side-by-side QA image:
    Left: Original image + 2D center cursor dots (cyan=printed, orange=handwritten, emerald=geometry/function/markup)
    Right: Predicted full-image writing trajectories (cyan=printed, orange=handwritten, emerald=geometry/function/markup).
    """
    W, H = orig.size
    left = orig.convert("RGB").copy()
    dl = ImageDraw.Draw(left)
    for c in result.get("chars", []):
        m = c["modality"]
        col = (14, 165, 233) if m == "printed" else ((16, 185, 129) if m == "symbol" else (249, 115, 22))
        cx, cy = c.get("center_px", [0, 0])
        r = 4.0 if m == "symbol" else 3.2
        dl.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(255, 255, 255), width=1)

    right = Image.new("RGB", (W, H), (250, 250, 248))
    dr = ImageDraw.Draw(right)
    for st in result.get("strokes", []):
        pts = [(p[0], p[1]) for p in st.get("points_px", [])]
        if len(pts) < 2:
            continue
        src = st.get("source_type")
        col = (2, 132, 199) if src == "printed" else ((5, 150, 105) if src == "symbol" else (234, 88, 12))
        dr.line(pts, fill=col, width=max(2, int(round(st.get("base_width_px", 2.0)))))

    out = Image.new("RGB", (W * 2 + 12, H), (24, 27, 36))
    out.paste(left, (0, 0))
    out.paste(right, (W + 12, 0))
    return out


def load_model_from_checkpoint(ckpt_dir: str | Path, device: str = "cuda:0") -> Img2DrawModel:
    ckpt_dir = Path(ckpt_dir)
    ckpt_file = ckpt_dir / "img2draw_ckpt.pt" if ckpt_dir.is_dir() else ckpt_dir
    raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    mc = raw["model_config"]
    cfg = ModelConfig(
        backbone=BackboneConfig(**mc["backbone"]),
        flow=FlowHeadConfig(**mc["flow"]),
        pen3d=Pen3DConfig(**mc["pen3d"]),
        roi_height=mc["roi_height"],
        roi_width=mc["roi_width"],
        cursor_grid_size=mc.get("cursor_grid_size", 48),
        dynamic_resolution=mc.get("dynamic_resolution", False),
        dynamic_min_pixels=mc.get("dynamic_min_pixels", 384 * 512),
        dynamic_max_pixels=mc.get("dynamic_max_pixels", 1024 * 1024),
        dynamic_align=mc.get("dynamic_align", 32),
        num_modalities=mc["num_modalities"],
        cursor_jitter_train=mc.get("cursor_jitter_train", 0.010),
        cursor_pred_mix_prob=mc.get("cursor_pred_mix_prob", 0.50),
        max_flow_chars_per_batch=mc.get("max_flow_chars_per_batch", 160),
    )
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = Img2DrawModel(cfg).to(dev)
    model.load_checkpoint(ckpt_file, map_location=dev)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Full-Image Zero-Box Img2Draw checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="img2draw/data_v4_fullpage")
    parser.add_argument("--out-dir", type=str, default="img2draw/eval_v4")
    parser.add_argument("--max-val", type=int, default=80)
    parser.add_argument("--max-pages", type=int, default=8)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    model = load_model_from_checkpoint(args.ckpt, device=args.device)
    val_ds = Img2DrawFullImageDataset(data_dir, split="val")
    val_metrics = evaluate_model_on_val(model, val_ds, max_samples=args.max_val, flow_steps=args.flow_steps)
    print("[Eval] Val multi-regime metrics:", json.dumps(val_metrics, ensure_ascii=False, indent=2), flush=True)

    # Save visual comparisons for diverse val images (full_exam, medium_multi, single_line, large_wide!)
    predictor = FullPageTrajectoryPredictor(model)
    seen_kinds: dict[str, int] = {}
    for idx in range(min(40, len(val_ds))):
        item = val_ds[idx]
        k = item["kind"]
        if seen_kinds.get(k, 0) >= 3:
            continue
        seen_kinds[k] = seen_kinds.get(k, 0) + 1
        pred = predictor.predict_image(item["pil_image"], flow_steps=args.flow_steps)
        comp = render_comparison_image(item["pil_image"], pred)
        comp.save(out_dir / f"val_{k}_{idx:03d}_compare.png")

    # Full-page held-out exam evaluation (ZERO line detector!)
    page_reports: list[dict[str, Any]] = []
    pages = sorted((data_dir / "full_pages").glob("page_*.png"))[: args.max_pages]

    for p_img in pages:
        gt_file = p_img.with_name(p_img.stem + "_gt.json")
        gt = json.loads(gt_file.read_text(encoding="utf-8")) if gt_file.is_file() else {}
        im = Image.open(p_img).convert("RGB")
        pred = predictor.predict_image(im, flow_steps=args.flow_steps)
        gt_text = (gt.get("text") or "").replace("\n", "").replace(" ", "")
        pr_text = (pred.get("full_text") or "").replace("\n", "").replace(" ", "")
        page_cer = _edit_distance(gt_text, pr_text) / max(1, len(gt_text)) if gt_text else 0.0

        comp = render_comparison_image(im, pred)
        comp.save(out_dir / f"{p_img.stem}_compare.png")
        (out_dir / f"{p_img.stem}_pred.json").write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")
        (out_dir / f"{p_img.stem}_pred.svg").write_text(pred["svg"], encoding="utf-8")

        rep = {
            "page_id": p_img.stem,
            "page_cer": round(page_cer, 4),
            "detected_lines": pred["total_lines"],
            "pred_chars": pred["total_chars"],
            "printed_chars": pred["printed_chars"],
            "handwritten_chars": pred["handwritten_chars"],
            "pred_strokes": pred["total_strokes"],
            "pixel_iou": pred["alignment_metrics"]["pixel_iou"],
            "inference_ms": pred["inference_ms"],
            "gt_text": gt.get("text", ""),
            "pred_text": pred["full_text"],
        }
        page_reports.append(rep)
        print(
            f"[Eval FullPage {p_img.stem}] CER={page_cer:.4f} | lines={pred['total_lines']} | "
            f"chars={pred['total_chars']} (printed={pred['printed_chars']}, hw={pred['handwritten_chars']}) | "
            f"strokes={pred['total_strokes']} | pixel_iou={pred['alignment_metrics']['pixel_iou']:.4f} | "
            f"{pred['inference_ms']}ms",
            flush=True,
        )

    summary = {
        "backbone": model.backbone.backbone_name,
        "checkpoint": str(args.ckpt),
        "zero_box": True,
        "zero_line_detector": True,
        "val_metrics": val_metrics,
        "line_metrics": val_metrics,  # Backwards-compat key for Web UI
        "full_page_reports": page_reports,
        "mean_page_cer": round(float(np.mean([r["page_cer"] for r in page_reports])) if page_reports else 0.0, 4),
        "mean_page_pixel_iou": round(float(np.mean([r["pixel_iou"] for r in page_reports])) if page_reports else 0.0, 4),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Eval] Saved full evaluation report to {out_dir / 'eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
