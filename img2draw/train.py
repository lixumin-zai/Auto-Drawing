"""End-to-End 2-Phase Multi-GPU DDP Training Script for Img2Draw V4
(Decoupled Qwen3.5-2B + 2D Center Cursor + Stride-2 FPN + Dual-Scale Flow Matching; ZERO Box, ZERO Line Detector).

Single-GPU usage:
    python -m img2draw.train --model-path /mnt/cfs/theta/models/Qwen/Qwen3.5-2B --data-dir img2draw/data_v4_fullpage ...

Multi-GPU DDP usage (e.g. 6x RTX PRO 5000 72GB):
    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6 torchrun --nproc_per_node=6 --master_port=29510 -m img2draw.train \
        --backbone qwen3_5 \
        --model-path /mnt/cfs/theta/models/Qwen/Qwen3.5-2B \
        --data-dir img2draw/data_v4_fullpage \
        --output-dir img2draw/checkpoints/qwen35_2b_v4_fullpage \
        --batch-size 4 --grad-accum 1 --phase-a-epochs 2 --phase-b-epochs 10
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .config import BackboneConfig, FlowHeadConfig, ModelConfig, Pen3DConfig
from .data.dataset import BucketedDistributedBatchSampler, Img2DrawFullImageDataset, collate_img2draw_batch
from .data.generator import SyntheticDatasetGenerator
from .evaluate import evaluate_model_on_val
from .models.backbones import list_backbones
from .models.img2draw_model import Img2DrawModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _randomize_batch_resolution(
    batch: dict[str, Any],
    *,
    epoch: int,
    step: int,
    seed: int,
    max_pixels: int = 1024 * 1024,
    min_side: int = 320,
    max_side: int = 1248,
    align: int = 32,
) -> tuple[int, int]:
    """On-the-fly continuous random resolution & aspect-ratio jitter per step (synchronized across all DDP ranks!).

    Turns 9 coarse base aspect buckets into 400+ continuous real-world `(W, H)` resolutions (320px..1248px)
    with ZERO extra disk storage and 0.00px exact target alignment (since `centers` & `pen3d` are [0,1]^2 invariant!).
    """
    H0, W0 = int(batch["img_tensors"].shape[-2]), int(batch["img_tensors"].shape[-1])
    rng = random.Random(seed + epoch * 100003 + step * 997)
    if rng.random() > 0.88:
        return W0, H0

    scale = rng.uniform(0.55, 1.15)
    ar_jitter = rng.uniform(0.84, 1.19)
    w_raw = W0 * scale * math.sqrt(ar_jitter)
    h_raw = H0 * scale / math.sqrt(ar_jitter)

    area = w_raw * h_raw
    if area > float(max_pixels):
        shrink = math.sqrt(float(max_pixels) / area)
        w_raw *= shrink
        h_raw *= shrink

    W_new = max(min_side, min(max_side, int(round(w_raw / align)) * align))
    H_new = max(min_side, min(max_side, int(round(h_raw / align)) * align))
    while W_new * H_new > max_pixels and max(W_new, H_new) > min_side:
        if W_new >= H_new:
            W_new -= align
        else:
            H_new -= align

    if W_new == W0 and H_new == H0:
        return W0, H0

    batch["pil_images"] = [im.resize((W_new, H_new), Image.Resampling.LANCZOS) for im in batch["pil_images"]]
    batch["img_tensors"] = F.interpolate(
        batch["img_tensors"], size=(H_new, W_new), mode="bilinear", align_corners=False
    )
    batch["ink_masks"] = F.interpolate(
        batch["ink_masks"].unsqueeze(1), size=(H_new, W_new), mode="bilinear", align_corners=False
    ).squeeze(1)
    return W_new, H_new


def _build_optimizer(model: Img2DrawModel, lr_heads: float, lr_lora: float, weight_decay: float) -> torch.optim.Optimizer:
    head_params = []
    lora_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            lora_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if head_params:
        groups.append({"params": head_params, "lr": lr_heads, "weight_decay": weight_decay})
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay})
    return torch.optim.AdamW(groups)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train decoupled Full-Image Zero-Box Img2Draw (VLM + Flow Matching).")
    parser.add_argument("--backbone", type=str, default="qwen3_5", choices=list_backbones())
    parser.add_argument("--model-path", type=str, default="/mnt/cfs/theta/models/Qwen/Qwen3.5-2B")
    parser.add_argument("--data-dir", type=str, default="img2draw/data_v6_universal")
    parser.add_argument("--output-dir", type=str, default="img2draw/checkpoints/qwen35_2b_v6_universal")
    parser.add_argument("--init-from", type=str, default="", help="Optional V4/V5 checkpoint dir or .pt for warm-start!")
    parser.add_argument(
        "--init-heads-only",
        action="store_true",
        help="Warm-start ONLY geometric/flow heads from --init-from while keeping Qwen3.5-2B native weights + fresh LoRA!",
    )
    parser.add_argument("--auto-generate-data", action="store_true")
    parser.add_argument("--num-train", type=int, default=45000)
    parser.add_argument("--num-val", type=int, default=300)
    parser.add_argument("--num-pages", type=int, default=16)
    parser.add_argument("--canvas-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--phase-a-epochs", type=int, default=1)
    parser.add_argument("--phase-b-epochs", type=int, default=7)
    parser.add_argument("--lr-heads", type=float, default=3.0e-4)
    parser.add_argument("--lr-lora", type=float, default=1.0e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dit-dim", type=int, default=512)
    parser.add_argument("--dit-depth", type=int, default=8)
    parser.add_argument("--highres-dim", type=int, default=128)
    parser.add_argument("--cursor-grid", type=int, default=64)
    parser.add_argument("--max-flow-chars", type=int, default=160)
    parser.add_argument("--lambda-cursor", type=float, default=12.0)
    parser.add_argument("--lambda-fm", type=float, default=5.0)
    parser.add_argument("--lambda-render", type=float, default=0.45)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-samples", type=int, default=36)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Enable TF32 for maximum throughput on RTX PRO 5000 Blackwell
    # Keep cudnn.benchmark=False for continuous dynamic random resolutions (avoids 3x re-autotuning stall!)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    set_seed(args.seed + rank * 131)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate dataset on rank 0 if requested and missing
    if is_main and (args.auto_generate_data or not (data_dir / "train_manifest.jsonl").is_file()):
        print(f"[Train] Generating full-image mixed dataset in {data_dir}...", flush=True)
        gen = SyntheticDatasetGenerator(roi_width=args.canvas_size, roi_height=args.canvas_size)
        gen.build_dataset_to_disk(
            data_dir,
            num_train=args.num_train,
            num_val=args.num_val,
            num_pages=args.num_pages,
            base_seed=args.seed + 2000,
            num_workers=32,
        )
    if is_ddp:
        dist.barrier()

    train_ds = Img2DrawFullImageDataset(data_dir, split="train")
    val_ds = Img2DrawFullImageDataset(data_dir, split="val")
    if is_main:
        print(
            f"[Train] Dataset loaded: train={len(train_ds)}, val={len(val_ds)} | "
            f"DDP={is_ddp} (world_size={world_size}, eff_batch={args.batch_size * world_size * args.grad_accum})",
            flush=True,
        )

    train_batch_sampler = BucketedDistributedBatchSampler(
        train_ds,
        batch_size=args.batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=True,
    )
    if is_main:
        bucket_summary = {f"{w}x{h}": len(v) for (w, h), v in sorted(train_batch_sampler.buckets.items())}
        print(
            f"[Train] Dynamic Resolution Buckets ({len(bucket_summary)}): {bucket_summary} | "
            f"batches/rank={len(train_batch_sampler)}",
            flush=True,
        )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_batch_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_img2draw_batch,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    # 2. Build decoupled Img2DrawModel (Qwen3.5-2B + Zero-Box 2D Center Cursor + Dual-Scale Flow Matching)
    model_cfg = ModelConfig(
        backbone=BackboneConfig(
            backbone_type=args.backbone,
            model_path=args.model_path,
            use_lora=True,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
        ),
        flow=FlowHeadConfig(
            dit_dim=args.dit_dim,
            dit_depth=args.dit_depth,
            dit_heads=max(4, args.dit_dim // 64),
            highres_dim=args.highres_dim,
            num_infer_steps=args.flow_steps,
        ),
        pen3d=Pen3DConfig(),
        roi_width=args.canvas_size,
        roi_height=args.canvas_size,
        cursor_grid_size=args.cursor_grid,
        max_flow_chars_per_batch=args.max_flow_chars,
    )

    if is_main:
        print(f"[Train] Initializing Img2DrawModel with backbone={args.backbone} ({args.model_path})...", flush=True)
    raw_model = Img2DrawModel(model_cfg).to(device)
    if args.init_from:
        init_p = Path(args.init_from)
        ckpt_f = init_p / "img2draw_ckpt.pt" if init_p.is_dir() else init_p
        if ckpt_f.is_file():
            raw_model.load_checkpoint(
                ckpt_f,
                map_location=device,
                load_backbone_adapter=(not args.init_heads_only),
            )
            if is_main:
                mode_str = "HEADS-ONLY (fresh Qwen3.5-2B LoRA + semantic special-token init)" if args.init_heads_only else "FULL (heads + LoRA)"
                print(f"[Train] Warm-started weights [{mode_str}] cleanly from {ckpt_f}!", flush=True)
    # Build optimizer while Phase-B params (heads + LoRA + special_token_delta) are active so all join cleanly in Phase B
    raw_model.set_training_phase("phase_b")
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    optimizer = _build_optimizer(raw_model, lr_heads=args.lr_heads, lr_lora=args.lr_lora, weight_decay=0.01)

    if args.phase_a_epochs > 0:
        raw_model.set_training_phase("phase_a")

    if is_main:
        print(
            f"[Train] Backbone={raw_model.backbone.backbone_name} | Total={total_params/1e6:.1f}M | "
            f"Phase-B Trainable={trainable_params/1e6:.2f}M ({100.0*trainable_params/total_params:.2f}%)",
            flush=True,
        )

    def _wrap_ddp(m: Img2DrawModel) -> torch.nn.Module:
        if not is_ddp:
            return m
        return DDP(m, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    train_model = _wrap_ddp(raw_model)

    total_epochs = args.phase_a_epochs + args.phase_b_epochs
    steps_per_epoch = max(1, len(train_loader) // max(1, args.grad_accum))
    total_steps = max(1, total_epochs * steps_per_epoch)
    warmup_steps = max(10, int(total_steps * 0.05))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    history: list[dict[str, Any]] = []
    best_score = -1e9
    global_step = 0
    t_start = time.time()

    metric_keys = [
        "loss", "loss_lm", "loss_cursor", "center_err_px", "loss_gate",
        "loss_mod", "mod_acc", "loss_fm", "loss_render", "z_acc", "xy_err_px",
    ]

    for epoch in range(1, total_epochs + 1):
        train_batch_sampler.set_epoch(epoch)

        is_phase_b = epoch > args.phase_a_epochs
        if epoch == args.phase_a_epochs + 1:
            if is_main:
                print(
                    f"[Train] >>> Entering Phase-B at Epoch {epoch}: Unfreezing Qwen3.5-2B LoRA + CursorPred Mix + DiffRender!",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()
                del train_model
            raw_model.set_training_phase("phase_b")
            train_model = _wrap_ddp(raw_model)

        phase_name = "Phase-B (Joint+DiffRender)" if is_phase_b else "Phase-A (Heads+FM Warmup)"
        cur_lambda_render = args.lambda_render if is_phase_b else 0.0
        cur_lambda_lm = 1.2 if is_phase_b else 0.0
        train_model.train()

        ep_t0 = time.time()
        accum: dict[str, float] = {k: 0.0 for k in metric_keys}
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            w_step, h_step = _randomize_batch_resolution(
                batch, epoch=epoch, step=b_idx, seed=args.seed, max_pixels=args.canvas_size * args.canvas_size
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                res = train_model(
                    batch,
                    lambda_lm=cur_lambda_lm,
                    lambda_cursor=args.lambda_cursor,
                    lambda_gate=0.6,
                    lambda_mod=0.8,
                    lambda_fm=args.lambda_fm,
                    lambda_render=cur_lambda_render,
                    use_cursor_pred_mix=is_phase_b,
                )
                loss = res["loss"] / float(args.grad_accum)

            loss.backward()
            for k in metric_keys:
                accum[k] += float(res[k].item())
            n_batches += 1

            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in raw_model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if is_main and ((b_idx + 1) % 100 == 0 or (b_idx + 1) == len(train_loader)):
                avg = {k: v / max(1, n_batches) for k, v in accum.items()}
                rate = (n_batches * args.batch_size * world_size) / max(0.1, time.time() - ep_t0)
                print(
                    f"  [Ep {epoch:02d}/{total_epochs} | {phase_name} | {b_idx+1:04d}/{len(train_loader)} | {w_step}x{h_step} | {rate:.1f} img/s] "
                    f"loss={avg['loss']:.3f} lm={avg['loss_lm']:.3f} cur_px={avg['center_err_px']:.2f} "
                    f"mod={avg['mod_acc']:.3f} fm={avg['loss_fm']:.4f} xy_px={avg['xy_err_px']:.2f} "
                    f"rnd={avg['loss_render']:.3f} z={avg['z_acc']:.3f}",
                    flush=True,
                )

        # Average training metrics across all DDP ranks
        if is_ddp:
            vec = torch.tensor([accum[k] / max(1, n_batches) for k in metric_keys], device=device, dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            vec /= float(world_size)
            avg_train = {k: round(float(vec[i].item()), 4) for i, k in enumerate(metric_keys)}
        else:
            avg_train = {k: round(accum[k] / max(1, n_batches), 4) for k in metric_keys}

        ep_sec = round(time.time() - ep_t0, 1)

        # Real full-image autoregressive evaluation & checkpoint saving on rank 0
        val_metrics: dict[str, Any] = {}
        if is_main:
            if epoch == 1 or epoch % 2 == 0 or epoch == total_epochs:
                val_metrics = evaluate_model_on_val(
                    raw_model, val_ds, max_samples=min(args.eval_samples, len(val_ds)), flow_steps=args.flow_steps
                )
                print(
                    f"[Val Ep {epoch:02d}] CER={val_metrics['cer']:.4f} | CharAcc={val_metrics['char_acc']:.4f} | "
                    f"CenterErr={val_metrics['mean_center_err_px']:.2f}px (med {val_metrics['median_center_err_px']:.2f}px) | "
                    f"ModAcc={val_metrics['modality_acc']:.4f} | PixelIoU={val_metrics['mean_pixel_iou']:.4f} | "
                    f"Sample: GT={val_metrics['sample_preview']['gt'][:28]!r} -> PRED={val_metrics['sample_preview']['pred'][:28]!r}",
                    flush=True,
                )

            rec = {
                "epoch": epoch,
                "phase": "phase_b" if is_phase_b else "phase_a",
                "elapsed_sec": ep_sec,
                "lr_heads": round(optimizer.param_groups[0]["lr"], 6),
                "train": avg_train,
                "val": val_metrics,
            }
            history.append(rec)
            (out_dir / "training_history.json").write_text(
                json.dumps(
                    {
                        "backbone": raw_model.backbone.backbone_name,
                        "backbone_type": args.backbone,
                        "model_path": args.model_path,
                        "total_params_m": round(total_params / 1e6, 2),
                        "trainable_params_m": round(trainable_params / 1e6, 2),
                        "world_size": world_size,
                        "canvas_size": args.canvas_size,
                        "zero_box": True,
                        "zero_line_detector": True,
                        "total_elapsed_sec": round(time.time() - t_start, 1),
                        "epochs": history,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            raw_model.save_checkpoint(out_dir / "latest", extra_meta={"epoch": epoch, "train": avg_train, "val": val_metrics})
            if val_metrics:
                score = (
                    (1.0 - val_metrics["cer"]) * 2.0
                    + val_metrics["mean_pixel_iou"] * 2.5
                    - (val_metrics["mean_center_err_px"] / 40.0)
                )
            else:
                score = -avg_train["loss"]
            if score > best_score:
                best_score = score
                raw_model.save_checkpoint(out_dir / "best", extra_meta={"epoch": epoch, "train": avg_train, "val": val_metrics})
                print(f"  -> Saved NEW BEST checkpoint at epoch {epoch} (score={score:.4f})", flush=True)

        if is_ddp:
            dist.barrier()

    if is_main:
        print(f"[Train] Finished {total_epochs} epochs in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
