"""PyTorch Dataset & Collator for Pure End-to-End Full-Image Zero-Box Img2Draw training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class Img2DrawFullImageDataset(Dataset):
    """Loads full-page/multi-line/single-line/wide-span images (`768 x 768`) with:
    - `chars`: list of single-character tokens (including `"\n"` for multi-line breaks!)
    - `is_ink`: `(L,)` binary flag (1.0 for real inked chars, 0.0 for `"\n"` / whitespace)
    - `centers`: `(L, 2)` 2D character trajectory centers `(cx, cy) in [0, 1]^2` (NO bounding boxes!)
    - `modalities`: `(L,)` int64 (`0=printed, 1=handwritten, 2=symbol`)
    - `pen3d`: `(L, M, 4)` center-relative `arcsinh` 3D pen-tip trajectories `[u_x, u_y, z, dt_norm]`
    - `ink_mask`: `(H, W)` float32 union foreground ink alpha in `[0, 1]`
    """

    def __init__(self, data_dir: str | Path, split: str = "train", max_tokens: int = 220) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_tokens = max_tokens
        manifest = self.data_dir / f"{split}_manifest.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest}")
        self.records: list[dict[str, Any]] = []
        with manifest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                n_tok = len(rec.get("chars", []))
                if 1 <= n_tok <= max_tokens:
                    self.records.append(rec)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img = Image.open(self.data_dir / rec["image"]).convert("RGB")
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()  # (3, H, W)

        tgt = np.load(self.data_dir / rec["target"])
        centers = torch.from_numpy(tgt["centers"].astype(np.float32))          # (L, 2)
        is_ink = torch.from_numpy(tgt["is_ink"].astype(np.float32))            # (L,)
        modalities = torch.from_numpy(tgt["modalities"].astype(np.int64))      # (L,)
        pen3d = torch.from_numpy(tgt["pen3d"].astype(np.float32))              # (L, M, 4)
        if "ink_mask" in tgt:
            ink_mask = torch.from_numpy(tgt["ink_mask"].astype(np.float32) / 255.0)
        else:
            alpha_union = np.maximum(tgt["alpha_printed"], tgt["alpha_handwritten"]).astype(np.float32) / 255.0
            ink_mask = torch.from_numpy(alpha_union)

        return {
            "id": rec["id"],
            "kind": rec.get("kind", "full"),
            "pil_image": img,
            "img_tensor": img_tensor,
            "chars": list(rec["chars"]),
            "text": rec["text"],
            "centers": centers,
            "is_ink": is_ink,
            "modalities": modalities,
            "pen3d": pen3d,
            "ink_mask": ink_mask,
        }


# Backwards-compatible alias
Img2DrawLineDataset = Img2DrawFullImageDataset


def collate_img2draw_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length full-image token lists alongside stacked `768 x 768` image tensors."""
    return {
        "ids": [b["id"] for b in batch],
        "kinds": [b["kind"] for b in batch],
        "pil_images": [b["pil_image"] for b in batch],
        "img_tensors": torch.stack([b["img_tensor"] for b in batch], dim=0),  # (B, 3, H, W)
        "ink_masks": torch.stack([b["ink_mask"] for b in batch], dim=0),      # (B, H, W)
        "chars_list": [b["chars"] for b in batch],
        "texts": [b["text"] for b in batch],
        "centers_list": [b["centers"] for b in batch],
        "is_ink_list": [b["is_ink"] for b in batch],
        "modalities_list": [b["modalities"] for b in batch],
        "pen3d_list": [b["pen3d"] for b in batch],
    }
