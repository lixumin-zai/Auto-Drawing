"""Generic Qwen-VL Backbone Adapter (`Qwen2.5-VL` / `Qwen3-VL`) demonstrating 1-line VLM skeleton swapping."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from PIL import Image
import torch

from ...config import BackboneConfig
from .qwen35 import Qwen35VLBackbone
from .registry import register_backbone


@register_backbone("qwen_vl_generic")
@register_backbone("qwen2_5_vl")
@register_backbone("qwen3_vl")
class QwenVLGenericBackbone(Qwen35VLBackbone):
    """Plug-and-play adapter for Qwen2.5-VL / Qwen3-VL checkpoints (same HF ImageTextToText contract)."""

    @property
    def backbone_name(self) -> str:
        return f"{self.cfg.backbone_type} ({Path(self.cfg.model_path).name})"

    def decode_next_step(
        self,
        input_id: torch.Tensor,
        delta_embed: torch.Tensor | None,
        past_key_values: Any,
        attention_mask: torch.Tensor,
        position_offset: int,
    ):
        B = input_id.shape[0]
        step_inputs: dict[str, Any] = {
            "input_ids": input_id,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
        }
        delta_pos = [(b, 0) for b in range(B)] if delta_embed is not None else None
        return self.forward_with_delta(
            step_inputs,
            delta_embeds=delta_embed,
            delta_positions=delta_pos,
            use_cache=True,
        )
