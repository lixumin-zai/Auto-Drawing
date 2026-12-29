"""Abstract BaseVLMBackbone contract enabling 1-line hot-swapping of any VLM skeleton."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from PIL import Image
import torch
import torch.nn as nn


@dataclass
class BackboneForwardOutput:
    """Standardized output returned by every VLM backbone adapter."""
    logits: torch.Tensor              # (B, Seq, Vocab)
    last_hidden_state: torch.Tensor   # (B, Seq, Hidden)
    past_key_values: Any = None


class BaseVLMBackbone(nn.Module, ABC):
    """Decoupled VLM backbone interface.

    To plug in ANY new VLM (Qwen3.5, Qwen2.5-VL, Qwen3-VL, PaddleOCR-VL, DeepSeek-OCR, InternVL, etc.):
    subclass `BaseVLMBackbone`, implement these methods, and decorate with `@register_backbone("my_vlm")`.
    Zero changes are needed in BoxHead, SpatialFinger, HighResInkEncoder, FlowMatchingDiT, or train/eval loops.
    """

    @property
    @abstractmethod
    def backbone_name(self) -> str:
        """Human-readable name/identifier of the active VLM skeleton."""

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Output hidden dimension `D` of the language decoder."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Tokenizer / LM head vocabulary size."""

    @property
    @abstractmethod
    def eos_token_id(self) -> int:
        """End-of-sequence token ID."""

    @property
    @abstractmethod
    def pad_token_id(self) -> int:
        """Padding token ID."""

    @abstractmethod
    def encode_char_list(self, chars: list[str]) -> list[int]:
        """Legacy single-token mapping per character/symbol."""

    def encode_chars_expanded(self, chars: list[str]) -> tuple[list[int], list[int]]:
        """Lossless multi-byte BPE mapping: returns `(flat_token_ids, token_to_char_idx)` where
        prefix bytes of a multi-byte character map to `-1` (LM+gate=0 only) and the final
        completing token maps to the character index `j` (Cursor+Modality+Flow supervision!).
        """
        ids = self.encode_char_list(chars)
        return ids, list(range(len(ids)))

    @abstractmethod
    def decode_token_id(self, token_id: int) -> str:
        """Decode a single token ID back to its character/symbol string."""

    def decode_token_ids(self, token_ids: list[int]) -> str:
        """Decode one or more byte-BPE token IDs into a complete UTF-8 string."""
        return "".join(self.decode_token_id(t) for t in token_ids)

    def is_special_token_id(self, token_id: int) -> bool:
        return False

    def get_newline_token_ids(self) -> list[int]:
        return []

    @abstractmethod
    def prepare_training_inputs(
        self,
        pil_images: list[Image.Image],
        chars_list: list[list[str]],
        device: torch.device,
    ) -> dict[str, Any]:
        """Construct batched multimodal model inputs + target alignment slices for teacher-forcing training.

        Must return a dict containing:
            - `model_inputs`: dict ready for `forward_with_delta(...)`
            - `prompt_lens`: list[int] (length of prompt prefix before target char_0 for each sample)
            - `target_lens`: list[int] (number of target chars L_b for each sample)
            - `target_token_ids`: list[list[int]] (single-char IDs for each sample)
            - `lm_labels`: LongTensor (B, Seq) with -100 on prompt/padding and `[c_0..c_{L-1}, eos]` on assistant positions
        """

    @abstractmethod
    def prepare_prompt_inputs(
        self,
        pil_images: list[Image.Image],
        device: torch.device,
    ) -> dict[str, Any]:
        """Construct prompt-only multimodal inputs for autoregressive inference."""

    @abstractmethod
    def forward_with_delta(
        self,
        model_inputs: dict[str, Any],
        delta_embeds: torch.Tensor | None = None,
        delta_positions: list[tuple[int, int]] | None = None,
        use_cache: bool = False,
    ) -> BackboneForwardOutput:
        """Forward pass through the VLM while adding continuous `delta_embeds` (e.g., Spatial Finger `BoxEnc`)
        at specified `(batch_idx, seq_pos)` locations without adding extra tokens to the sequence!
        """

    @abstractmethod
    def decode_next_step(
        self,
        input_id: torch.Tensor,
        delta_embed: torch.Tensor | None,
        past_key_values: Any,
        attention_mask: torch.Tensor,
        position_offset: int,
    ) -> BackboneForwardOutput:
        """Single-token cached autoregressive decode step with Spatial Finger `delta_embed` added to `input_id`."""

    @abstractmethod
    def set_trainable_mode(self, *, train_lora: bool, train_vision: bool = False, train_base: bool = False) -> None:
        """Control which backbone parameters are trainable (Phase A frozen vs Phase B LoRA/full)."""

    @abstractmethod
    def get_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Return ONLY trainable/adapted weights (e.g. LoRA + added token embeddings) for lightweight checkpointing."""

    @abstractmethod
    def load_adapter_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load saved adapter weights back into the backbone."""
