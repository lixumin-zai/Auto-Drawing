"""Qwen3.5 Multimodal VLM Backbone Adapter (`Qwen3_5ForConditionalGeneration`: 0.8B / 2B / 4B / 9B).

Features:
- Strictly single-character CJK tokenization (zero multi-char BPE merging; zero embedding corruption)
- Clean temporary forward hook on `embed_tokens` to inject Spatial Finger `BoxEnc(prev_bbox)` deltas
  without adding any extra tokens to the sequence and while keeping native M-RoPE & linear+full attention intact
- Optional LoRA adaptation via `peft` with lightweight adapter-only checkpoint save/load
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
from PIL import Image
import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor

from ...config import BackboneConfig, EXTRA_SPECIAL_TOKENS
from .base import BackboneForwardOutput, BaseVLMBackbone
from .registry import register_backbone


def _resolve_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        name, torch.bfloat16
    )


@register_backbone("qwen3_5")
class Qwen35VLBackbone(BaseVLMBackbone):
    """Concrete decoupled adapter for Qwen3.5 multimodal VLMs."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model_dtype = _resolve_dtype(cfg.dtype)
        self.processor = AutoProcessor.from_pretrained(cfg.model_path)
        self.tokenizer = self.processor.tokenizer

        # Register extra graphic/symbol special tokens if missing (resizing embeddings cleanly if added)
        existing_vocab = set(self.tokenizer.get_vocab().keys())
        to_add = [t for t in EXTRA_SPECIAL_TOKENS if t not in existing_vocab]
        self._num_added_tokens = 0

        self.vlm = AutoModelForImageTextToText.from_pretrained(
            cfg.model_path,
            dtype=self.model_dtype,
            attn_implementation=cfg.attn_implementation,
            use_kernels=False,
        )
        if to_add:
            # Keep embedding table size aligned if tokenizer already has spare capacity (Qwen3.5 has 248320 vs 248077!)
            orig_embed_rows = self.vlm.get_input_embeddings().weight.shape[0]
            self._num_added_tokens = self.tokenizer.add_special_tokens({"additional_special_tokens": to_add})
            if len(self.tokenizer) > orig_embed_rows:
                self.vlm.resize_token_embeddings(len(self.tokenizer))

        self._hidden_size = int(self.vlm.config.text_config.hidden_size)
        self._vocab_size = int(self.vlm.get_input_embeddings().weight.shape[0])
        self._eos_id = int(
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else getattr(self.vlm.config.text_config, "eos_token_id", 248044)
        )
        self._pad_id = int(
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self._eos_id
        )

        # Single-char encoding cache (strictly 1 char -> 1 token ID)
        self._char_id_cache: dict[str, int] = {}

        # Optional LoRA wrapping on the LLM decoder projections (keeps vision encoder & base weights intact!)
        self.has_lora = False
        if cfg.use_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=list(cfg.lora_target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.vlm = get_peft_model(self.vlm, lora_cfg)
            self.has_lora = True

        # Default to Phase A safe mode (frozen base & vision, LoRA configurable)
        self.set_trainable_mode(
            train_lora=not cfg.freeze_llm_base,
            train_vision=not cfg.freeze_vision,
            train_base=False,
        )

    @property
    def backbone_name(self) -> str:
        return f"qwen3_5 ({Path(self.cfg.model_path).name})"

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_id

    def _get_embed_module(self) -> nn.Module:
        return self.vlm.get_input_embeddings()

    def encode_char_list(self, chars: list[str]) -> list[int]:
        ids: list[int] = []
        for ch in chars:
            if ch not in self._char_id_cache:
                toks = self.tokenizer.encode(ch, add_special_tokens=False)
                self._char_id_cache[ch] = int(toks[0]) if toks else self._pad_id
            ids.append(self._char_id_cache[ch])
        return ids

    def decode_token_id(self, token_id: int) -> str:
        return self.tokenizer.decode([int(token_id)], skip_special_tokens=False)

    def _build_prompt_str(self, img: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": self.cfg.prompt_text},
                ],
            }
        ]
        # Disable thinking mode if template supports it so model directly emits chars!
        try:
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def prepare_prompt_inputs(
        self,
        pil_images: list[Image.Image],
        device: torch.device,
    ) -> dict[str, Any]:
        texts = [self._build_prompt_str(im) for im in pil_images]
        proc_out = self.processor(text=texts, images=pil_images, padding=True, return_tensors="pt")
        out: dict[str, Any] = {}
        for k, v in proc_out.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    out[k] = v.to(device=device, dtype=self.model_dtype)
                else:
                    out[k] = v.to(device=device)
            else:
                out[k] = v
        return out

    def prepare_training_inputs(
        self,
        pil_images: list[Image.Image],
        chars_list: list[list[str]],
        device: torch.device,
    ) -> dict[str, Any]:
        """Build padded `[prompt_tokens, c_0, ..., c_{L-1}]` sequences with exact alignment indices.

        Recall Option-A post-token alignment:
          - Sequence fed into VLM: `[prompt_0..prompt_{P-1}, c_0, c_1, ..., c_{L-1}]` (length `P + L`)
          - LM target at `P-1` predicts `c_0`; at `P+j` predicts `c_{j+1}` (and at `P+L-1` predicts `eos`)
          - Hidden state `h_post[j] = hidden[:, P+j, :]` (AFTER `c_j` + `BoxEnc(bbox_{j-1})` enters!)
            predicts `bbox_j`, `modality_j`, `gate_j`, and conditions `FlowMatchingHead` for `c_j`!
        """
        B = len(pil_images)
        per_sample_prompts: list[dict[str, torch.Tensor]] = []
        prompt_lens: list[int] = []
        target_ids_list: list[list[int]] = []
        target_lens: list[int] = []

        for img, chars in zip(pil_images, chars_list):
            p_str = self._build_prompt_str(img)
            po = self.processor(text=[p_str], images=[img], return_tensors="pt")
            p_len = int(po["input_ids"].shape[1])
            t_ids = self.encode_char_list(chars)
            per_sample_prompts.append(po)
            prompt_lens.append(p_len)
            target_ids_list.append(t_ids)
            target_lens.append(len(t_ids))

        max_seq = max(pl + tl for pl, tl in zip(prompt_lens, target_lens))
        input_ids = torch.full((B, max_seq), self._pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_seq), dtype=torch.long)
        lm_labels = torch.full((B, max_seq), -100, dtype=torch.long)
        has_mm_type = "mm_token_type_ids" in per_sample_prompts[0]
        mm_token_type_ids = torch.zeros((B, max_seq), dtype=torch.long) if has_mm_type else None

        pixel_values_list: list[torch.Tensor] = []
        image_grid_list: list[torch.Tensor] = []

        for b in range(B):
            po = per_sample_prompts[b]
            p_len = prompt_lens[b]
            t_ids = target_ids_list[b]
            t_len = target_lens[b]
            total = p_len + t_len

            input_ids[b, :p_len] = po["input_ids"][0]
            input_ids[b, p_len:total] = torch.tensor(t_ids, dtype=torch.long)
            attention_mask[b, :total] = 1
            if mm_token_type_ids is not None and "mm_token_type_ids" in po:
                mm_token_type_ids[b, :p_len] = po["mm_token_type_ids"][0]
                # Target text tokens have mm_token_type_id == 0 (already zero-initialized)

            # Shifted causal LM labels: position `pos` predicts `lm_labels[pos]` -> note HF shifts internally,
            # so `lm_labels[p_len:total] = t_ids` makes logit at `p_len-1` predict `t_ids[0]`!
            # We also want logit at `total-1` to predict `eos_id` -> compute explicit shifted CE in Img2DrawModel!
            lm_labels[b, p_len:total] = torch.tensor(t_ids, dtype=torch.long)

            pixel_values_list.append(po["pixel_values"])
            image_grid_list.append(po["image_grid_thw"])

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "pixel_values": torch.cat(pixel_values_list, dim=0).to(device=device, dtype=self.model_dtype),
            "image_grid_thw": torch.cat(image_grid_list, dim=0).to(device),
        }
        if mm_token_type_ids is not None:
            model_inputs["mm_token_type_ids"] = mm_token_type_ids.to(device)

        return {
            "model_inputs": model_inputs,
            "prompt_lens": prompt_lens,
            "target_lens": target_lens,
            "target_token_ids": target_ids_list,
            "lm_labels": lm_labels.to(device),
        }

    def forward_with_delta(
        self,
        model_inputs: dict[str, Any],
        delta_embeds: torch.Tensor | None = None,
        delta_positions: list[tuple[int, int]] | None = None,
        use_cache: bool = False,
    ) -> BackboneForwardOutput:
        """Run Qwen3.5 while cleanly injecting Spatial Finger `delta_embeds` via a temporary embed hook."""
        handle = None
        if delta_embeds is not None and delta_positions:
            embed_mod = self._get_embed_module()
            pos_b = torch.tensor([p[0] for p in delta_positions], dtype=torch.long, device=delta_embeds.device)
            pos_s = torch.tensor([p[1] for p in delta_positions], dtype=torch.long, device=delta_embeds.device)

            def _inject_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> torch.Tensor:
                # Clone once so in-place scatter is autograd-safe!
                out = output.clone()
                out[pos_b, pos_s] = out[pos_b, pos_s] + delta_embeds.to(dtype=out.dtype)
                return out

            handle = embed_mod.register_forward_hook(_inject_hook)

        try:
            outputs = self.vlm(
                **model_inputs,
                use_cache=use_cache,
                output_hidden_states=True,
                return_dict=True,
            )
        finally:
            if handle is not None:
                handle.remove()

        return BackboneForwardOutput(
            logits=outputs.logits,
            last_hidden_state=outputs.hidden_states[-1],
            past_key_values=getattr(outputs, "past_key_values", None),
        )

    def decode_next_step(
        self,
        input_id: torch.Tensor,
        delta_embed: torch.Tensor | None,
        past_key_values: Any,
        attention_mask: torch.Tensor,
        position_offset: int,
    ) -> BackboneForwardOutput:
        """Single-token cached decode step for inference (B=1, Seq=1).
        Note: omit `attention_mask` when B=1 (zero padding) so transformers 5.x `compute_3d_position_ids`
        takes the exact `arange(cache_length, cache_length + seq_length) + rope_deltas` branch!
        """
        B = input_id.shape[0]
        step_inputs: dict[str, Any] = {
            "input_ids": input_id,
            "cache": past_key_values,
            "cache_position": torch.tensor([position_offset], dtype=torch.long, device=input_id.device),
        }
        if B > 1:
            step_inputs["attention_mask"] = attention_mask
        delta_pos = [(b, 0) for b in range(B)] if delta_embed is not None else None
        return self.forward_with_delta(
            step_inputs,
            delta_embeds=delta_embed,
            delta_positions=delta_pos,
            use_cache=True,
        )

    def set_trainable_mode(self, *, train_lora: bool, train_vision: bool = False, train_base: bool = False) -> None:
        for name, param in self.vlm.named_parameters():
            is_lora = "lora_" in name
            is_vis = "visual" in name
            if is_lora:
                param.requires_grad = bool(train_lora)
            elif is_vis:
                param.requires_grad = bool(train_vision)
            else:
                param.requires_grad = bool(train_base)

    def get_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu()
            for name, param in self.vlm.named_parameters()
            if param.requires_grad or "lora_" in name
        }

    def load_adapter_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        if not state_dict:
            return
        missing, unexpected = self.vlm.load_state_dict(state_dict, strict=False)
        # Only LoRA/trainable keys are expected in adapter_state_dict; strict=False cleanly restores them
        _ = (missing, unexpected)
