"""GPU/CPU test proving VLM backbone decoupling: swapping a custom dummy VLM backbone with zero head changes."""
from __future__ import annotations

from typing import Any
from PIL import Image
import torch
import torch.nn as nn

from img2draw.config import BackboneConfig, FlowHeadConfig, ModelConfig, Pen3DConfig
from img2draw.models.backbones import BackboneForwardOutput, BaseVLMBackbone, list_backbones, register_backbone
from img2draw.models.img2draw_model import Img2DrawModel


@register_backbone("mock_tiny_vlm")
class MockTinyVLMBackbone(BaseVLMBackbone):
    """Minimal 64-dim toy VLM proving ANY custom skeleton plugs cleanly into Zero-Box Full-Image Img2DrawModel."""

    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self._dim = 64
        self._vocab = 256
        self.embed = nn.Embedding(self._vocab, self._dim)
        self.gru = nn.GRU(self._dim, self._dim, batch_first=True)
        self.lm_head = nn.Linear(self._dim, self._vocab)

    @property
    def backbone_name(self) -> str:
        return "mock_tiny_vlm (test)"

    @property
    def hidden_size(self) -> int:
        return self._dim

    @property
    def vocab_size(self) -> int:
        return self._vocab

    @property
    def eos_token_id(self) -> int:
        return 1

    @property
    def pad_token_id(self) -> int:
        return 0

    def encode_char_list(self, chars: list[str]) -> list[int]:
        return [2 + (ord(c) % (self._vocab - 2)) for c in chars]

    def decode_token_id(self, token_id: int) -> str:
        return chr(65 + (token_id % 26))

    def prepare_training_inputs(self, pil_images: list[Image.Image], chars_list: list[list[str]], device: torch.device) -> dict[str, Any]:
        B = len(pil_images)
        p_len = 4
        t_ids = [self.encode_char_list(cs) for cs in chars_list]
        max_seq = max(p_len + len(t) for t in t_ids)
        ids = torch.zeros((B, max_seq), dtype=torch.long, device=device)
        mask = torch.zeros((B, max_seq), dtype=torch.long, device=device)
        for b, t in enumerate(t_ids):
            ids[b, :p_len] = 2
            ids[b, p_len:p_len + len(t)] = torch.tensor(t, dtype=torch.long, device=device)
            mask[b, :p_len + len(t)] = 1
        return {
            "model_inputs": {"input_ids": ids, "attention_mask": mask},
            "prompt_lens": [p_len] * B,
            "target_lens": [len(t) for t in t_ids],
            "target_token_ids": t_ids,
            "lm_labels": ids,
        }

    def prepare_prompt_inputs(self, pil_images: list[Image.Image], device: torch.device) -> dict[str, Any]:
        B = len(pil_images)
        return {
            "input_ids": torch.full((B, 4), 2, dtype=torch.long, device=device),
            "attention_mask": torch.ones((B, 4), dtype=torch.long, device=device),
        }

    def forward_with_delta(self, model_inputs, delta_embeds=None, delta_positions=None, use_cache=False):
        x = self.embed(model_inputs["input_ids"])
        if delta_embeds is not None and delta_positions:
            x = x.clone()
            for idx, (b, s) in enumerate(delta_positions):
                x[b, s] = x[b, s] + delta_embeds[idx]
        h, kv = self.gru(x)
        return BackboneForwardOutput(logits=self.lm_head(h), last_hidden_state=h, past_key_values=kv)

    def decode_next_step(self, input_id, delta_embed, past_key_values, attention_mask, position_offset):
        x = self.embed(input_id)
        if delta_embed is not None:
            x = x + delta_embed.unsqueeze(1)
        h, kv = self.gru(x, past_key_values)
        return BackboneForwardOutput(logits=self.lm_head(h), last_hidden_state=h, past_key_values=kv)

    def set_trainable_mode(self, *, train_lora: bool, train_vision: bool = False, train_base: bool = False) -> None:
        pass

    def get_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}

    def load_adapter_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.load_state_dict(state_dict, strict=False)


def main() -> None:
    assert "qwen3_5" in list_backbones()
    assert "qwen2_5_vl" in list_backbones()
    assert "mock_tiny_vlm" in list_backbones()
    cfg = ModelConfig(
        backbone=BackboneConfig(backbone_type="mock_tiny_vlm", model_path="none", use_lora=False),
        flow=FlowHeadConfig(dit_dim=128, dit_depth=2, dit_heads=4, highres_dim=32, num_infer_steps=3),
        pen3d=Pen3DConfig(),
        roi_width=256,
        roi_height=256,
        cursor_grid_size=16,
    )
    model = Img2DrawModel(cfg)
    img = Image.new("RGB", (256, 256), (250, 250, 248))
    pred = model.predict_image(img, max_tokens=4, flow_steps=3)
    print(f"[PASS] Decoupled Zero-Box Full-Image backbone swap test OK! Backbones={list_backbones()}, pred_chars={len(pred['chars'])}")


if __name__ == "__main__":
    main()
