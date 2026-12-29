"""Central configuration dataclasses for Img2Draw (Pure End-to-End Full-Image, Zero-Box, Zero-Line-Detector)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

IMG2DRAW_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = IMG2DRAW_ROOT.parent

# Special non-text primitive/symbol tokens appended to any VLM tokenizer
EXTRA_SPECIAL_TOKENS: list[str] = [
    "<prim:line>",
    "<prim:poly>",
    "<prim:circle_arc>",
    "<prim:curve>",
    "<prim:dashed>",
    "<prim:arrow>",
    "<prim:free_stroke>",
    "<sym:check>",
    "<sym:cross>",
    "<sym:circle>",
    "<sym:underline>",
    "<sym:wavy>",
    "<sym:brace>",
    "<sym:scribble>",
    "<sym:right_angle>",
]

MODALITY_LABELS: tuple[str, ...] = ("printed", "handwritten", "symbol")
MODALITY_TO_ID: dict[str, int] = {m: i for i, m in enumerate(MODALITY_LABELS)}
ID_TO_MODALITY: dict[int, str] = {i: m for i, m in enumerate(MODALITY_LABELS)}


@dataclass
class Pen3DConfig:
    """Configuration for Center-Relative Normalized-Progress 3D Continuous Pen-Tip representation:
    C_j in R^{M x 4}: [u_x, u_y, z_press_lift, dt_norm] spanning u in [0, 1] with ZERO dead-tail padding!

    Spatial coordinates `(u_x, u_y)` use exact invertible isotropic `arcsinh` scaling relative to character
    2D center cursor `(cx, cy)`:
        u_x = arcsinh((x_norm - cx) / arcsinh_tau)
        x_norm = cx + arcsinh_tau * sinh(u_x)
    Gives 1:1 isotropic sub-pixel precision on small 24px text AND zero clipping on giant 600px wide-span strokes!
    """
    num_points: int = 128
    air_points_per_gap: int = 3
    air_z_depth: float = -0.80
    pen_down_threshold: float = 0.05
    ligature_threshold: float = -0.05
    alive_threshold: float = 0.0  # Legacy compat only
    max_dt_ms: float = 80.0
    arcsinh_tau: float = 0.055  # ~42px on a 768x768 full-page canvas


@dataclass
class BackboneConfig:
    """Decoupled VLM skeleton specification — swap `backbone_type` & `model_path` freely."""
    backbone_type: str = "qwen3_5"  # Registered name: "qwen3_5", "qwen2_5_vl", "qwen3_vl", "qwen_vl_generic"
    model_path: str = "/mnt/cfs/theta/models/Qwen/Qwen3.5-2B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attn_implementation: str = "sdpa"
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    )
    freeze_vision: bool = True
    freeze_llm_base: bool = True
    prompt_text: str = "请按阅读顺序逐字输出图中的所有文字（含印刷体与手写体，换行用\\n表示）。"


@dataclass
class FlowHeadConfig:
    """3D Continuous Pen-Tip 1D-DiT Flow Matching Head with Dual-Scale Fovea+Wide 2D Cross-Attention
    and Global Stride-2 `grid_sample` — ZERO bounding box prediction, ZERO window clipping!
    """
    num_points: int = 128
    point_dim: int = 4  # [u_x, u_y, z_press_lift, dt_norm]
    dit_dim: int = 512
    dit_depth: int = 8
    dit_heads: int = 8
    highres_dim: int = 128
    highres_in_channels: int = 3
    fovea_grid_size: int = 10   # 10x10 = 100 crisp local fovea tokens around (cx, cy)
    fovea_half_span: float = 0.095  # +/- ~73px on 768x768
    wide_grid_size: int = 8     # 8x8 = 64 wide/global context tokens (zero clipping on giant/wide-span chars!)
    wide_half_span: float = 0.44    # +/- ~338px on 768x768 (covers ~88% of full canvas around cursor!)
    arcsinh_tau: float = 0.055
    num_infer_steps: int = 12
    grid_sample_start_t: float = 0.25


@dataclass
class ModelConfig:
    """Full decoupled Zero-Box Zero-Line-Detector Full-Image Img2DrawModel configuration."""
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    flow: FlowHeadConfig = field(default_factory=FlowHeadConfig)
    pen3d: Pen3DConfig = field(default_factory=Pen3DConfig)
    roi_height: int = 768
    roi_width: int = 768
    cursor_grid_size: int = 48  # 48x48 = 2,304 2D spatial slots (16px stride on 768x768)
    num_modalities: int = 3
    cursor_jitter_train: float = 0.010  # ~7.7px jitter on 768x768
    cursor_pred_mix_prob: float = 0.50
    max_flow_chars_per_batch: int = 160


@dataclass
class TrainConfig:
    data_dir: str = "data_v4_fullpage"
    output_dir: str = "checkpoints/qwen35_2b_v4_fullpage"
    batch_size: int = 4
    grad_accum: int = 1
    phase_a_epochs: int = 2
    phase_b_epochs: int = 10
    lr_heads: float = 3.5e-4
    lr_lora: float = 1.2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    lambda_lm: float = 1.0
    lambda_cursor: float = 12.0
    lambda_gate: float = 0.6
    lambda_mod: float = 0.8
    lambda_fm: float = 5.0
    lambda_render: float = 0.45
    num_workers: int = 4
    seed: int = 42
    eval_every_epochs: int = 2
    max_eval_samples: int = 40
