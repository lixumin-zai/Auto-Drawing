"""Central configuration dataclasses for Img2Draw V5
(Real-Business Domain Generalization + Rich Geometry/Function Plots + Markup Symbols; Zero-Box, Zero-Line-Detector).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

IMG2DRAW_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = IMG2DRAW_ROOT.parent

# Special non-text primitive & markup symbol tokens appended to any VLM tokenizer (1 primitive/symbol = 1 token!)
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

# Semantic warm-init phrases for each special token (prevents random cold-start in Qwen3.5!)
SPECIAL_TOKEN_INIT_HINTS: dict[str, str] = {
    "<prim:line>": "直线线段",
    "<prim:poly>": "多边形三角形矩形",
    "<prim:circle_arc>": "圆弧圆形",
    "<prim:curve>": "函数曲线抛物线",
    "<prim:dashed>": "虚线辅助线",
    "<prim:arrow>": "箭头坐标轴指向",
    "<prim:free_stroke>": "自由手绘线条",
    "<sym:check>": "对勾正确批改",
    "<sym:cross>": "错叉错误批改",
    "<sym:circle>": "圆圈圈出重点",
    "<sym:underline>": "下划线横线",
    "<sym:wavy>": "波浪线重点句",
    "<sym:brace>": "大括号括弧",
    "<sym:scribble>": "涂改划掉删除",
    "<sym:right_angle>": "直角垂直符号",
}

MODALITY_LABELS: tuple[str, ...] = ("printed", "handwritten", "symbol")
MODALITY_TO_ID: dict[str, int] = {m: i for i, m in enumerate(MODALITY_LABELS)}
ID_TO_MODALITY: dict[int, str] = {i: m for i, m in enumerate(MODALITY_LABELS)}


@dataclass
class Pen3DConfig:
    """Center-Relative Normalized-Progress 3D Continuous Pen-Tip representation:
    C_j in R^{M x 4}: [u_x, u_y, z_press_lift, dt_norm] spanning u in [0, 1] with ZERO dead-tail padding!
    """
    num_points: int = 128
    air_points_per_gap: int = 3
    air_z_depth: float = -0.80
    pen_down_threshold: float = 0.05
    ligature_threshold: float = -0.05
    alive_threshold: float = 0.0
    max_dt_ms: float = 80.0
    arcsinh_tau: float = 0.055  # ~49px on 896x896; linear on 14-60px text, clip-free up to 700px wide graphics!


@dataclass
class BackboneConfig:
    """Decoupled VLM skeleton specification — swap `backbone_type` & `model_path` freely."""
    backbone_type: str = "qwen3_5"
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
    prompt_text: str = "请按阅读顺序逐字输出图中的所有文字、几何/函数图元及标记符号（含印刷体与手写体，换行用\\n表示）。"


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
    fovea_grid_size: int = 10
    fovea_half_span: float = 0.095
    wide_grid_size: int = 8
    wide_half_span: float = 0.44
    arcsinh_tau: float = 0.055
    num_infer_steps: int = 12
    grid_sample_start_t: float = 0.25


# Native Dynamic Multi-Resolution Buckets `(W, H)` (all multiples of 32 for Stride-2/4/8 FPN & 16px Cursor Grid!)
# Spans wide single-line strips, 2.2:1 App screenshots, 16:9 / 4:3 / 3:4 / 5:8 phone photos, and 1:1 pages — ZERO letterbox!
DYNAMIC_RESOLUTION_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 384),   # 2.67:1 wide single/two-line strip & narrow question crop
    (1120, 512),   # 2.19:1 wide landscape App screenshot (e.g. 1284x594)
    (1152, 640),   # 1.80:1 16:9 horizontal exam photo (e.g. 1920x1080)
    (1024, 768),   # 4:3 horizontal textbook/notebook photo (e.g. 4160x3120)
    (768, 576),    # 4:3 lower-resolution photo (scale invariance!)
    (896, 896),    # 1:1 medium square photo
    (1024, 1024),  # 1:1 high-resolution dense square page
    (768, 1024),   # 3:4 portrait smartphone photo (e.g. 3000x4000, 1944x2592)
    (640, 1024),   # 5:8 tall smartphone PDF screenshot (e.g. 1600x2560)
)


@dataclass
class ModelConfig:
    """Full decoupled Zero-Box Zero-Line-Detector Native Multi-Resolution Img2DrawModel configuration."""
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    flow: FlowHeadConfig = field(default_factory=FlowHeadConfig)
    pen3d: Pen3DConfig = field(default_factory=Pen3DConfig)
    roi_height: int = 1024
    roi_width: int = 1024
    cursor_grid_size: int = 64  # Base reference; CenterCursorCrossAttn dynamically adapts to (H//16, W//16) for ANY (H, W)!
    dynamic_resolution: bool = True
    dynamic_min_pixels: int = 320 * 448
    dynamic_max_pixels: int = 1024 * 1024
    dynamic_align: int = 32
    num_modalities: int = 3
    cursor_jitter_train: float = 0.008
    cursor_pred_mix_prob: float = 0.50
    max_flow_chars_per_batch: int = 160


@dataclass
class TrainConfig:
    data_dir: str = "data_v6_universal"
    output_dir: str = "checkpoints/qwen35_2b_v6_universal"
    batch_size: int = 3
    grad_accum: int = 2
    phase_a_epochs: int = 1
    phase_b_epochs: int = 7
    lr_heads: float = 3.0e-4
    lr_lora: float = 1.0e-4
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
