"""Stroke IR, DrawDocument, WriterProfile (with 15 neural preset hands), PenPreset, Trajectory, and Audit schemas."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

DrawMode = Literal["image-annotate", "text-to-handwriting", "query-synth"]
LayerKind = Literal["text", "svg", "primitive", "freehand"]
PenType = Literal["gel", "ballpoint", "fountain", "pencil", "highlighter", "marker"]
BlendMode = Literal["multiply", "alpha"]
PenState = Literal["down", "ligature", "travel"]

QUERY_TYPES = (
    "point",
    "line",
    "text",
    "basic_category",
    "text_ref",
    "state",
    "spatial",
    "ordinal",
    "part",
    "no_target",
)

NEURAL_PRESET_HANDS: dict[str, tuple[str, str]] = {
    "neat": ("工整清秀 (neat)", "工整端正、笔锋清晰的日常学生硬笔手写"),
    "neatest": ("极简工整 (neatest)", "非常整洁规范的楷行硬笔体"),
    "neat_round": ("圆润工整 (neat_round)", "偏圆润柔和的工整笔记手写体"),
    "neat_slant": ("右倾工整 (neat_slant)", "自然微倾、流畅耐看的工整学生体"),
    "neat_slim": ("清瘦修长 (neat_slim)", "字形偏瘦长秀气的工整手写体"),
    "neat_square": ("方正硬朗 (neat_square)", "结构方正紧实的中性笔手写体"),
    "cursive": ("行云行书 (cursive)", "连笔流畅自然的考场行楷/行书手写体"),
    "hurried": ("考场快写 (hurried)", "赶时间连笔快写、节奏紧凑的真实考卷体"),
    "slanted": ("俊逸斜体 (slanted)", "右倾洒脱、收笔果断的批改/笔记体"),
    "round": ("圆润随性 (round)", "笔画圆转柔和的日常手写体"),
    "upright": ("端正竖直 (upright)", "近乎直立、沉稳清晰的理工笔记体"),
    "tall": ("瘦高体 (tall)", "纵向舒展修长的个性化手写体"),
    "wide": ("宽扁体 (wide)", "横向舒展扁平的个性化手写体"),
    "big": ("大气舒展 (big)", "笔画舒展有力的手写体"),
    "small": ("紧凑秀气 (small)", "紧凑小巧、密度较高的手写笔记体"),
}


class WriterProfileConfig(BaseModel):
    profile_id: str
    name: str
    description: str = ""
    neural_hand: str | None = "neat"  # Holograph SDT neural preset hand name (if installed)
    hershey_font: Literal["futural", "scripts", "cursive", "rowmans"] = "futural"
    scale_mult: float = 1.0           # natural size preference (e.g. big=1.16, small=0.85)
    slant_deg: float = 3.0            # subtle extra slant on top of neural hand
    layout_messiness: float = 1.0     # 0=neat typeset, 1=natural real handwriting layout, 2=hurried messy layout
    size_jitter: float = 0.065        # per-char natural scale rhythm
    aspect_jitter: float = 0.05       # subtle per-char width/height ratio variance
    baseline_drift: float = 0.075     # OU random-walk vertical baseline drift (fraction of font size)
    line_slope_deg: float = 0.9       # per-line natural slope std/mean
    spacing_jitter: float = 0.09      # per-char gap rhythm
    stroke_jitter: float = 0.25       # smooth perturbation (auto-attenuated for neural hands!)
    bowing: float = 0.32              # natural wrist curvature on vector/SVG strokes
    overshoot: float = 0.05           # slight start/end overshoot for vector/fallback strokes
    ligature_strength: float = 0.20   # only applied to non-neural fallback strokes
    radical_shift: float = 0.015      # only applied to non-neural fallback strokes
    pressure_variation: float = 0.32
    writing_speed_px_per_sec: float = 360.0
    stroke_pause_ms: float = 65.0
    char_pause_ms: float = 105.0
    line_pause_ms: float = 260.0


class PenPresetConfig(BaseModel):
    pen_id: str
    name: str
    pen_type: PenType = "gel"
    color_hex: str = "#1c202c"
    base_width_px: float = 2.2
    opacity: float = 0.94
    grain: float = 0.06
    ink_bleed_px: float = 0.08
    blend_mode: BlendMode = "multiply"
    tip_angle_deg: float = 38.0
    flat_ratio: float = 1.0
    ink_skip_prob: float = 0.008


def _build_default_writer_profiles() -> dict[str, WriterProfileConfig]:
    profiles: dict[str, WriterProfileConfig] = {
        "student_neat": WriterProfileConfig(
            profile_id="student_neat",
            name="工整学生体 (neat)",
            description="基于真实神经网络多草稿轨迹的工整学生硬笔体",
            neural_hand="neat",
            slant_deg=1.5,
            layout_messiness=0.85,
            size_jitter=0.06,
            aspect_jitter=0.04,
            baseline_drift=0.04,
            line_slope_deg=0.30,
            spacing_jitter=0.06,
            stroke_jitter=0.22,
            bowing=0.35,
            overshoot=0.04,
            ligature_strength=0.18,
            pressure_variation=0.30,
            writing_speed_px_per_sec=320.0,
        ),
        "student_fast": WriterProfileConfig(
            profile_id="student_fast",
            name="考场行楷体 (cursive)",
            description="连笔自然流畅的真实考场行楷手写体",
            neural_hand="cursive",
            slant_deg=2.5,
            layout_messiness=1.18,
            size_jitter=0.085,
            aspect_jitter=0.06,
            baseline_drift=0.055,
            line_slope_deg=0.55,
            spacing_jitter=0.08,
            stroke_jitter=0.32,
            bowing=0.45,
            overshoot=0.06,
            ligature_strength=0.45,
            pressure_variation=0.38,
            writing_speed_px_per_sec=470.0,
            stroke_pause_ms=48.0,
            char_pause_ms=78.0,
        ),
        "student_messy": WriterProfileConfig(
            profile_id="student_messy",
            name="赶时间快写体 (hurried)",
            description="字距紧凑、基线起伏明显的考场快写体，适合构造识别难例",
            neural_hand="hurried",
            slant_deg=4.0,
            layout_messiness=1.55,
            size_jitter=0.12,
            aspect_jitter=0.085,
            baseline_drift=0.09,
            line_slope_deg=0.95,
            spacing_jitter=0.12,
            stroke_jitter=0.48,
            bowing=0.60,
            overshoot=0.085,
            ligature_strength=0.65,
            pressure_variation=0.46,
            writing_speed_px_per_sec=560.0,
            stroke_pause_ms=38.0,
            char_pause_ms=65.0,
        ),
        "teacher_red": WriterProfileConfig(
            profile_id="teacher_red",
            name="教师批改体 (slanted)",
            description="落笔果断、收锋利落、略带洒脱倾斜的批改笔迹",
            neural_hand="slanted",
            slant_deg=3.0,
            size_jitter=0.075,
            aspect_jitter=0.06,
            baseline_drift=0.05,
            line_slope_deg=0.9,
            spacing_jitter=0.08,
            stroke_jitter=0.30,
            bowing=0.50,
            overshoot=0.08,
            ligature_strength=0.35,
            pressure_variation=0.44,
            writing_speed_px_per_sec=460.0,
            stroke_pause_ms=52.0,
            char_pause_ms=85.0,
        ),
        "pencil_sketch": WriterProfileConfig(
            profile_id="pencil_sketch",
            name="铅笔草图体 (upright)",
            description="端正沉稳、适合几何辅助线作图与草稿演算",
            neural_hand="upright",
            slant_deg=0.5,
            size_jitter=0.06,
            aspect_jitter=0.05,
            baseline_drift=0.045,
            line_slope_deg=0.25,
            spacing_jitter=0.065,
            stroke_jitter=0.28,
            bowing=0.36,
            overshoot=0.05,
            ligature_strength=0.12,
            pressure_variation=0.42,
            writing_speed_px_per_sec=290.0,
        ),
    }
    # Also register all 15 neural preset hands directly (`hand_neat`, `hand_cursive`, ...)
    for h_key, (h_name, h_desc) in NEURAL_PRESET_HANDS.items():
        pid = f"hand_{h_key}"
        profiles[pid] = WriterProfileConfig(
            profile_id=pid,
            name=f"手写库 · {h_name}",
            description=h_desc,
            neural_hand=h_key,
            scale_mult=1.16 if h_key == "big" else (0.85 if h_key == "small" else 1.0),
            slant_deg=3.5 if "slant" in h_key else (0.5 if h_key == "upright" else 1.5),
            layout_messiness=1.45 if h_key == "hurried" else (1.18 if h_key == "cursive" else (0.72 if h_key == "neatest" else 1.0)),
            size_jitter=0.09 if h_key in ("hurried", "cursive") else 0.055,
            aspect_jitter=0.05,
            baseline_drift=0.08 if h_key == "hurried" else 0.05,
            line_slope_deg=0.75 if h_key in ("hurried", "slanted") else 0.35,
            spacing_jitter=0.085 if h_key in ("hurried", "cursive") else 0.06,
            stroke_jitter=0.35 if h_key == "hurried" else 0.24,
            bowing=0.38,
            overshoot=0.05,
        )
    return profiles


DEFAULT_WRITER_PROFILES: dict[str, WriterProfileConfig] = _build_default_writer_profiles()


DEFAULT_PEN_PRESETS: dict[str, PenPresetConfig] = {
    "gel_black": PenPresetConfig(
        pen_id="gel_black",
        name="黑色中性笔 (0.5mm)",
        pen_type="gel",
        color_hex="#1c202a",
        base_width_px=2.15,
        opacity=0.94,
        grain=0.05,
        ink_bleed_px=0.05,
        blend_mode="multiply",
        ink_skip_prob=0.006,
    ),
    "gel_blue": PenPresetConfig(
        pen_id="gel_blue",
        name="深蓝中性笔 (0.5mm)",
        pen_type="gel",
        color_hex="#16357a",
        base_width_px=2.15,
        opacity=0.93,
        grain=0.06,
        ink_bleed_px=0.05,
        blend_mode="multiply",
        ink_skip_prob=0.008,
    ),
    "gel_red": PenPresetConfig(
        pen_id="gel_red",
        name="红色批改笔",
        pen_type="gel",
        color_hex="#be1e2d",
        base_width_px=2.45,
        opacity=0.93,
        grain=0.05,
        ink_bleed_px=0.06,
        blend_mode="multiply",
        ink_skip_prob=0.005,
    ),
    "fountain_black": PenPresetConfig(
        pen_id="fountain_black",
        name="蓝黑钢笔 (笔锋变化)",
        pen_type="fountain",
        color_hex="#1d2842",
        base_width_px=2.45,
        opacity=0.92,
        grain=0.07,
        ink_bleed_px=0.10,
        blend_mode="multiply",
        tip_angle_deg=-40.0,
        ink_skip_prob=0.0,
    ),
    "ballpoint_blue": PenPresetConfig(
        pen_id="ballpoint_blue",
        name="蓝色圆珠笔",
        pen_type="ballpoint",
        color_hex="#234894",
        base_width_px=1.85,
        opacity=0.84,
        grain=0.22,
        ink_bleed_px=0.0,
        blend_mode="multiply",
        ink_skip_prob=0.035,
    ),
    "pencil_2b": PenPresetConfig(
        pen_id="pencil_2b",
        name="2B 铅笔",
        pen_type="pencil",
        color_hex="#464b54",
        base_width_px=2.4,
        opacity=0.76,
        grain=0.48,
        ink_bleed_px=0.10,
        blend_mode="multiply",
        ink_skip_prob=0.04,
    ),
    "highlighter_yellow": PenPresetConfig(
        pen_id="highlighter_yellow",
        name="黄色荧光笔",
        pen_type="highlighter",
        color_hex="#f7e34a",
        base_width_px=18.0,
        opacity=0.52,
        grain=0.04,
        ink_bleed_px=0.25,
        blend_mode="multiply",
        tip_angle_deg=25.0,
        flat_ratio=0.30,
        ink_skip_prob=0.0,
    ),
    "highlighter_green": PenPresetConfig(
        pen_id="highlighter_green",
        name="绿色荧光笔",
        pen_type="highlighter",
        color_hex="#6ee7b7",
        base_width_px=18.0,
        opacity=0.48,
        grain=0.04,
        ink_bleed_px=0.25,
        blend_mode="multiply",
        tip_angle_deg=25.0,
        flat_ratio=0.30,
        ink_skip_prob=0.0,
    ),
    "marker_black": PenPresetConfig(
        pen_id="marker_black",
        name="黑色粗记号笔",
        pen_type="marker",
        color_hex="#14161c",
        base_width_px=4.8,
        opacity=0.95,
        grain=0.08,
        ink_bleed_px=0.20,
        blend_mode="multiply",
        ink_skip_prob=0.0,
    ),
}

PAPER_PRESETS: dict[str, dict[str, Any]] = {
    "blank_white": {"name": "纯白打印纸", "bg": "#fbfbf8", "grain": 0.008},
    "warm_paper": {"name": "自然实拍试卷纸", "bg": "#f6f4ed", "grain": 0.011, "vignette": 0.06},
    "lined_paper": {"name": "横线作业纸", "bg": "#fcfbf6", "line_color": "#bed2e4", "margin_color": "#e5a6a6", "grain": 0.009},
    "grid_paper": {"name": "方格演算纸", "bg": "#fbfbf8", "grid_color": "#d2e2e0", "grain": 0.009},
    "mi_grid": {"name": "田字/米字练字格", "bg": "#fcfaf2", "grid_color": "#d88a8a", "grain": 0.010},
    "transparent": {"name": "透明底 PNG", "bg": None, "grain": 0.0},
}


class DrawLayer(BaseModel):
    layer_id: str
    kind: LayerKind
    label: str = ""
    semantic_role: str = "handwritten_answer"
    bind_target: str | None = None
    query_refs: list[str] = Field(default_factory=list)

    bbox_norm: list[float] | None = None
    anchor_norm: list[float] | None = None
    points_norm: list[list[float]] = Field(default_factory=list)

    text: str = ""
    svg: str = ""
    primitive: str = ""
    primitive_params: dict[str, Any] = Field(default_factory=dict)
    freehand_strokes_norm: list[list[list[float]]] = Field(default_factory=list)

    font_size_px: float | None = None
    line_spacing: float = 1.45
    align: Literal["left", "center", "right"] = "left"
    auto_fit: bool = True
    wrap: bool = True

    pen_preset: str = "gel_black"
    color_override: str | None = None
    width_override_px: float | None = None
    writer_profile: str | None = None
    jitter_scale: float = 1.0
    ligature_override: float | None = None
    rotation_deg: float = 0.0
    perspective_quad_norm: list[list[float]] | None = None

    allow_overlap_printed: bool = False
    seed_offset: int = 0


class QuerySpec(BaseModel):
    query_id: str
    query_type: str = "basic_category"
    query: str
    target_layer_ids: list[str] = Field(default_factory=list)
    expected_geometry: Literal["region", "line", "point", "none"] = "region"
    notes: str = ""


class CompositorConfig(BaseModel):
    enable_illumination: bool = True
    enable_psf_match: bool = True
    enable_paper_grain: bool = True
    ink_strength: float = 1.0
    psf_blur_px: float | None = None
    photo_look: Literal["clean", "photo", "scan"] = "clean"


class DrawDocument(BaseModel):
    schema_version: str = "1.0"
    document_id: str = "doc_default"
    mode: DrawMode = "image-annotate"
    title: str = "Auto-Draw Task"
    width: int = 1200
    height: int = 1600
    paper_preset: str = "lined_paper"
    paper_params: dict[str, Any] = Field(default_factory=dict)
    writer_profile: str = "student_neat"
    writer_overrides: dict[str, Any] = Field(default_factory=dict)
    compositor_config: CompositorConfig = Field(default_factory=CompositorConfig)
    seed: int = 42
    instruction: str = ""
    layers: list[DrawLayer] = Field(default_factory=list)
    queries: list[QuerySpec] = Field(default_factory=list)
    answer_slots: list[dict[str, Any]] = Field(default_factory=list)


class StrokeTrajectory(BaseModel):
    stroke_id: str
    stroke_index: int
    layer_id: str
    semantic_role: str = "handwritten_answer"
    pen_state: PenState = "down"
    char_index: int | None = None
    char: str | None = None
    source: str = "stroke_lib"
    pen_preset: str = "gel_black"
    color_hex: str = "#1c202a"
    base_width_px: float = 2.15
    start_time_ms: float = 0.0
    end_time_ms: float = 0.0
    points_px: list[list[float]] = Field(default_factory=list)
    points_norm: list[list[float]] = Field(default_factory=list)
    bbox_px: list[float] = Field(default_factory=list)
    bbox_norm: list[float] = Field(default_factory=list)


class CharBoxMeta(BaseModel):
    char_index: int
    char: str
    source: str
    bbox_px: list[float]
    bbox_norm: list[float]
    stroke_ids: list[str] = Field(default_factory=list)


class LayerRenderMeta(BaseModel):
    layer_id: str
    label: str
    kind: LayerKind
    semantic_role: str
    text: str = ""
    bind_target: str | None = None
    query_refs: list[str] = Field(default_factory=list)
    pen_preset: str = "gel_black"
    color_hex: str = "#1c202a"
    bbox_px: list[float] = Field(default_factory=list)
    bbox_norm: list[float] = Field(default_factory=list)
    polygon_px: list[list[float]] = Field(default_factory=list)
    polygon_norm: list[list[float]] = Field(default_factory=list)
    mask_area_px: int = 0
    stroke_count: int = 0
    point_count: int = 0
    start_time_ms: float = 0.0
    end_time_ms: float = 0.0
    char_boxes: list[CharBoxMeta] = Field(default_factory=list)


class AuditIssue(BaseModel):
    code: str
    severity: Literal["error", "warning", "info"]
    layer_id: str | None = None
    message: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class AuditReport(BaseModel):
    passed: bool
    error_count: int = 0
    warning_count: int = 0
    issues: list[AuditIssue] = Field(default_factory=list)
    layer_collision_ratios: dict[str, float] = Field(default_factory=dict)
    total_ink_coverage: float = 0.0


def resolve_writer_profile(
    profile_id: str,
    overrides: dict[str, Any] | None = None,
) -> WriterProfileConfig:
    base = DEFAULT_WRITER_PROFILES.get(profile_id, DEFAULT_WRITER_PROFILES["student_neat"])
    if not overrides:
        return base.model_copy(deep=True)
    data = base.model_dump()
    for k, v in overrides.items():
        if k in data and v is not None:
            data[k] = v
    return WriterProfileConfig(**data)


def resolve_pen_preset(
    pen_id: str,
    color_override: str | None = None,
    width_override_px: float | None = None,
) -> PenPresetConfig:
    base = DEFAULT_PEN_PRESETS.get(pen_id, DEFAULT_PEN_PRESETS["gel_black"])
    data = base.model_dump()
    if color_override:
        data["color_hex"] = color_override
    if width_override_px is not None and width_override_px > 0:
        data["base_width_px"] = float(width_override_px)
    return PenPresetConfig(**data)
