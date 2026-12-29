export type DrawMode = 'image-annotate' | 'text-to-handwriting' | 'query-synth';
export type LayerKind = 'text' | 'svg' | 'primitive' | 'freehand';
export type ViewMode = 'composite' | 'split' | 'mask' | 'trajectory' | 'base';
export type LayoutComplexity = 'simple' | 'standard' | 'rich';
export type PhotoLook = 'clean' | 'photo' | 'scan';

export interface DrawLayer {
  layer_id: string;
  kind: LayerKind;
  label: string;
  semantic_role: string;
  bind_target?: string | null;
  query_refs: string[];
  bbox_norm?: number[] | null;
  anchor_norm?: number[] | null;
  points_norm: number[][];
  text: string;
  svg: string;
  primitive: string;
  primitive_params: Record<string, unknown>;
  freehand_strokes_norm: number[][][];
  font_size_px?: number | null;
  line_spacing: number;
  align: 'left' | 'center' | 'right';
  auto_fit: boolean;
  wrap: boolean;
  pen_preset: string;
  color_override?: string | null;
  width_override_px?: number | null;
  writer_profile?: string | null;
  jitter_scale: number;
  ligature_override?: number | null;
  rotation_deg: number;
  perspective_quad_norm?: number[][] | null;
  allow_overlap_printed: boolean;
  seed_offset: number;
}

export interface QuerySpec {
  query_id: string;
  query_type: string;
  query: string;
  target_layer_ids: string[];
  expected_geometry: 'region' | 'line' | 'point' | 'none';
  notes?: string;
}

export interface DrawDocument {
  schema_version: string;
  document_id: string;
  mode: DrawMode;
  title: string;
  width: number;
  height: number;
  paper_preset: string;
  paper_params: Record<string, unknown>;
  writer_profile: string;
  writer_overrides: Record<string, unknown>;
  compositor_config: {
    enable_illumination: boolean;
    enable_psf_match: boolean;
    enable_paper_grain: boolean;
    ink_strength: number;
    psf_blur_px?: number | null;
    photo_look?: PhotoLook;
  };
  seed: number;
  instruction: string;
  layers: DrawLayer[];
  queries: QuerySpec[];
  answer_slots: Record<string, unknown>[];
}

export interface StrokeTrajectory {
  stroke_id: string;
  stroke_index: number;
  layer_id: string;
  semantic_role: string;
  pen_state: 'down' | 'ligature' | 'travel';
  char_index?: number | null;
  char?: string | null;
  source: string;
  pen_preset: string;
  color_hex: string;
  base_width_px: number;
  start_time_ms: number;
  end_time_ms: number;
  points_px: number[][];
  points_norm: number[][];
  bbox_px: number[];
  bbox_norm: number[];
}

export interface TrajectoriesPayload {
  schema_version: string;
  document_id: string;
  width: number;
  height: number;
  total_strokes: number;
  total_points: number;
  total_duration_ms: number;
  strokes: StrokeTrajectory[];
  ml_sequence_norm: number[][];
}

export interface AuditIssue {
  code: string;
  severity: 'error' | 'warning' | 'info';
  layer_id?: string | null;
  message: string;
  metrics?: Record<string, unknown>;
}

export interface AuditReport {
  passed: boolean;
  error_count: number;
  warning_count: number;
  issues: AuditIssue[];
  layer_collision_ratios: Record<string, number>;
  total_ink_coverage: number;
}

export interface RenderResponse {
  document: DrawDocument;
  meta: Record<string, unknown>;
  trajectories: TrajectoriesPayload;
  trajectories_svg: string;
  audit: AuditReport;
  base_image?: string;
  composite_image: string;
  ink_alpha_image: string;
  all_mask_image: string;
  layer_masks: Record<string, string>;
  mask_overlay_image: string;
  trajectory_preview_image: string;
  compare_grid_image: string;
  grounding_annotations: Record<string, unknown>;
  question_det_handwriting: Record<string, unknown>;
}

export interface PresetsResponse {
  writer_profiles: Record<string, { profile_id: string; name: string; description: string }>;
  pen_presets: Record<string, { pen_id: string; name: string; pen_type: string; color_hex: string; base_width_px: number }>;
  paper_presets: Record<string, { name: string; bg: string | null }>;
  primitives: Record<string, string>;
  query_types: string[];
  stroke_library: {
    neural_hand_count?: number;
    neural_cjk_count?: number;
    mathwriting_symbol_count?: number;
    hanzi_count: number;
    hershey_fonts: string[];
    symbol_count: number;
  };
}

export interface HealthResponse {
  status: string;
  vlm_configured: boolean;
  default_model: string;
  stroke_library: {
    neural_hand_count?: number;
    neural_cjk_count?: number;
    mathwriting_symbol_count?: number;
    hanzi_count: number;
    hershey_fonts: string[];
    symbol_count: number;
  };
}

export interface StreamEvent {
  type: string;
  turn?: number;
  name?: string;
  ok?: boolean;
  result_summary?: string;
  message?: string;
  cumulative_cost?: number;
  result?: Record<string, unknown>;
}
