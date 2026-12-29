# `$auto-draw` 工具参数参考

调用方式：

```bash
python3 <skill_dir>/scripts/run.py tool <session_dir> --name <tool_name> --args-file <args.json>
# 或内联 JSON：
python3 <skill_dir>/scripts/run.py tool <session_dir> --name render_and_verify --args '{}'
```

## 常用工具参数示例

### 1. `plan_draw_task`
```json
{
  "mode": "image-annotate",
  "title": "数学小测作答与批改",
  "writer_profile": "student_fast",
  "seed": 42,
  "instruction": "作答第1-3题并红笔批改"
}
```

### 2. `detect_writing_zones`
```json
{
  "bbox_norm": [60, 100, 940, 420],
  "kind": "auto"
}
```

### 3. `upsert_text_layer`
```json
{
  "layer_id": "ans_1",
  "text": "解：x = \\frac{-b ± \\sqrt{b^2 - 4ac}}{2a}",
  "bbox_norm": [120, 440, 620, 650],
  "font_size_px": 32,
  "pen_preset": "gel_blue",
  "semantic_role": "handwritten_answer"
}
```

### 4. `upsert_primitive_layer`
```json
{
  "layer_id": "tick_1",
  "primitive": "checkmark",
  "bbox_norm": [880, 120, 955, 175],
  "pen_preset": "gel_red",
  "writer_profile": "teacher_red",
  "semantic_role": "grading_mark",
  "allow_overlap_printed": true
}
```

### 5. `upsert_svg_layer`
```json
{
  "layer_id": "flow_1",
  "svg": "<svg viewBox='0 0 300 120'><rect x='10' y='20' width='100' height='60'/><line x1='115' y1='50' x2='185' y2='50'/><circle cx='230' cy='50' r='35'/></svg>",
  "bbox_norm": [150, 680, 750, 880],
  "pen_preset": "gel_black"
}
```

### 6. `confirm_visual_review` & `finish`
```json
{ "preview_revision": 3, "note": "已查看三联自检图，填空位置居中无压字，轨迹时序完整。" }
```
```json
{ "summary": "已完成全部作答、辅助线与红笔批改，输出合成图、Mask 与完整轨迹。" }
```
