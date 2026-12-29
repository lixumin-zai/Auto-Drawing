---
name: auto-draw
description: 由当前会话 Agent 直接驱动确定性单线笔顺与 SVG 手绘引擎，支持图生图手写作答/圈画打勾、纯文本/轻量化公式手写生成以及 Query 驱动数据合成，输出新图、像素级分层 Mask、完整带时间戳与笔压的书写轨迹（trajectories）及 mask-labeling 兼容标注包。
---

# 当前 Agent 主导的自动手写字迹与轨迹生成（`$auto-draw`）

你就是本流程的主模型：直接看底图（或理解纯文本/Query 需求）、规划书写内容与空间布局、调用确定性单线笔顺与 SVG 手绘引擎、查看渲染三联自检图验收并微调。本地 Python 脚本不调用任何外部大模型 API。

## 准备

1. 使用 `scripts/run.py check --project-root <Auto-Draw仓库根目录>` 检查 Python 依赖与离线单线笔顺库（`hanzi_medians.json.gz` 与 `hershey_fonts.json`）。
2. 使用 `init` 初始化独立会话目录：
   - 图生图 / Query 合成模式：`init --image <底图路径> --mode image-annotate|query-synth --output-dir <会话目录>`，然后用看图工具查看底图。
   - 纯文本手写模式：`init --mode text-to-handwriting --output-dir <会话目录>`。
3. 所有工具参数参考 [commands.md](references/commands.md)，统一使用 `0–1000` 归一化坐标。

## 逐步执行（同一会话内严格串行）

1. `plan_draw_task`：设定模式（`image-annotate` / `text-to-handwriting` / `query-synth`）、写字人人设（5 套场景人设 + 15 套真实神经网络多草稿手写体 `hand_neat` / `hand_cursive` / `hand_hurried` / `hand_slanted` 等）、`writer_overrides.layout_messiness`（`0.0~2.0` 控制版面随性度）、`photo_look`（`clean`/`photo`/`scan`）、纸张模板（无底图时）以及 Mode C 的 `queries[]`。
2. （有底图时）按需调用 `detect_writing_zones` 或 `crop_zoom` 精确定位填空横线、括号区间和空白区域，打开返回的 `visual_path` 核查位置。
3. 写入手写内容图层：
   - `upsert_text_layer`：中英数与轻量化公式（支持 `x^2`、`a_1`、`\frac{a}{b}`、`\sqrt{x}`、`\vec{F}`、`∠△⊥∥∵∴π±×÷≤≥≠≈°→⇌`，无需重型 LaTeX）。
   - `upsert_primitive_layer`：打勾 `checkmark`、半勾 `half_check`、打叉 `cross`、圈选 `circle`/`ellipse`、下划线 `underline`/`double_underline`/`wavy_line`、箭头 `arrow`/`curved_arrow`、虚线辅助线 `dashed_line`、直角标 `right_angle`、涂改 `strikethrough`/`scribble`、荧光笔 `highlighter` 等。
   - `upsert_svg_layer`：任意自定义 SVG 轮廓自动转手绘轨迹。
   - `upsert_freehand_layer` / `run_python_draw`：直接写入自定义轨迹或在安全 Python 沙箱中程序化生成几何图表。
4. `render_and_verify`：触发确定性审计（印刷墨迹碰撞率、画布越界、轨迹时间戳单调性、Query 绑定完整性），并打开返回的 `visual_path` 三联自检图（合成图 | Mask 叠加图 | 书写轨迹时序图）肉眼核查。
5. 发现压字、偏位、字号过大过小或笔迹不够自然时，直接 `upsert_*` 覆盖修正对应 `layer_id` 并再次 `render_and_verify`。
6. 确认最新三联图无误后，调用 `confirm_visual_review(preview_revision=..., note=...)`，再调用 `finish(summary=...)`。
7. 最后运行 `export` 导出完整交付包：`composite.png`、`ink_alpha.png`、`masks/`、`trajectories.json`（含 pixel/norm/pressure/`t_ms` 与 ML 增量序列）、`trajectories.svg`、`meta.json`、`exports/grounding_project.json`、`exports/questions_handwriting.json` 与 `.zip`。
