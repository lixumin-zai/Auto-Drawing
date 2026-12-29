# Auto-Draw Studio Plugin (`$auto-draw`, v0.1.0)

本插件采用与 Grounding Studio 同构的 **当前会话 Agent 主导模式**：
- 本地脚本 `skills/auto-draw/scripts/run.py` **纯确定性、零外部大模型调用**；
- 由当前 Codex / Antigravity 会话的 Agent 直接看底图、做语义规划与空间定位、调用确定性手写/SVG/轨迹渲染工具、查看三联自检图验收并导出完整数据包（合成图 + 透明手写层 + 分层二值 Mask + 带时间戳与笔压的书写轨迹 `trajectories.json` / `trajectories.svg` + `mask-labeling` 兼容包）。

## 快速命令

```bash
# 1. 环境与离线笔顺库自检
npm run plugin -- check --project-root .

# 2. 初始化会话（带底图 Mode A/C 或无底图 Mode B 纯文本）
npm run plugin -- init --image ./exam.jpg --mode image-annotate --output-dir ./out/sess1
npm run plugin -- init --mode text-to-handwriting --output-dir ./out/sess_text

# 3. 串行调用确定性工具
npm run plugin -- tool ./out/sess1 --name plan_draw_task --args-file ./plan.json
npm run plugin -- tool ./out/sess1 --name detect_writing_zones --args-file ./zones.json
npm run plugin -- tool ./out/sess1 --name upsert_text_layer --args-file ./layer1.json
npm run plugin -- tool ./out/sess1 --name upsert_primitive_layer --args-file ./mark1.json
npm run plugin -- tool ./out/sess1 --name render_and_verify
# 打开返回的 visual_path 三联自检图肉眼验收后：
npm run plugin -- tool ./out/sess1 --name confirm_visual_review --args-file ./confirm.json
npm run plugin -- tool ./out/sess1 --name finish --args-file ./finish.json

# 4. 复核与导出完整交付包（含 composite.png / masks/ / trajectories.json / ZIP）
npm run plugin -- review ./out/sess1
npm run plugin -- export ./out/sess1 --output-dir ./out/sess1/export
```
