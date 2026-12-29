# Img2Draw — 解耦 VLM + 3D 连续笔尖 Flow Matching 整图轨迹恢复系统

实现「整张包含印刷体 + 手写体的图片 → 全图文字像素对齐多维书写轨迹」的完整数据构建、解耦模型、训练评测与 Web 动画展示工作台。

## 核心特点

1. **VLM 骨架完全解耦（1 行配置热替换）**：
   - 所有 VLM 骨架统一实现 `img2draw/models/backbones/base.py` 中的 `BaseVLMBackbone` 契约，并通过 `@register_backbone` 注册；
   - 已内置 `qwen3_5`（支持 Qwen3.5-0.8B / 2B / 4B / 9B）与 `qwen_vl_generic`（支持 Qwen2.5-VL / Qwen3-VL）；
   - 更换骨架只需改 `--backbone` 与 `--model-path`，`BoxHead`、`InkGate`、`ModalityHead`、`BoxEnc`、`HighResInkEncoder` 与 `StrokeFlowMatchingDiT` 零改动。
2. **方案 A（1 字 = 1 Token，零 `<loc>`/`<ink>` 冗余）**：
   - 中文严格单字切分（防止 BPE 多汉字合词）；
   - 隐状态直出连续锚框 `BoxHead` 并通过 `BoxEnc(prev_bbox)` 零长度回灌（空间手指防重复字错位）；
   - 所有有墨字符统一用 **3D 连续笔尖流 `[160, 5]: [x, y, z_press_lift, dt, alive]`** + **6 步 Rectified Flow + `grid_sample` 高清像素吸附**生成。
3. **印刷 + 手写双模态真实数据构建**：
   - 印刷体：真实 Songti / Heiti / 教材 TTF 像素渲染 + `hanzi_medians` / `hershey` 规范笔顺距离变换脊线对齐；
   - 手写体：复用 `auto-draw` 15 套神经网络多草稿笔迹 + MathWriting + 物理 SDF 笔刷与纸张/平板光影合成。

## 快速运行

```bash
# 1. 构建印刷 + 手写混合数据集（单行训练/验证集 + 整页混合测试试卷）
python -m img2draw.data.generator --out-dir img2draw/data_out --num-train 2400 --num-val 160 --num-pages 12

# 2. 两阶段 GPU 训练（支持任意已注册 VLM 骨架）
python -m img2draw.train \
  --backbone qwen3_5 \
  --model-path /mnt/cfs/theta/models/Qwen/Qwen3.5-0.8B \
  --data-dir img2draw/data_out \
  --output-dir img2draw/checkpoints/qwen35_0.8b_run1

# 3. 真实自回归 + Flow Matching 推理评测（验证行 + 整页混排试卷）
python -m img2draw.evaluate \
  --ckpt img2draw/checkpoints/qwen35_0.8b_run1/best \
  --data-dir img2draw/data_out \
  --out-dir img2draw/eval_out

# 4. 启动 10009 端口 Web 可视化展示工作台
python -m img2draw.web.server \
  --ckpt img2draw/checkpoints/qwen35_0.8b_run1/best \
  --data-dir img2draw/data_out \
  --eval-dir img2draw/eval_out \
  --port 10009
```
