# Auto-Draw Studio

**Auto-Draw Studio** 是参考 Grounding Studio 工程体系构建的 **自动手写字迹、像素级 Mask 与完整书写轨迹生成 Agent 与工作台**。

底层采用 **「15 套真实神经网络多草稿手写轨迹库（3,872 常用汉字多草稿 + 同风格全 62 英数字 48–72 草稿）+ 229 个 Google MathWriting 真实手写数学符号 + 9,574 生僻汉字笔顺兜底 + 零重型 LaTeX 轻量公式排版 + SVG 轮廓手写化与教学原语 + 真实版面随性引擎（OU 基线动量/行首漂移/行斜率/手腕拱弧）+ 纸张光学融合」**，天然保证：
1. **第一公民级书写轨迹输出**：每一笔输出带原图像素坐标、0–1000 归一化坐标、压力值与真实书写时间戳 `t_ms` 的 `trajectories.json`、可直接用于联机手写模型的 `ml_sequence_norm` 增量序列、有序 `trajectories.svg` 以及前端逐笔动画回放；
2. **像素级零漂移二值 Mask**：同步输出整图与逐图层精确掩码及紧致多边形，原图印刷文字 0 篡改；
3. **可调版面复杂度与双 Agent 架构**：支持 `简洁 / 标准 / 复杂(涂改/侧注/箭头)` 版面档位、`layout_messiness`（`0.0~2.0`）连续随性度滑块与 `clean / photo / scan` 光影质感；同时提供独立后端多轮 VLM 闭环 Harness（含高并发批处理）与当前会话 Agent 主导的 `$auto-draw` 插件技能，一键导出 `mask-labeling` 兼容包。

## 三种核心模式

| 模式 | 输入 | 输出 |
| --- | --- | --- |
| **Mode A · 图生图作答与批注** (`image-annotate`) | 底图 + 任务指令 | 合成新图 `composite.png`、透明手写层 `ink_alpha.png`、分层 `masks/`、完整书写轨迹 `trajectories.json` / `trajectories.svg`、`meta.json` |
| **Mode B · 纯文本/公式手写生成** (`text-to-handwriting`) | 中/英/数/轻量数学公式（`x^2`、`a_1`、`\frac{a}{b}`、`\sqrt{x}`、`\vec{F}`、几何符号）+ 纸张与笔迹人设 | 手写图片 + 分层 Mask + 逐字/逐笔书写轨迹 |
| **Mode C · Query 驱动数据合成** (`query-synth`) | 目标 Query 列表（对齐 `mask-labeling` 10 类 Query，含拒识 `no_target`）+ 可选底图 | 满足 Query 约束的合成图 + 零漂移 Ground Truth 标注包 + 书写轨迹 |

## 快速启动

```bash
# 1. 初始化 Python 虚拟环境与前端依赖
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
npm run setup

# 2. 下载/编译离线字库（含 15 套神经网络手写轨迹 + MathWriting 符号 + Make Me a Hanzi 兜底）
npm run download-strokes

# 3. 零 API 费用一键生成三模式复杂版面演示样本（demo_out/）
npm run demo

# 4. 启动后端 (8175) 与 Web 工作台 (5175)
npm run backend
npm run dev
```

打开 `http://localhost:5175/` 即可使用 Web 工作台（支持合成图、原图拉帘对比、Mask 掩码视图、**书写轨迹逐笔动画回放**、版面复杂度档位与 `layout_messiness` 随性度实时调节、15 套真实手写体切换、实拍光影与 ZIP 导出）。

## 双 Agent 模式使用

### 1. 独立多模态 VLM 闭环 Harness & 批量 CLI

复制 [backend/.env.example](backend/.env.example) 为 `backend/.env` 并填写 `AUTODRAW_BASE_URL` / `AUTODRAW_API_KEY`（兼容 `REFDET_*`）：

```bash
# 单任务闭环运行
npm run harness -- --image ./exam.jpg --mode image-annotate -i "作答第1-3题并红笔打勾" -o out/run1

# 高并发批量合成（支持图片目录或 JSONL 清单、断点续跑与预算上限）
npm run batch-draw -- ./tasks.jsonl -o ./batch_out --concurrency 3 --resume --max-total-cost 20
```

### 2. 当前会话 Agent 主导插件 (`$auto-draw`)

```bash
npm run plugin -- check --project-root .
npm run plugin -- init --image ./exam.jpg -o out/sess1
# 串行调用 tool -> render_and_verify -> confirm_visual_review -> finish
npm run plugin -- export out/sess1
```

## 自动化测试

```bash
npm run test:api
npm run test:plugin
npm run build
```

## 数据署名

可选下载的 15 套神经网络预置手写轨迹与 MathWriting 数学符号数据源自开源项目 Holograph (`holograph-data-v1.tar.gz`)，遵循 **CC BY-NC-SA 4.0** 协议，详见 [assets/holograph/ATTRIBUTION.md](assets/holograph/ATTRIBUTION.md)。
