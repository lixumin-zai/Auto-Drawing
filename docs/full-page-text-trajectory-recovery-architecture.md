# 整图全元素书写轨迹恢复模型 — 最终技术方案（Final Spec）

> 版本：v3.0 Final（定稿）  
> 记录时间：2026-12-29  
> 适用项目：Auto-Draw Studio（正向「轨迹 → 图像」合成引擎的逆向任务：**「任意实拍/扫描/平板整图 → 全页像素对齐多维书写轨迹」**）

---

## 一、最终定稿方案总览

结合**开源轻量 OCR-VLM 基座生态**、**整页推理延迟与 Token 效率**、**多维连续笔迹保真度**以及**全元素统一扩展性**，最终定稿采用 **「分层图层软解耦 + 1 字/原语 = 1 Token 开源 OCR-VLM（隐状态直出连续锚框）+ 3D 连续笔尖 Flow Matching（内嵌 `grid_sample` 像素吸附）」** 架构：

1. **核心范式（方案 A 定稿）**：
   - **绝不输出冗余 `<loc>`/`<ink>` 坐标 Token**——**1 个汉字 / 1 个数学符号 / 1 个绘图原语严格只占 1 个 VLM Token**（比显式坐标 Token 缩短 **6×**，一行 25 字仅 25 步）；
   - 坐标框 `bbox_j`、有无墨水门控 `has_ink`、模态标签直接从每个 Token 的隐状态 $h_j$ 经极轻量并行头连续回归，并通过 `TokenEmb + BoxEnc(bbox)` **零长度增量地回灌下一步**（作为“空间手指”根除重复字错位）；
   - 位置 $(x, y)$、笔宽/压力、牵丝虚实、字内提笔与运笔节奏，统一封装为 **3D 连续物理笔尖流 $C_j \in \mathbb{R}^{160 \times 5}$**，交由轻量 1D-DiT **Rectified Flow（6 步去噪 + 高清特征 `grid_sample` 吸附）** 批量并行生成。
2. **覆盖范围**：
   - 同一套主干模型无缝覆盖：**印刷文字、手写文字、2D 数学公式、21 类批改/阅读符号、手绘/印刷表格、学科配图与简笔画**；
   - 照片、彩色插画、二维码等非线条资产显式标为 `non_writable_asset` 跳过（可选开启线稿临摹模式）。
3. **数据护城河**：
   - **离线印刷字体标准笔顺编译器 + Auto-Draw 全元素 2D 引擎 + Blender 3D 实拍/平板场景渲染（精确 3D-to-2D 亚像素轨迹投影）+ 无标注真图可微渲染自监督**。
4. **工程输出对齐**：
   - 直接输出兼容本项目 `backend/engine/exporters.py` 的 `trajectories.json`、`ml_sequence_norm` 与 `trajectories.svg`，无缝接入前端 `TrajectoryPlayerCanvas.tsx` 逐笔动画回放。

---

## 二、总体架构流水线（Stage 0 ~ Stage 4）

```mermaid
flowchart TD
    I["输入整页图像 I (手机实拍 / 扫描 / 平板手写)"] --> S0["Stage 0: 高清图像金字塔 + 可选可逆几何展平 (保留 T_inv)"]
    S0 --> S1["Stage 1: 整页版面解析 & 4通道非互斥墨迹软解耦"]

    S1 --> M["非互斥软透明度: alpha_print, alpha_hw, alpha_mark, alpha_line_diag"]
    S1 --> R["有序区域路由: 文本行 / 2D公式 / 批改符号 / 表格 / 配图 / 非可写位图"]

    M --> ROI["局部高清 ROI 裁剪 + 5通道输入 [RGB, alpha_target, alpha_other]"]
    R --> ROI
    R -- "照片 / 彩图 / 二维码" --> SKIP["标记 non_writable_asset 跳过 (可选线稿临摹)"]

    ROI --> VLM["Stage 2A: 开源 OCR-VLM 主干 (1字/原语 = 1 Token, 零 loc/ink 冗余)"]
    VLM --> H1["并行轻量头: 连续锚框 Box Head + Ink Gate + 模态分类"]
    H1 -- "TokenEmb + BoxEnc(bbox) 零长度回灌 (空间手指防重字)" --> VLM

    H1 --> FM["Stage 2B: 3D 连续笔尖 Flow Matching Head (6步 Rectified Flow + grid_sample 像素吸附)"]
    FM -- "配图/复杂乱序场景: 更新已画掩码 drawn_mask 逐项销项" --> VLM

    ROI -- "超密印刷表格 / 百线工程图" --> FAST["确定性几何线框通道: 线段检测 + 三次贝塞尔对齐"]

    FM --> S3["Stage 3: 可选可微胶囊笔刷精修 (复用 brush.py SDF, 锁死像素 IoU 0.92+)"]
    FAST --> S3
    S3 --> S4["Stage 4: T_inv 逆映射原图坐标 + 路径颜色采样 + 阅读/作图顺序组装"]
    S4 --> OUT["输出 trajectories.json / ml_sequence_norm / trajectories.svg"]
```

---

## 三、核心模块详细规约

### Stage 0：高清图像金字塔与可逆预处理
- 保留原图高清分辨率金字塔，确保小五号印刷字（16–24 px）在 Stage 2 裁剪后保持清晰笔画拓扑；
- 仅对极端大角度斜拍/强卷曲书页做可逆几何展平并记录 $T_{\text{warp}}^{-1}$；常规轻度倾斜/曲面由 Blender 3D 训练的 Stage 2 直接在原图坐标系原生处理，零展平误差。

---

### Stage 1：整页版面解析 + 4 通道非互斥软解耦
采用轻量化视觉主干（如 ConvNeXt-Base / Swin-B + FPN）联合完成：
1. **非互斥 Sigmoid 软透明度预测**（解决“手写压印刷下划线”“红笔批改压黑笔”“几何字母紧贴辅助线”）：
   - $\alpha_{\text{print}} \in [0, 1]$：印刷文字与公式；
   - $\alpha_{\text{hw}} \in [0, 1]$：手写文字与公式；
   - $\alpha_{\text{mark}} \in [0, 1]$：批改勾叉、圈选、波浪线、箭头、涂改、荧光笔；
   - $\alpha_{\text{line\_diag}} \in [0, 1]$：表格框线、印刷下划线、几何/物理/化学配图线条。
2. **多边形区域检测与全页阅读/绘制顺序**：
   - 切分出独立的文本行、2D 公式块、批改区、表格、配图与非可写位图区域，彻底打破整页序列长度瓶颈，实现**全页区域 Batch 并行推理**。
   - **关键规则**：表格内的文字归 `alpha_print`/`alpha_hw`，配图内的标注字母/数字（如 `A, B, C, 30°`）剥离归入文字流，表格与配图分支只负责纯线条图形。

---

### Stage 2A：基于开源 OCR-VLM 基座的「1 字 = 1 Token」语义与空间规划器

#### 1. 推荐开源基座选型
| 基座候选 | 参数量级 | 核心优势 | 推荐场景 |
| --- | --- | --- | --- |
| **PaddleOCR-VL**（首选轻量化） | ~1.0B–1.2B | 专精中文文档/试卷/公式/表格解析，高吞吐低显存 | 高并发生产部署、边缘/单卡实时整页解析 |
| **Qwen2.5-VL-3B**（首选通用全能） | ~3B | 原生动态高分辨率 + 极强空间 Grounding + 优秀手写/配图泛化 | 复杂实拍、潦草手写、学科配图全能旗舰版 |
| **DeepSeek-OCR** | 轻量高压缩 | 极高光学 Token 压缩率，长文档吞吐极高 | 超密集多栏印刷文档参考底座 |

#### 2. 开源 OCR-VLM 嫁接改造 4 处精准手术（不破坏预训练能力）
1. **视觉输入层无损扩通道**：
   - 在原 ViT / Patch-Embed 首层卷积的 RGB 3 通道旁，**零初始化追加 3 个通道**：`[alpha_target, alpha_other, drawn_mask]`（共 6 通道）；
   - 训练初期完全保留开源 OCR 原有 RGB 视觉权重，零冷启动损失。
   - **特征保留要求**：保留步长 $\le 4$（针对 $H=96\text{px}$ 局部行图）的高清特征图 $F_{\text{highres}}$ 专供 Stage 2B 做 `grid_sample`，绝不经过 8× 强有损压缩。
2. **Tokenizer 关键避坑——禁止中文 BPE 多字合并**：
   - 开源 VLM 词表常把“三角形”“函数”“因为”合并成 1 个 BPE Token，若直接喂入字级 Flow Matching 会导致单 Chunk 超过 30 笔撑爆容量；
   - **规约**：中文统一按单字原有 Token ID 展开（**严格 1 汉字 = 1 Token，零修改原词表 Embedding**）；英文保留短 Subword（如 `the`, `ing`，顺便天然适配英文连笔草书）；数学公式保留标准 LaTeX 符号（`\frac`, `\sqrt`, `^`, `{`, `}`）；仅在词表末尾追加 **~15 个图形/批改特殊 Token**（`<prim:line>`, `<prim:poly>`, `<prim:circle_arc>`, `<prim:curve>`, `<prim:dashed>`, `<prim:arrow>`, `<prim:free_stroke>`, `<sym:check>`, `<sym:cross>`, `<sym:circle>`, `<sym:brace>`, `<sym:scribble>`, `<sym:right_angle>` 等）。
3. **1 字 = 1 Token 零冗余输出 + 三路并行轻量头**：
   - VLM 自回归输出最干净的语义序列，**不吐任何 `<loc>` 或 `<ink>` 占位 Token**：
     - 混排文本行（8 字仅 8 Token）：`我 的 家 的 门 是 木 的 <eos>`
     - 二维公式（结构符自动门控跳过）：`\frac { x ^ { 2 } + 1 } { 2 } <eos>`
     - 几何配图（4 元素仅 4 Token）：`<prim:circle_arc> <prim:poly> <prim:dashed> <sym:right_angle> <eos>`
   - 在每个解码步 $j$ 的末层隐状态 $h_j \in \mathbb{R}^{d}$ 上，并行挂载 3 个极轻线性/MLP 头（总参数 < 2M，**零额外解码步数**）：
     - **`Box Head`**：$b_j = \sigma(\text{MLP}_{\text{box}}(h_j)) \in [0, 1]^4$（连续回归 ROI 内粗锚框 `[x1, y1, x2, y2]`；可选附加 4 维预测线条起终点 `[xs, ys, xe, ye]`）；
     - **`Ink Gate`**：$g_j = \sigma(\text{Linear}_{\text{gate}}(h_j)) \in [0, 1]$（判断该 Token 是否有实际墨迹；空格、`{`、`}`、`^` 输出 `0` 直接跳过 Flow Matching）；
     - **`Modality Head`**：分类 `source_type ∈ {printed, handwritten, mark, diagram}`。
4. **「空间手指」零长度增量回灌（根除重复字 `"的的的的的"` 错位）**：
   - 第 $j$ 步产出的连续框 $b_j$（以及可选的上一元素实际笔尖结束态 $s_j = [x_{\text{end}}, y_{\text{end}}, z_{\text{end}}]$），经轻量线性编码后**直接加到下一步的 Token 输入嵌入中**：
     $$\text{InputEmb}_j = \text{TokenEmb}(y_j) + \text{BoxEnc}(b_j) + \text{EndStateEnc}(s_j)$$
   - **Token 序列长度一格不增**，但每个 `"的"` 进入下一步时都明确告知模型“我的手指刚刚写完 `x ∈ [0.33, 0.42]`”，彻底杜绝跳字、重字与死循环！

---

### Stage 2B：统一 3D 连续笔尖 Flow Matching Head（“运笔手腕”）

所有经 `Ink Gate > 0.5` 的有墨元素（印刷字、手写字、公式符号、批改符号、绘图原语）共享**同一个**轻量级 Flow Matching Head。

#### 1. 统一的 3D 连续物理笔尖张量表示（$C_j \in \mathbb{R}^{160 \times 5}$）
彻底放弃离散 0/1 提笔标志，将每个元素建模为物理空间中 **100% 连续无瞬移**的 3D 笔尖轨迹，按曲率自适应采样至固定长度 $M = 160$：

| 通道索引 | 物理含义 | 取值域 | 核心设计意图 |
| --- | --- | --- | --- |
| **0, 1** | 局部坐标 $(x_k, y_k)$ | $[-1, +1]$ | 定义在 `bbox_j` 局部归一化框内：所有大小字号尺度不变，精度提升 10×，且物理隔离其他重复字 |
| **2** | **统一压感/笔宽/提笔轴 $z_k$** | $[-1, +1]$ | • **$z_k > +0.05$**：落笔书写，幅值直接代表图像可见的**归一化笔宽/压感**（宋体横细竖粗 / 手写起收锋）；<br>• **$z_k \in [-0.05, +0.05]$**：虚笔牵丝（`ligature`）；<br>• **$z_k < -0.05$**：提笔空中移笔（笔画间插入 2–4 个平滑飞行点，$z_k$ 沉至 $-0.8$，彻底消除 `0.48` 切笔模糊与坐标瞬移！） |
| **3** | 归一化时间增量 $\Delta t_k$ | $[0, 1]$ | 编码真实运笔节奏（直段快、拐角顿笔慢、笔间停顿） |
| **4** | 字内有效截断标志 `alive` $a_k$ | $[-1, +1]$ | 有效书写段 $+1$，写完后跌至 $-1$ 悬空静止；推理时按 $a_k < 0$ 截断，统一兼容 1 笔（“一”）到 18 笔（“赢”） |

#### 2. 网络结构与去噪内 `grid_sample` 像素级吸附
- **骨干**：极轻量 6 层 1D-DiT（宽 512，约 40M–60M 参数），通过 AdaLN 注入流时间 $t$ 与条件向量 $c_j = \text{Proj}(h_j, b_j, s_{j-1})$。
- **去噪循环（仅 6 步 Rectified Flow 欧拉积分）**：
  - **第 1–2 步（$t: 0 \to 0.33$）**：依托 VLM 的阅读先验 $h_j$，将整字/原语的规范笔顺和整体拓扑骨架快速成形；
  - **第 3–6 步（$t: 0.33 \to 1.0$）**：每步将当前坐标 $X_t[:, 0:2]$ 映射回 ROI 坐标系，调用 `F.grid_sample(F_highres, coords_roi)` 实时采样**每个点正下方的高清图像像素特征**拼接注入 1D-DiT，让轨迹在最后几步直接“低头看着脚下的墨迹边界”，把中心线和笔宽 $z_k$ 亚像素级吸到原图墨迹上！
- **两种推理调度模式（自动切换）**：
  - **文字行 / 公式块（极速批并行）**：VLM 跑完整行（约 25 步，~25ms）→ 把整行所有有墨元素的 `(h_j, b_j)` 拼成一个大 Batch → Flow Matching **一次性 6 步全部并行去噪完毕**！
  - **配图 / 极乱序草稿（`drawn_mask` 销项闭环）**：每生成完 1 个绘图原语 $C_j$，将其快速栅格化累加到 `drawn_mask`（< 0.2ms）供 VLM 看到剩余未画线条，直到剩余墨迹清空输出 `<eos>`，杜绝重画与漏画。

---

### Stage 3 & Stage 4：可微胶囊精修、颜色采样与标准输出
- **Stage 3（可选轻精修）**：复用本项目 `backend/engine/brush.py` 对应的 PyTorch 可微胶囊 SDF 渲染器（后期可蒸馏为单步前馈 `StrokeRefineNet`），固定笔顺拓扑微调控制点与笔宽，将最终像素贴合度拉升至 $\text{IoU} \ge 0.92$。
- **Stage 4（回映与导出）**：
  1. 截断 `alive < 0` 尾部，按 `z > 0.05` 切分落笔笔画（`[-0.05, 0.05]` 标为 `ligature`，`< -0.05` 累加提笔停顿时间）；
  2. 将局部 `[-1, 1]` 映射回 ROI 再经 $T_{\text{warp}}^{-1}$ 还原原图绝对坐标 `points_px` / `points_norm`；
  3. 沿每条落笔路径在原图上直接采样中值前景色作为 `color_hex`（黑/蓝/红/荧光色自动零误差还原）；
  4. 按 Stage 1 全页阅读/作图顺序拼装，直接输出 100% 兼容 `auto-draw` 的 `trajectories.json` / `ml_sequence_norm` / `trajectories.svg`。

---

## 四、全页全元素统一处理规范

| 页面元素 | Stage 1 图层与路由 | VLM 输出（1 元素 = 1 Token） | 轨迹生成与特化策略 | 默认绘制顺序 |
| --- | --- | --- | --- | --- |
| **印刷 / 手写文字** | `alpha_print` / `alpha_hw` + 文本行 | 中文单字 / 英文短 Subword | **Stage 2B 统一 3D Flow Matching（整行并行）** | 阅读顺序 → 规范/真实笔顺 |
| **二维数学公式** | `alpha_print` / `alpha_hw` + 2D 公式块 | LaTeX 符号（`{}`/`^` 经 `Ink Gate=0` 跳过） | **Stage 2B 统一 3D Flow Matching** | 人类手写公式顺序 |
| **批改 / 阅读符号** | `alpha_mark` + 批注区 | `<sym:check/cross/circle/arrow/scribble/...>` | **Stage 2B 统一 3D Flow Matching** | 紧随关联题干/解答或独立批改层 |
| **表格** | `alpha_line_diag`（框线）+ 文字层（格内字） | 格内字走文字流；手绘表框走 `<prim:line>` | **超密印刷表走结构化线段 + 微弯三次贝塞尔对齐**；手绘表走 Flow Matching | 外边框 → 内横线 → 内竖线 → 斜线 → 格内文字 |
| **学科配图 / 简笔画** | `alpha_line_diag`（**图内标注字已剥离进文字流**） | `<prim:circle_arc/poly/curve/dashed/free_stroke>` | **Stage 2B + `drawn_mask` 销项闭环**（`<prim:dashed>` 由 $z$ 轴周期起伏原生画出；百线工程图走 2D 矢量追踪兜底） | 外轮廓/坐标轴 → 曲线/辅助虚线 → 角标 → 图内标注字 |
| **照片 / 彩图 / 二维码** | `non_writable_asset` | 跳过 | 默认不生成假轨迹（可选独立“LineArt 线稿临摹模式”） | — |

---

## 五、全能数据工厂（字体编译 + Auto-Draw 2D + Blender 3D 渲染）

1. **离线印刷字体标准笔顺库（`printed_font_trajectories.pkl`）**：
   - 覆盖 20–30 套商用合规开源字体（思源宋体/黑体、霞鹜文楷、仿宋、Liberation、Inter、Latin Modern Math / STIX）；
   - 使用本项目 `hanzi_medians.json.gz` + 规范西文/符号母版 → TPS 粗配准 → PyTorch 可微胶囊 SDF 80 步精配准（$\text{IoU} \ge 0.92$ 质检入库），确保印刷体拥有**100% 规范笔顺 + 零毛刺中轴 + 准确笔宽包络**。
2. **Auto-Draw 2D 全元素合成扩展**：
   - **印刷像素由真实 TTF 直接渲染**，GT 轨迹查表对齐（零字体域差异）；
   - **手写层**融合多风格神经网络轨迹 + SDF 物理笔刷 + 真实联机公式/手写库；
   - **非文字层**整合 `svg_rough.py` 21 类批改原语 + 程序化表格/几何题/函数图像/电路/化学 RDKit SVG + 联机简笔画（QuickDraw 等）；
   - **专项难例配比**：30%–50% 构造交叠（手写压下划线、红笔压黑笔、字压表格线），**5%–10% 构造极端重复串**（`"的的的的"`、`"111111"`、`"00000"`、`"========="`）专门强化空间手指抗错位能力。
3. **Blender 3D 实拍 & 平板场景引擎（击穿 Sim-to-Real）**：
   - **纸面实拍场景**：3D 弯曲/折痕纸张网格、桌面杂物背景、多色温光照与**人手/手机/笔杆投射阴影**、透视旋转、镜头畸变、景深散焦、纸背透字、JPEG 压缩；
   - **平板/数位屏场景**：平板边框、类纸膜质感、深色/护眼底纸、笔记 App 工具栏 UI（标为干扰背景）、屏幕反光眩光、拍屏摩尔纹与直接截屏混合；
   - **亚像素零漂移 GT 投影**：在 Blender 中经 3D 纸面 UV 插值与精确相机投影 `world_to_camera_view` 将每条轨迹点映射回最终像素坐标，同步按局部透视雅可比缩放笔宽，并自动剔除遮挡/出画点。
4. **无标注真图自监督精雕**：收集真实手机拍试卷/平板笔记，利用可微胶囊笔刷做循环重构（Dice + 冻结强 OCR 一致性）与高置信伪标签回流。

---

## 六、训练策略、损失函数与核心超参定稿

### 6.1 保护开源 OCR 预训练权重的 3 阶段解冻策略（关键！）
直接端到端全量猛训会冲毁开源 VLM 珍贵的 OCR 读先验，必须严格按 3 阶段推进：
1. **Phase A（冻结 VLM 主干，热身外挂模块）**：冻结原 OCR-VLM 权重，仅训练扩充的视觉输入通道、`Box Head`、`Ink Gate`、`BoxEnc`、新加的 15 个图形 Token Embedding 及 **3D Flow Matching Head**（使用单字/单行/单原语混合语料），直到锚框 GIoU > 0.85 且 3D $z$ 轴切笔准确率 > 95%；
2. **Phase B（LoRA / 联合微调全元素行与配图）**：对 VLM 开启 LoRA（或低学习率全量微调），接入全量 `Auto-Draw + Blender 3D` 混排文本行、2D 公式、批改符号与带 `drawn_mask` 销项的配图数据，同步训练 Stage 1 软解耦/版面网络；
3. **Phase C（整页端到端抗噪 + 真图自监督）**：用 Stage 1 实际预测框/Mask 替代 GT 喂给 Stage 2 做鲁棒性对齐，开启可微渲染 Loss 与真实无标注文档自监督微调。

### 6.2 联合损失函数

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM\_CE}} + \lambda_{\text{gate}} \mathcal{L}_{\text{BCE}}^{\text{gate}} + \lambda_{\text{box}} (\mathcal{L}_{\text{L1}}^{\text{box}} + \mathcal{L}_{\text{GIoU}}^{\text{box}}) + \lambda_{\text{fm}} \mathcal{L}_{\text{FM}} + \lambda_{\text{render}} \mathcal{L}_{\text{render}}$$

其中 Flow Matching 损失采用 **有效段掩码 + 维度加权 Rectified Flow MSE**（$t \sim \text{LogitNormal}(0, 1)$，$X_t = (1-t)X_0 + tX_1$）：
$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, X_0}\Big[\, \big\|\, \mathbf{m}_{\text{alive}} \odot \mathbf{w}_{\text{dim}} \odot \big(v_\theta(X_t, t, h_j, b_j, F_{\text{sample}}) - (X_1 - X_0)\big) \,\big\|_2^2 \,\Big]$$
- 推荐维度权重 $\mathbf{w}_{\text{dim}}$：`[x: 2.0, y: 2.0, z: 1.5, dt: 0.5, alive: 1.5]`；
- 尾部无效段掩码 $\mathbf{m}_{\text{alive}}$：对 `alive = -1` 的填充点，仅将 $(x, y)$ 权重降至 `0.05`（保留 `z` 与 `alive` 正常权重以稳定截断边界）。

### 6.3 工程默认超参速查表

| 配置项 | 定稿默认值 | 说明 |
| --- | --- | --- |
| 局部 ROI 归一化高度 | 文本行 `96 px` / 公式 `160 px` / 配图 `256 px` | 动态宽度上限 `768 px`，保小字细节 |
| 高清 `grid_sample` 特征步长 | `stride = 4`（局部图内） | 严禁 8× 有损压缩糊掉复杂汉字 |
| 单元素 3D 笔尖序列长度 $M$ | `160`（5 维：`x, y, z, dt, alive`） | 曲率自适应采样，覆盖 1–18 笔汉字与常见原语 |
| 笔间空中飞行插入点数 | `2–4 点`（$z$ 光滑沉至 `-0.8`） | 消除坐标瞬移与 `0.48` 切笔模糊 |
| 落笔 / 牵丝 / 提笔判定阈值 | 落笔 `z > +0.05`，牵丝 `[-0.05, +0.05]`，提笔 `< -0.05` | 推理切笔 100% 干净确定 |
| Flow Matching Head 规模 | 6 层 1D-DiT（`dim=512`, `heads=8`, ~50M） | 推理 **6 步欧拉积分**（单字 < 1ms） |
| 整页推理目标延迟（800 字+图表） | **0.8 ~ 1.5 秒 / 页**（单卡 L40S / 4090） | 全页行/元素 Batch 并行 |

---

## 七、4 维量化评测指标与分阶段落地路线

### 7.1 评测面板（必须 4 维联合达标）
1. **像素与几何对齐**：重绘 vs 目标层墨迹 **Pixel IoU ≥ 0.88**（Stage 3 精修后 **≥ 0.92**），双向 **Marginal Chamfer ≤ 1.0 px**；
2. **笔顺、提笔与运动学**：逐字 **Stroke Count Acc**（验证 $z$ 轴提笔切分精度）、笔画匈牙利匹配 **Stroke F1 ≥ 0.90**、印刷笔顺 **Kendall's $\tau \ge 0.97$**、人工盲评“自然书写率” **≥ 85%**；
3. **语义可读性与结构保真**：轨迹重绘白底后第三方 OCR 退化 **印刷 $\Delta\text{CER} \le 0.5\%$ / 手写 $\Delta\text{CER} \le 2.0\%$**；配图与表格拓扑完整率 ≥ 90%；
4. **整页工程性能**：单页 A4 端到端推理 **≤ 1.5s**，重复字错位率 < 0.2%。

### 7.2 分阶段实施计划
- **Phase 0（2–3 周，基建 + 1 周 PoC 验证）**：
  - [ ] 实现 `scripts/compile_printed_strokes.py` 编译 20+ 套商用合规开源印刷字体轨迹库；
  - [ ] 扩展 `auto-draw` 导出 3D 连续笔尖张量（`160 × 5`）、4 通道独立 Alpha 与单字对齐标注；
  - [ ] 搭建 Blender 3D 实拍/平板自动化渲染与亚像素相机投影脚本；
  - [ ] **1 周单行 PoC**：基于 `PaddleOCR-VL` 或 `Qwen2.5-VL-3B` 挂接 `Box Head + 1D-DiT Flow Matching + grid_sample`，在 5 万条“印刷+手写混排+Blender 光影”单行上快速验证核心假设（含 `"的的的的"` 压力测试）。
- **Phase 1（4–6 周，V1 全页系统上线）**：
  - [ ] 训练 Stage 1 全页版面检测 + 4 通道非互斥软解耦；
  - [ ] 完成 Stage 2 全量文字 + 2D 公式 + 21 类批改符号统一训练，配印刷表格结构化贝塞尔通道；
  - [ ] 接入 `Auto-Draw Studio` 后端 `POST /api/derender` 与前端 `TrajectoryPlayerCanvas.tsx` 实现整页一键动画回放与叠图质检。
- **Phase 2（2–3 个月，V2 全元素旗舰与生产加速）**：
  - [ ] 补齐程序化几何/函数/电路/化学配图 + 联机简笔画数据，跑通 `drawn_mask` 销项闭环；
  - [ ] 接入真实无标注试卷/平板截图跑通可微渲染自监督微调；
  - [ ] 将 Stage 3 精修蒸馏为单步前馈网络，结合 Flow Matching 4 步蒸馏与 KV-Cache 压榨整页延迟至 1 秒级。

---

## 八、商用合规与工程红线清单

1. **开源数据商用合规**：`assets/holograph/` 遵循 **CC BY-NC-SA 4.0（非商）**，学术集 `CASIA-OLHWDB` 仅限研究；商用模型训练须严格使用 **SIL OFL / Apache-2.0 开源印刷字体编译库 + 合规授权/自采手写轨迹 + 程序化 SVG 配图 + Blender 3D 渲染 + 合规真图自监督**。
2. **禁止跳过 BPE 单字展开**：微调开源中文 OCR-VLM 时务必对中文按单字 Token ID 切分，严防多字合词撑爆单字 160 点预算。
3. **禁止跳过 Phase A 冻结热身**：必须先冻结 VLM 主干把 `Box Head` 和 `Flow Matching Head` 训稳，再解冻联合微调，否则早期随机梯度会破坏预训练 OCR 读能力。
4. **3D $z$ 轴平滑空中飞行不可省**：GT 构造时笔间必须插入 2–4 个平滑空中飞行点使 $z$ 下沉至 `-0.8`，绝不做零间隔硬跳变。
