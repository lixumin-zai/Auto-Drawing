"""Zero-API-cost built-in realistic demos for all 3 Auto-Draw modes (Image Annotate, Text/Formula, Query Synth)."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from engine.compositor import generate_paper_image
from engine.ir import CompositorConfig, DrawDocument, DrawLayer, QuerySpec


def _load_printed_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def create_synthetic_exam_sheet(width: int = 1000, height: int = 1350) -> Image.Image:
    """Create a clean printed math quiz sheet with blank underlines, choice brackets, and a geometry figure."""
    img = generate_paper_image(width, height, preset="warm_paper", seed=101)
    draw = ImageDraw.Draw(img)
    f_title = _load_printed_font(30)
    f_sec = _load_printed_font(22)
    f_body = _load_printed_font(21)
    f_small = _load_printed_font(18)

    ink = (34, 38, 46)
    draw.text((285, 48), "八年级数学随堂小测（几何与方程）", fill=ink, font=f_title)
    draw.line([(65, 98), (935, 98)], fill=(90, 96, 110), width=2)

    # Q1: Fill in the blanks with crisp underlines
    draw.text((70, 128), "一、填空题", fill=ink, font=f_sec)
    draw.text((70, 175), "1. 解一元一次方程 2x - 5 = 1，得 x = ", fill=ink, font=f_body)
    draw.line([(455, 206), (595, 206)], fill=ink, width=2)
    draw.text((605, 175), "；计算 1/2 + 1/3 = ", fill=ink, font=f_body)
    draw.line([(790, 206), (920, 206)], fill=ink, width=2)

    # Q2: Multiple choice with parentheses and options A/B/C/D
    draw.text((70, 255), "二、选择题", fill=ink, font=f_sec)
    draw.text((70, 302), "2. 下列各组数中，能作为直角三角形三边长的是（          ）", fill=ink, font=f_body)
    draw.text((95, 355), "A. 2, 3, 4          B. 3, 4, 5          C. 4, 5, 6          D. 5, 6, 7", fill=ink, font=f_body)

    # Q3: Geometry proof with printed right triangle ABC on the right side
    draw.text((70, 445), "三、几何解答题", fill=ink, font=f_sec)
    draw.text((70, 492), "3. 如图，在 Rt△ABC 中，∠C = 90°，AC = 6，BC = 8，", fill=ink, font=f_body)
    draw.text((95, 528), "过点 C 作斜边 AB 的高 CD，求 AB 及高 CD 的长度。", fill=ink, font=f_body)

    # Printed triangle ABC on right side (x: 610..910, y: 490..735)
    pt_a = (630, 715)
    pt_c = (690, 525)
    pt_b = (905, 715)
    draw.polygon([pt_a, pt_c, pt_b], outline=ink, width=2)
    draw.text((612, 718), "A", fill=ink, font=f_small)
    draw.text((682, 498), "C", fill=ink, font=f_small)
    draw.text((912, 718), "B", fill=ink, font=f_small)
    draw.text((634, 608), "6", fill=ink, font=f_small)
    draw.text((806, 598), "8", fill=ink, font=f_small)

    # Answer space guide under Q3
    draw.text((70, 595), "解：", fill=ink, font=f_body)

    # Q4: Diagram box at bottom
    draw.line([(65, 965), (935, 965)], fill=(190, 194, 200), width=1)
    draw.text((70, 990), "4. 画出物体沿斜面下滑时的受力分析简图（标出重力 G 与支持力 N）：", fill=ink, font=f_body)
    # Printed ramp & block
    draw.polygon([(140, 1265), (500, 1265), (140, 1085)], outline=ink, width=2)
    # Block resting on incline
    draw.polygon([(275, 1152), (332, 1180), (354, 1136), (297, 1108)], outline=ink, width=2)
    return img


def build_demo_scenario(
    demo_id: str,
    complexity: str = "standard",
) -> tuple[DrawDocument, Image.Image | None]:
    """Return `(DrawDocument, base_image_or_None)` for built-in demos with adjustable layout complexity:
    - `complexity`: `simple` (tidy minimal) | `standard` (natural realistic) | `rich` (complex: corrections, margin notes, wavy underlines, curved arrows, photo lighting)
    """
    comp = (complexity or "standard").strip().lower()
    if comp not in ("simple", "standard", "rich"):
        comp = "standard"
    messy_val = {"simple": 0.45, "standard": 1.15, "rich": 1.45}[comp]
    photo_look = "photo" if comp == "rich" else "clean"

    if demo_id == "text_formula_note":
        layers = [
            DrawLayer(
                layer_id="title_line",
                kind="text",
                label="手写笔记标题",
                semantic_role="text_body",
                bbox_norm=[135, 62, 890, 118],
                text="二次方程与物理学笔记 Notes 2026",
                font_size_px=44,
                pen_preset="fountain_black",
                writer_profile="student_neat",
            ),
            DrawLayer(
                layer_id="hl_title",
                kind="primitive",
                primitive="highlighter",
                label="标题荧光笔高亮",
                semantic_role="highlight",
                points_norm=[[135, 97], [600, 97]],
                pen_preset="highlighter_yellow",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="body_math",
                kind="text",
                label="正文手写公式与步骤",
                semantic_role="text_body",
                bbox_norm=[132, 162, 915, 560],
                text=(
                    "1. 一元二次方程 ax^2 + bx + c = 0 (a ≠ 0) 求根公式：\n"
                    "   x = \\frac{-b ± \\sqrt{b^2 - 4ac}}{2a}\n"
                    "2. 勾股定理：在 Rt△ABC 中，∠C = 90°，则 a^2 + b^2 = c^2。\n"
                    "3. 化学反应示例：2H_2 + O_2 → 2H_2O，释放热量！"
                ),
                font_size_px=35,
                line_spacing=1.60,
                pen_preset="gel_blue",
            ),
            DrawLayer(
                layer_id="red_star",
                kind="primitive",
                primitive="star",
                label="红笔星标重点",
                semantic_role="grading_mark",
                bbox_norm=[68, 225, 118, 268],
                pen_preset="gel_red",
                writer_profile="teacher_red",
            ),
        ]
        if comp in ("standard", "rich"):
            layers.extend([
                DrawLayer(
                    layer_id="svg_diagram",
                    kind="svg",
                    label="手绘流程图 SVG",
                    semantic_role="annotation",
                    bbox_norm=[145, 585, 868, 800],
                    svg=(
                        '<svg viewBox="0 0 600 200">'
                        '<rect x="15" y="55" width="150" height="80"/>'
                        '<line x1="170" y1="95" x2="235" y2="95"/>'
                        '<polyline points="222,82 238,95 222,108"/>'
                        '<circle cx="310" cy="95" r="55"/>'
                        '<line x1="370" y1="95" x2="435" y2="95"/>'
                        '<polyline points="422,82 438,95 422,108"/>'
                        '<polygon points="450,55 585,55 565,135 430,135"/>'
                        '</svg>'
                    ),
                    pen_preset="gel_black",
                    writer_profile="pencil_sketch",
                ),
                DrawLayer(
                    layer_id="diagram_label_1",
                    kind="text",
                    label="流程图节点1文字",
                    semantic_role="annotation",
                    bbox_norm=[178, 658, 340, 718],
                    text="输入文本",
                    font_size_px=26,
                    align="center",
                    pen_preset="gel_black",
                    writer_profile="student_neat",
                    wrap=False,
                ),
                DrawLayer(
                    layer_id="diagram_label_2",
                    kind="text",
                    label="流程图节点2文字",
                    semantic_role="annotation",
                    bbox_norm=[455, 658, 595, 718],
                    text="笔画扰动",
                    font_size_px=25,
                    align="center",
                    pen_preset="gel_black",
                    writer_profile="student_neat",
                    wrap=False,
                ),
                DrawLayer(
                    layer_id="diagram_label_3",
                    kind="text",
                    label="流程图节点3文字",
                    semantic_role="annotation",
                    bbox_norm=[685, 658, 845, 718],
                    text="轨迹与Mask",
                    font_size_px=24,
                    align="center",
                    pen_preset="gel_black",
                    writer_profile="student_neat",
                    wrap=False,
                ),
                DrawLayer(
                    layer_id="red_comment",
                    kind="text",
                    label="红笔批注",
                    semantic_role="grading_mark",
                    bbox_norm=[500, 845, 920, 935],
                    text="重点掌握！Good job!",
                    font_size_px=38,
                    pen_preset="gel_red",
                    writer_profile="teacher_red",
                    rotation_deg=-5.5,
                ),
            ])
        if comp == "rich":
            layers.extend([
                DrawLayer(
                    layer_id="wavy_key",
                    kind="primitive",
                    primitive="wavy_line",
                    label="关键词波浪下划线",
                    semantic_role="annotation",
                    points_norm=[[655, 454], [812, 450]],
                    pen_preset="gel_red",
                    allow_overlap_printed=True,
                ),
                DrawLayer(
                    layer_id="margin_arrow",
                    kind="primitive",
                    primitive="curved_arrow",
                    label="判别式箭头侧注",
                    semantic_role="annotation",
                    points_norm=[[518, 315], [472, 294], [422, 305]],
                    pen_preset="gel_red",
                    allow_overlap_printed=True,
                ),
                DrawLayer(
                    layer_id="margin_note",
                    kind="text",
                    label="红笔侧边批注",
                    semantic_role="annotation",
                    bbox_norm=[525, 282, 900, 358],
                    text="注意 Δ = b^2 - 4ac ≥ 0\n才有实数根！",
                    font_size_px=25,
                    pen_preset="gel_red",
                    writer_profile="teacher_red",
                    rotation_deg=-2.5,
                ),
                DrawLayer(
                    layer_id="scratch_wrong",
                    kind="text",
                    label="写错草稿字",
                    semantic_role="correction",
                    bbox_norm=[160, 852, 265, 905],
                    text="吸热",
                    font_size_px=29,
                    pen_preset="gel_blue",
                ),
                DrawLayer(
                    layer_id="scratch_crossout",
                    kind="primitive",
                    primitive="scribble",
                    label="写错涂改划掉",
                    semantic_role="correction",
                    bbox_norm=[158, 862, 245, 898],
                    pen_preset="gel_blue",
                    allow_overlap_printed=True,
                ),
                DrawLayer(
                    layer_id="scratch_fix",
                    kind="text",
                    label="划掉后改写",
                    semantic_role="handwritten_answer",
                    bbox_norm=[252, 855, 460, 912],
                    text="→ 放热反应",
                    font_size_px=28,
                    pen_preset="gel_blue",
                    rotation_deg=2.0,
                ),
            ])
        doc = DrawDocument(
            document_id=f"demo_text_formula_{comp}",
            mode="text-to-handwriting",
            title=f"Mode B · 中文+英文+轻量化公式手写笔记 ({comp})",
            width=1050,
            height=1360,
            paper_preset="lined_paper",
            paper_params={"line_spacing_px": 56, "top_margin_px": 146},
            writer_profile="student_fast",
            writer_overrides={"layout_messiness": messy_val},
            compositor_config=CompositorConfig(photo_look=photo_look),  # type: ignore[arg-type]
            seed=2026,
            instruction="输入中英数与轻量化数学公式，生成真实手写笔迹图、精确 Mask 与全笔画轨迹",
            layers=layers,
        )
        return doc, None

    if demo_id == "query_synth_dataset":
        exam_img = create_synthetic_exam_sheet()
        layers = [
            DrawLayer(
                layer_id="ans_q1_a",
                kind="text",
                label="第1题第一空手写答案",
                semantic_role="handwritten_answer",
                bind_target="bind_q1",
                query_refs=["q1", "q5"],
                bbox_norm=[475, 120, 580, 152],
                text="3",
                font_size_px=34,
                align="center",
                pen_preset="gel_blue",
            ),
            DrawLayer(
                layer_id="ans_q1_b",
                kind="text",
                label="第1题第二空手写分数",
                semantic_role="handwritten_answer",
                bind_target="bind_q1",
                query_refs=["q2", "q5"],
                bbox_norm=[805, 108, 905, 156],
                text="\\frac{5}{6}",
                font_size_px=30,
                align="center",
                pen_preset="gel_blue",
            ),
            DrawLayer(
                layer_id="circle_opt_b",
                kind="primitive",
                primitive="ellipse",
                label="用红笔圈出的选项B",
                semantic_role="annotation",
                bind_target="bind_q2",
                query_refs=["q3"],
                bbox_norm=[218, 256, 362, 290],
                pen_preset="gel_red",
                writer_profile="teacher_red",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="aux_cd",
                kind="primitive",
                primitive="dashed_line",
                label="手写几何辅助虚线CD",
                semantic_role="auxiliary_line",
                bind_target="bind_q3",
                query_refs=["q4"],
                points_norm=[[690, 389], [690, 529]],
                primitive_params={"dash_px": 10, "gap_px": 7, "ruler": True},
                pen_preset="pencil_2b",
                writer_profile="pencil_sketch",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="aux_label_d",
                kind="text",
                label="手写字母D",
                semantic_role="auxiliary_line",
                bind_target="bind_q3",
                query_refs=["q4"],
                bbox_norm=[682, 534, 718, 560],
                text="D",
                font_size_px=24,
                pen_preset="pencil_2b",
            ),
        ]
        queries = [
            QuerySpec(query_id="q1", query_type="text", query='手写文本"3"', target_layer_ids=["ans_q1_a"], expected_geometry="region"),
            QuerySpec(query_id="q2", query_type="text", query='手写分数"5/6"', target_layer_ids=["ans_q1_b"], expected_geometry="region"),
            QuerySpec(query_id="q3", query_type="state", query="用红笔圈出的选项B", target_layer_ids=["circle_opt_b"], expected_geometry="region"),
            QuerySpec(query_id="q4", query_type="line", query="三角形ABC中的手写辅助虚线CD", target_layer_ids=["aux_cd", "aux_label_d"], expected_geometry="line"),
            QuerySpec(query_id="q5", query_type="basic_category", query="第一题的蓝色手写填空答案", target_layer_ids=["ans_q1_a", "ans_q1_b"], expected_geometry="region"),
            QuerySpec(query_id="q6", query_type="no_target", query="用绿色荧光笔涂抹的文字", target_layer_ids=[], expected_geometry="none"),
        ]
        if comp == "rich":
            layers.extend([
                DrawLayer(
                    layer_id="q3_wavy",
                    kind="primitive",
                    primitive="wavy_line",
                    label="题干关键条件波浪线",
                    semantic_role="annotation",
                    query_refs=["q7"],
                    points_norm=[[270, 387], [585, 387]],
                    pen_preset="gel_red",
                    allow_overlap_printed=True,
                ),
                DrawLayer(
                    layer_id="wrong_12",
                    kind="text",
                    label="写错数字12",
                    semantic_role="correction",
                    query_refs=["q8"],
                    bbox_norm=[160, 465, 240, 505],
                    text="12",
                    font_size_px=30,
                    pen_preset="gel_blue",
                ),
                DrawLayer(
                    layer_id="crossout_12",
                    kind="primitive",
                    primitive="scribble",
                    label="涂改划掉12",
                    semantic_role="correction",
                    query_refs=["q8"],
                    bbox_norm=[162, 472, 222, 502],
                    pen_preset="gel_blue",
                    allow_overlap_printed=True,
                ),
            ])
            queries.extend([
                QuerySpec(query_id="q7", query_type="line", query="第3题题干下方的红色波浪线", target_layer_ids=["q3_wavy"], expected_geometry="line"),
                QuerySpec(query_id="q8", query_type="state", query="被涂改划掉的手写数字12", target_layer_ids=["wrong_12", "crossout_12"], expected_geometry="region"),
            ])
        doc = DrawDocument(
            document_id=f"demo_query_synth_{comp}",
            mode="query-synth",
            title=f"Mode C · Query 驱动指代分割与轨迹数据合成 ({comp})",
            width=exam_img.width,
            height=exam_img.height,
            writer_profile="student_neat",
            writer_overrides={"layout_messiness": messy_val},
            compositor_config=CompositorConfig(photo_look=photo_look),  # type: ignore[arg-type]
            seed=77,
            instruction="按 10 类指代 Query 需求在试卷底图上精确合成手写数据、Mask 与完整轨迹真值",
            layers=layers,
            queries=queries,
        )
        return doc, exam_img

    # Default: Mode A `exam_answer_and_grade`
    exam_img = create_synthetic_exam_sheet()
    layers = [
        DrawLayer(
            layer_id="q1_blank1",
            kind="text",
            label="第1题空1答案",
            semantic_role="handwritten_answer",
            bind_target="bind_q1",
            bbox_norm=[472, 120, 578, 154],
            text="3",
            font_size_px=34,
            align="center",
            pen_preset="gel_blue",
        ),
        DrawLayer(
            layer_id="q1_blank2",
            kind="text",
            label="第1题空2分数",
            semantic_role="handwritten_answer",
            bind_target="bind_q1",
            bbox_norm=[802, 108, 908, 155],
            text="\\frac{5}{6}",
            font_size_px=29,
            align="center",
            pen_preset="gel_blue",
        ),
        DrawLayer(
            layer_id="q2_choice",
            kind="text",
            label="第2题括号选项",
            semantic_role="handwritten_answer",
            bind_target="bind_q2",
            bbox_norm=[512, 217, 578, 249],
            text="B",
            font_size_px=34,
            align="center",
            pen_preset="gel_blue",
        ),
        DrawLayer(
            layer_id="q2_circle_b",
            kind="primitive",
            primitive="ellipse",
            label="圈选选项B",
            semantic_role="annotation",
            bind_target="bind_q2",
            bbox_norm=[218, 256, 362, 290],
            pen_preset="gel_blue",
            allow_overlap_printed=True,
        ),
        DrawLayer(
            layer_id="q3_aux_cd",
            kind="primitive",
            primitive="dashed_line",
            label="辅助线CD",
            semantic_role="auxiliary_line",
            bind_target="bind_q3",
            points_norm=[[690, 389], [690, 529]],
            primitive_params={"dash_px": 10, "gap_px": 6, "ruler": True},
            pen_preset="pencil_2b",
            writer_profile="pencil_sketch",
            allow_overlap_printed=True,
        ),
        DrawLayer(
            layer_id="q3_right_angle",
            kind="primitive",
            primitive="right_angle",
            label="垂足直角符号",
            semantic_role="auxiliary_line",
            bind_target="bind_q3",
            points_norm=[[690, 529], [690, 480], [740, 529]],
            primitive_params={"size_px": 13},
            pen_preset="pencil_2b",
            writer_profile="pencil_sketch",
            allow_overlap_printed=True,
        ),
        DrawLayer(
            layer_id="q3_label_d",
            kind="text",
            label="垂足标号D",
            semantic_role="auxiliary_line",
            bind_target="bind_q3",
            bbox_norm=[682, 534, 718, 560],
            text="D",
            font_size_px=24,
            pen_preset="pencil_2b",
        ),
        DrawLayer(
            layer_id="q3_proof",
            kind="text",
            label="第3题手写证明步骤",
            semantic_role="handwritten_answer",
            bind_target="bind_q3",
            bbox_norm=[112, 442, 622, 695],
            text=(
                "∵ ∠C = 90°，AC = 6，BC = 8\n"
                "∴ AB = \\sqrt{6^2 + 8^2} = 10\n"
                "由面积相等得：\\frac{1}{2} AC × BC = \\frac{1}{2} AB × CD\n"
                "∴ CD = \\frac{6 × 8}{10} = 4.8"
            ),
            font_size_px=27,
            line_spacing=1.68,
            pen_preset="gel_blue",
        ),
    ]
    if comp in ("standard", "rich"):
        layers.extend([
            DrawLayer(
                layer_id="q4_force_g",
                kind="primitive",
                primitive="arrow",
                label="重力矢量G",
                semantic_role="auxiliary_line",
                bind_target="bind_q4",
                points_norm=[[315, 848], [315, 938]],
                pen_preset="gel_black",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="q4_label_g",
                kind="text",
                label="重力符号G",
                semantic_role="handwritten_answer",
                bind_target="bind_q4",
                bbox_norm=[326, 912, 368, 945],
                text="G",
                font_size_px=28,
                pen_preset="gel_black",
            ),
            DrawLayer(
                layer_id="q4_force_n",
                kind="primitive",
                primitive="arrow",
                label="支持力矢量N",
                semantic_role="auxiliary_line",
                bind_target="bind_q4",
                points_norm=[[315, 848], [358, 775]],
                pen_preset="gel_black",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="q4_label_n",
                kind="text",
                label="支持力符号N",
                semantic_role="handwritten_answer",
                bind_target="bind_q4",
                bbox_norm=[362, 760, 405, 792],
                text="N",
                font_size_px=28,
                pen_preset="gel_black",
            ),
            DrawLayer(
                layer_id="grade_q1",
                kind="primitive",
                primitive="checkmark",
                label="第1题红笔打勾",
                semantic_role="grading_mark",
                bbox_norm=[915, 114, 976, 160],
                pen_preset="gel_red",
                writer_profile="teacher_red",
                rotation_deg=-6.0,
                allow_overlap_printed=True,
                seed_offset=3,
            ),
            DrawLayer(
                layer_id="grade_q2",
                kind="primitive",
                primitive="checkmark",
                label="第2题红笔打勾",
                semantic_role="grading_mark",
                bbox_norm=[655, 206, 745, 266],
                pen_preset="gel_red",
                writer_profile="teacher_red",
                rotation_deg=5.0,
                allow_overlap_printed=True,
                seed_offset=17,
            ),
            DrawLayer(
                layer_id="grade_q3",
                kind="primitive",
                primitive="checkmark",
                label="第3题大勾",
                semantic_role="grading_mark",
                bbox_norm=[535, 580, 675, 682],
                pen_preset="gel_red",
                writer_profile="teacher_red",
                rotation_deg=-4.0,
                allow_overlap_printed=True,
                seed_offset=29,
            ),
            DrawLayer(
                layer_id="grade_score",
                kind="text",
                label="红笔总分",
                semantic_role="grading_mark",
                bbox_norm=[815, 22, 955, 86],
                text="100",
                font_size_px=56,
                pen_preset="gel_red",
                writer_profile="hand_neat_slant",
                rotation_deg=-7.0,
                seed_offset=11,
            ),
            DrawLayer(
                layer_id="grade_underline",
                kind="primitive",
                primitive="double_underline",
                label="总分双下划线",
                semantic_role="grading_mark",
                bbox_norm=[815, 72, 945, 92],
                pen_preset="gel_red",
                writer_profile="teacher_red",
                allow_overlap_printed=True,
            ),
        ])
    if comp == "rich":
        layers.extend([
            # Highlighted / wavy underlined question conditions
            DrawLayer(
                layer_id="q3_cond_wavy",
                kind="primitive",
                primitive="wavy_line",
                label="勾画题干条件",
                semantic_role="annotation",
                points_norm=[[265, 386], [585, 386]],
                pen_preset="gel_blue",
                allow_overlap_printed=True,
            ),
            # Student rough scratch work on the right margin!
            DrawLayer(
                layer_id="q3_scratch",
                kind="text",
                label="右侧空白草稿演算",
                semantic_role="freehand_note",
                bbox_norm=[680, 588, 955, 692],
                text="草稿：6^2+8^2=36+64=100\n48 ÷ 10 = 4.8",
                font_size_px=22,
                pen_preset="pencil_2b",
                writer_profile="student_messy",
                rotation_deg=-3.5,
            ),
            # Crossed-out mistake + rewrite under Q1/Q4!
            DrawLayer(
                layer_id="q4_wrong_f",
                kind="text",
                label="写错摩擦力草稿",
                semantic_role="correction",
                bbox_norm=[575, 835, 650, 878],
                text="F_拉",
                font_size_px=26,
                pen_preset="gel_black",
            ),
            DrawLayer(
                layer_id="q4_crossout",
                kind="primitive",
                primitive="scribble",
                label="涂改划掉",
                semantic_role="correction",
                bbox_norm=[572, 842, 638, 875],
                pen_preset="gel_black",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="q4_note_side",
                kind="text",
                label="右侧受力说明",
                semantic_role="handwritten_answer",
                bbox_norm=[645, 832, 935, 925],
                text="重力 G 竖直向下\n支持力 N 垂直斜面向上",
                font_size_px=25,
                pen_preset="gel_blue",
                rotation_deg=1.8,
            ),
            DrawLayer(
                layer_id="grade_brace",
                kind="primitive",
                primitive="brace",
                label="教师红笔括注",
                semantic_role="grading_mark",
                bbox_norm=[78, 462, 108, 622],
                primitive_params={"side": "left"},
                pen_preset="gel_red",
                writer_profile="teacher_red",
                allow_overlap_printed=True,
            ),
            DrawLayer(
                layer_id="grade_praise",
                kind="text",
                label="教师红笔评语",
                semantic_role="grading_mark",
                bbox_norm=[700, 770, 935, 822],
                text="思路清晰！",
                font_size_px=32,
                pen_preset="gel_red",
                writer_profile="teacher_red",
                rotation_deg=-6.5,
            ),
        ])
    doc = DrawDocument(
        document_id=f"demo_exam_full_{comp}",
        mode="image-annotate",
        title=f"Mode A · 试卷自动作答 + 辅助线作图 + 红笔批改 ({comp})",
        width=exam_img.width,
        height=exam_img.height,
        writer_profile="student_fast",
        writer_overrides={"layout_messiness": messy_val},
        compositor_config=CompositorConfig(
            enable_illumination=True,
            enable_psf_match=True,
            enable_paper_grain=True,
            photo_look=photo_look,  # type: ignore[arg-type]
        ),
        seed=42,
        instruction="完成整张随堂小测的作答（填空、选择、几何证明与辅助线、受力分析箭头），并用红笔模拟教师批改打勾打分",
        layers=layers,
    )
    return doc, exam_img
