"""Balanced Chinese/English/Math/Exam & repeated-character text corpus for Img2Draw V3 training & evaluation.

Ensures high-frequency, balanced coverage of EVERY character in the vocabulary across BOTH
printed and handwritten modalities, including dense 14-22 char full-page exam lines and repeated-char stress tests.
"""
from __future__ import annotations

import random

# Realistic printed question prefixes + handwritten answer fragments (exam/worksheet domain)
MIXED_TEMPLATES: list[tuple[str, str]] = [
    ("1.解方程2x-5=1，得", "x=3"),
    ("2.计算3+4×2=", "11"),
    ("3.已知a=2，b=5，求a+b=", "7"),
    ("4.若x+6=10，则", "x=4"),
    ("5.三角形内角和等于", "180°"),
    ("6.勾股定理：a²+b²=", "c²"),
    ("7.一次函数y=2x+1，当x=3时y=", "7"),
    ("8.化简：3x+2x-x=", "4x"),
    ("9.圆的周长公式C=", "2πr"),
    ("10.解得答案：", "x=6"),
    ("姓名：", "李明"),
    ("班级：", "八年三班"),
    ("日期：", "2026年12月"),
    ("填空：直角等于", "90°"),
    ("填空：5的平方是", "25"),
    ("判断：两点确定一条直线", "对"),
    ("选择：能组成直角三角形的是", "B"),
    ("答案：由题意得", "x=5"),
    ("解：移项得2x=", "8"),
    ("所以最终结果是", "12"),
    ("因为AB=AC，所以", "∠B=∠C"),
    ("已知AC=6，BC=8，求AB=", "10"),
    ("物理公式：F=", "ma"),
    ("速度公式：v=", "s/t"),
    ("欧姆定律：I=", "U/R"),
    ("化学式：水分子是", "H2O"),
    ("英语翻译：苹果", "apple"),
    ("英语翻译：书本", "book"),
    ("单词拼写：学习", "study"),
    ("总分：", "98分"),
    ("评语：", "书写工整"),
    ("订正：", "x=2"),
    ("数学随堂练习（印刷+手写混合）", ""),
    ("3.写出重复字测试：", "我的家的门是木的"),
    ("3.写出重复字测试：", "的的的的的"),
    ("2.解方程 2x+3=15，得 x=", "6"),
    ("解：移项得2x=12，所以x=", "6"),
]

# Pure printed or pure handwritten single-line sentences (general Chinese + math + English)
GENERAL_LINES: list[str] = [
    "我的家的门是木的",
    "今天天气真好，我们去学校学习",
    "数学是一门有趣的科学",
    "解：由题意可得x=3，y=5",
    "因为AD垂直BC，所以三角形面积为12",
    "一、填空题（每题5分，共20分）",
    "二、选择题（请将答案填在括号内）",
    "三、计算与解答题",
    "1.计算下列各式的值：25+37=62",
    "2.解一元一次方程：3x-7=8",
    "3.如图，在三角形ABC中，AB=6",
    "4.求函数y=3x-2在x=4时的值",
    "已知点A(1,2)和点B(4,6)",
    "长方形的周长等于长加宽的两倍",
    "正方形四条边都相等，四个角都是直角",
    "速度等于路程除以时间，v=s/t",
    "力是物体对物体的作用，单位是牛顿",
    "水在标准大气压下的沸点是100度",
    "认真审题，仔细计算，规范书写",
    "重点知识回顾与错题整理笔记",
    "第一步：去分母，得2x+4=10",
    "第二步：移项合并同类项，得2x=6",
    "第三步：系数化为1，得x=3",
    "答：甲乙两地相距120千米。",
    "Hello World 2026",
    "Math Notes: x+y=10",
    "Auto Draw Studio",
    "y=kx+b (k≠0)",
    "a+b=c, c-a=b",
    "2x+3y=12",
    "3.14×2=6.28",
    "A.3  B.4  C.5  D.6",
    "一二三四五六七八九十",
    "天地玄黄宇宙洪荒",
    "春眠不觉晓，处处闻啼鸟",
    "床前明月光，疑是地上霜",
    "白日依山尽，黄河入海流",
    "学而时习之，不亦说乎",
    "三人行，必有我师焉",
    "温故而知新，可以为师矣",
]

# Repeated-character stress tests to train the Spatial Finger (BoxEnc) thoroughly!
REPEATED_STRESS_LINES: list[str] = [
    "的的的的的",
    "我的你的他的的",
    "人人人人人",
    "一一一一一",
    "111111",
    "000000",
    "888888",
    "333555",
    "222333",
    "aaaaaa",
    "哈哈哈哈哈",
    "木木林森木",
    "天天向上天天学",
    "好好学习好好练",
    "x+x+x=3x",
    "1+1+1+1=4",
    "的的是我的家",
    "小小的小明",
]

# Core CJK pool + automatically union EVERY CJK character appearing in templates/general/stress/pages
COMMON_CJK_POOL = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严"
)
DIGITS_OPS = "0123456789+-=×÷().,:;/?°²π∠≠，。：；（）、"
LATIN_POOL = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
NAMES_POOL = ["李明", "王芳", "张伟", "陈晓", "刘洋", "周婷", "赵强", "孙悦"]


def _build_full_vocab_pools() -> tuple[str, str]:
    """Collect deduplicated exam/template CJK pool + full CJK pool so NO template char is ever rare!"""
    exam_chars: set[str] = set()
    for p, h in MIXED_TEMPLATES:
        for ch in p + h:
            if "\u4e00" <= ch <= "\u9fff":
                exam_chars.add(ch)
    for line in GENERAL_LINES + REPEATED_STRESS_LINES:
        for ch in line:
            if "\u4e00" <= ch <= "\u9fff":
                exam_chars.add(ch)
    for nm in NAMES_POOL:
        for ch in nm:
            exam_chars.add(ch)
    full_cjk = "".join(sorted(set(COMMON_CJK_POOL) | exam_chars))
    exam_cjk = "".join(sorted(exam_chars))
    return exam_cjk, full_cjk


EXAM_CJK_POOL, FULL_CJK_POOL = _build_full_vocab_pools()


def sample_line_spec(rng: random.Random) -> list[tuple[str, str]]:
    """Sample a balanced realistic line specification as list of `(text_segment, modality)` where
    `modality` is `"printed"` or `"handwritten"`.
    """
    r = rng.random()

    if r < 0.34:
        # 1. Mixed printed + handwritten (exam templates, randomized arithmetic/equations, multi-segment page lines)
        sub = rng.random()
        if sub < 0.40:
            p_txt, h_txt = rng.choice(MIXED_TEMPLATES)
            if not h_txt:
                return [(p_txt, "printed")]
            return [(p_txt, "printed"), (h_txt, "handwritten")]
        elif sub < 0.68:
            # Randomized math / fill-in-the-blank with diverse digits 0-9 & operators
            a = rng.randint(0, 29)
            b = rng.randint(1, 25)
            op = rng.choice(["+", "-", "×"])
            ans = a + b if op == "+" else (a - b if op == "-" else a * b)
            p_txt = rng.choice([
                f"{rng.randint(1, 9)}.计算{a}{op}{b}=",
                f"填空：{a}{op}{b}=",
                f"已知x={a}，y={b}，求x{op}y=",
                f"{rng.randint(1, 9)}.解方程 2x+{b}={2 * a + b}，得 x=",
                f"三角形内角和等于",
            ])
            h_txt = f"{rng.choice([90, 120, 180, 360])}°" if "内角" in p_txt else (str(a) if "方程" in p_txt else str(ans))
            return [(p_txt, "printed"), (h_txt, "handwritten")]
        else:
            # Multi-segment full-page style mixed lines (14-22 chars)
            pat = rng.randint(0, 3)
            if pat == 0:
                a1, b1 = rng.randint(1, 9), rng.randint(1, 9)
                a2, b2 = rng.randint(2, 9), rng.randint(2, 9)
                return [
                    (f"{rng.randint(1, 9)}.计算：{a1}+{b1}=", "printed"),
                    (str(a1 + b1), "handwritten"),
                    (f"；{a2}×{b2}=", "printed"),
                    (str(a2 * b2), "handwritten"),
                ]
            elif pat == 1:
                return [
                    ("姓名：", "printed"),
                    (rng.choice(NAMES_POOL), "handwritten"),
                    ("  得分：", "printed"),
                    (f"{rng.randint(75, 100)}分", "handwritten"),
                ]
            elif pat == 2:
                a = rng.randint(1, 9)
                b = rng.randint(1, 9)
                return [
                    ("若x=", "printed"),
                    (str(a), "handwritten"),
                    (f"，则x+{b}=", "printed"),
                    (str(a + b), "handwritten"),
                ]
            else:
                # Random printed CJK prompt + handwritten CJK/digit answer (boosts rare char coverage in mixed mode!)
                n_p = rng.randint(5, 10)
                n_h = rng.randint(3, 7)
                p_txt = "".join(rng.choice(EXAM_CJK_POOL) for _ in range(n_p)) + "："
                h_txt = "".join(rng.choice(EXAM_CJK_POOL + "0123456789") for _ in range(n_h))
                return [(p_txt, "printed"), (h_txt, "handwritten")]

    elif r < 0.58:
        # 2. Pure printed line — balanced between real sentences, exam chars, full CJK vocab, and digits/Latin
        sub = rng.random()
        if sub < 0.30:
            txt = rng.choice(GENERAL_LINES)
        elif sub < 0.65:
            # Uniform draw from FULL_CJK_POOL -> guarantees every CJK char appears ~250+ times in printed mode!
            n = rng.randint(7, 16)
            txt = "".join(rng.choice(FULL_CJK_POOL) for _ in range(n))
        elif sub < 0.85:
            # Uniform draw from EXAM_CJK_POOL + math symbols
            n = rng.randint(6, 15)
            txt = "".join(rng.choice(EXAM_CJK_POOL + DIGITS_OPS) for _ in range(n))
        else:
            # Digits, math formulas, English words
            n = rng.randint(6, 14)
            txt = "".join(rng.choice(LATIN_POOL + DIGITS_OPS) for _ in range(n))
        return [(txt, "printed")]

    elif r < 0.88:
        # 3. Pure handwritten line — rich coverage of digits, math, CJK vocab, and English across all neural hands!
        sub = rng.random()
        if sub < 0.24:
            txt = rng.choice(GENERAL_LINES)
        elif sub < 0.54:
            # Uniform draw from FULL_CJK_POOL -> guarantees every CJK char appears ~250+ times in handwritten mode!
            n = rng.randint(5, 13)
            txt = "".join(rng.choice(FULL_CJK_POOL) for _ in range(n))
        elif sub < 0.72:
            # Dense handwritten digits & equations (specifically strengthens 0-9, x, y, +, -, =, ×, °)
            a, b = rng.randint(1, 19), rng.randint(1, 19)
            c = rng.randint(1, 49)
            txt = rng.choice([
                f"解：{a}x+{b}={c}",
                f"移项得{a}x={c}，所以x={b}",
                f"y={a}x+{b}，当x={rng.randint(0,9)}时",
                f"{a}+{b}={a + b}，{a}×{b}={a * b}",
                "".join(rng.choice("0123456789+-=×÷°.") for _ in range(rng.randint(6, 12))),
            ])
        elif sub < 0.88:
            n = rng.randint(5, 12)
            txt = "".join(rng.choice(EXAM_CJK_POOL + "0123456789+-=°") for _ in range(n))
        else:
            n = rng.randint(5, 12)
            txt = "".join(rng.choice(LATIN_POOL + "0123456789") for _ in range(n))
        return [(txt, "handwritten")]

    else:
        # 4. Repeated-character & dense stress tests (printed, handwritten, or mixed)
        sub = rng.random()
        if sub < 0.45:
            txt = rng.choice(REPEATED_STRESS_LINES)
        elif sub < 0.75:
            ch = rng.choice("的一人木大中小水火口日0123456789x=+")
            txt = ch * rng.randint(4, 8)
        else:
            # Alternating repeated pairs (e.g. "838383", "的我的我的我")
            c1 = rng.choice(EXAM_CJK_POOL + "0123456789x")
            c2 = rng.choice(EXAM_CJK_POOL + "0123456789y")
            txt = (c1 + c2) * rng.randint(3, 5)
        mod = rng.choice(["printed", "handwritten"])
        return [(txt, mod)]


def sample_full_page_spec(rng: random.Random) -> list[list[tuple[str, str]]]:
    """Generate a realistic 5-6 line mixed printed + handwritten exam/worksheet page."""
    a1, b1 = rng.randint(2, 9), rng.randint(1, 9)
    ans1 = a1 + b1
    a2, b2 = rng.randint(2, 9), rng.randint(2, 9)
    ans2 = a2 * b2
    x_val = rng.randint(2, 8)
    rhs = 2 * x_val + 3
    return [
        [("数学随堂练习（印刷+手写混合）", "printed")],
        [("姓名：", "printed"), (rng.choice(NAMES_POOL), "handwritten"), ("  得分：", "printed"), (f"{rng.randint(88, 100)}分", "handwritten")],
        [(f"1.计算：{a1}+{b1}=", "printed"), (str(ans1), "handwritten"), (f"；{a2}×{b2}=", "printed"), (str(ans2), "handwritten")],
        [(f"2.解方程 2x+3={rhs}，得 x=", "printed"), (str(x_val), "handwritten")],
        [("3.写出重复字测试：", "printed"), (rng.choice(["我的家的门是木的", "的的的的的"]), "handwritten")],
        [("解：移项得2x=", "handwritten"), (f"{rhs - 3}，所以x={x_val}", "handwritten")],
    ]
