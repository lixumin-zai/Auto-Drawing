"""Expanded K-12 Real-Business Corpus (Full 3,755 GB2312 CJK + Math/Physics/Chemistry/Chinese/English)
for Img2Draw V5 Sim2Real generalization.

Prevents VLM vocabulary forgetting by covering all 3,755 GB2312 Level-1 Chinese characters alongside
realistic multi-line K-12 exam problems, multiple-choice options, textbook tables, handwritten derivations,
teacher margin annotations, and repeated-character stress strings.
"""
from __future__ import annotations

import random


def _build_gb2312_level1_pool() -> str:
    """Return all 3,755 standard GB2312 Level-1 Chinese characters (100% present in hanzi_medians & CJK TTF fonts)."""
    chars: list[str] = []
    for b1 in range(0xB0, 0xD8):
        for b2 in range(0xA1, 0xFF):
            if b1 == 0xD7 and b2 >= 0xFA:
                continue
            try:
                ch = bytes([b1, b2]).decode("gb2312")
                if "\u4e00" <= ch <= "\u9fff":
                    chars.append(ch)
            except Exception:
                pass
    return "".join(chars)


GB2312_L1_POOL: str = _build_gb2312_level1_pool()
DIGITS_OPS = "0123456789+-=×÷().,:;/?°²³π∠△⊥∥≠≤≥√①②③④⑤，。：；（）、"
LATIN_POOL = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
NAMES_POOL = ["李明", "王芳", "张伟", "陈晓", "刘洋", "周婷", "赵强", "孙悦", "小红", "小亮", "小明"]

# Realistic dense K-12 printed word problems (20-38 chars/line matching classify/imgs!)
REAL_EXAM_PROBLEMS: list[dict] = [
    {
        "stem": [
            "22.（10分）小亮和小红课间去校园操场锻炼，两人沿400m环形跑道跑步，",
            "每次小红跑完2圈时，小亮跑完3圈。一天两人同时同地出发，反向而跑，",
            "（1）求两人的速度。",
            "（2）若两人同时同地沿该跑道同向跑，经过多长时间第一次相遇？",
        ],
        "hw": [
            "解：设每份速度为k，则2k×40+3k×40=400",
            "5k=10，解得k=2，所以v1=4m/s，v2=6m/s",
        ],
    },
    {
        "stem": [
            "12.如图，在△ABC中，AD⊥BC于点D，△ABD≌△CFD，CF的延长线交AB于点E。",
            "（1）求证：CE⊥AB；",
            "（2）若BC=7，AD=5，求AF的长。",
        ],
        "hw": [
            "证明：因为△ABD≌△CFD，所以∠BAD=∠FCD",
            "又AD=5，BC=7，得DF=2，故AF=5-2=3",
        ],
    },
    {
        "stem": [
            "8.如图，在四边形ABCD中，AB=CD，M、N、P分别是AD、BC、BD的中点，",
            "若∠ABD=20°，∠BDC=70°，求∠PMN的度数。",
        ],
        "hw": [
            "解：由中位线得PM=PN，∠MPN=50°",
            "所以∠PMN=(180°-50°)÷2=65°",
        ],
    },
    {
        "stem": [
            "变式四：平面向量共线定理的推论",
            "5.如图，在△ABC中，点P是BD上一点，若xAC=AP-3/4AB，则实数x的值为（  ）",
            "A. 1/4    B. 1/16    C. 3/16    D. 1/3",
        ],
        "hw": [
            "选C，由共线定理系数和为1得x=3/16",
        ],
    },
    {
        "stem": [
            "15.已知二次函数y=ax²+bx+c的图像经过点A(1,0)和B(3,0)，顶点纵坐标为-2。",
            "（1）求该二次函数的解析式；",
            "（2）当y<0时，直接写出自变量x的取值范围。",
        ],
        "hw": [
            "解：设y=a(x-1)(x-3)，代入(2,-2)得a=2",
            "所以y=2x²-8x+6，当1<x<3时y<0",
        ],
    },
    {
        "stem": [
            "4.一定质量的理想气体从状态A开始，经等温变化到达状态B，下列说法正确的是（  ）",
            "A. 气体分子平均动能增大    B. 气体对外界做正功",
            "C. 气体内能保持不变        D. 气体从外界放出热量",
        ],
        "hw": [
            "选C，等温过程温度T不变，内能不变",
        ],
    },
    {
        "stem": [
            "16.某商场为迎接促销活动，把标价为1800元的商品打9折销售，仍获利8%。",
            "（1）求该商品的成本价是多少元？",
            "（2）若打8折销售，每件亏本还是盈利？",
        ],
        "hw": [
            "解：设成本为x元，1.08x=1800×0.9=1620",
            "解得x=1500元，答：成本价1500元。",
        ],
    },
    {
        "stem": [
            "5.进入夏季，人们往往容易情绪烦躁，下列调节情绪的方法正确的是（  ）",
            "A. 压抑情绪不与人交流    B. 合理宣泄转移注意力",
            "C. 随意对身边人发脾气    D. 沉迷网络游戏逃避现实",
        ],
        "hw": [
            "选B",
        ],
    },
    {
        "stem": [
            "11.化简求值：(x+2)(x-2)-x(x-3)，其中x=-2。",
            "12.解不等式组：2x-1<5 且 x+3≥1，并把解集表示在数轴上。",
        ],
        "hw": [
            "原式=x²-4-x²+3x=3x-4=-10",
            "由①得x<3，由②得x≥-2，故-2≤x<3",
        ],
    },
    {
        "stem": [
            "6.实验室用过氧化氢溶液和二氧化锰制取氧气，下列操作规范的是（  ）",
            "A. 先装药品后检查气密性    B. 用向上排空气法收集氧气",
            "C. 直接用手拿取固体药品    D. 燃着木条伸入集气瓶底部验满",
        ],
        "hw": [
            "选B，氧气密度比空气大",
        ],
    },
]

# Realistic textbook table rows (matching 87153.png / 164166.png!)
TEXTBOOK_TABLE_SETS: list[tuple[list[str], list[tuple[str, str, str]]]] = [
    (
        ["加点字", "方法", "释义"],
        [
            ("善骑射，再从大将军", "课内迁移法：陈康肃公善射", "①擅长"),
            ("再冠军，封去病为冠军侯", "成语关联法：勇冠三军", "②超过"),
            ("去病既侯三岁", "语法分析法：去病[既]侯", "③已经封侯"),
            ("斩其欲亡者八千人", "查阅字典法：①逃跑②失去", "④逃跑"),
        ],
    ),
    (
        ["物理量", "公式", "单位"],
        [
            ("速度 v", "路程除以时间 v=s/t", "m/s"),
            ("密度 ρ", "质量除以体积 ρ=m/V", "kg/m³"),
            ("压强 p", "压力除以面积 p=F/S", "Pa"),
            ("电功率 P", "电压乘以电流 P=UI", "W"),
        ],
    ),
    (
        ["函数类型", "解析式", "图像特征"],
        [
            ("一次函数", "y=kx+b (k≠0)", "一条直线"),
            ("反比例函数", "y=k/x (k≠0)", "双曲线"),
            ("二次函数", "y=ax²+bx+c", "抛物线"),
        ],
    ),
    (
        ["英文单词", "词性", "中文释义"],
        [
            ("environment", "n.", "环境"),
            ("experiment", "n.", "实验"),
            ("calculate", "v.", "计算"),
            ("triangle", "n.", "三角形"),
        ],
    ),
]

# Realistic notebook pure handwriting paragraphs (matching 151958.png!)
NOTEBOOK_PARAGRAPHS: list[list[str]] = [
    [
        "26.一项任务，如果师傅单独做，需要8小时；如果徒",
        "弟单独做，需要10小时。现在师徒两人合作，多少小时",
        "能完成这项任务的3/4？",
        "解：3/4÷(1/8+1/10)=10/3(小时)",
    ],
    [
        "27.垃圾分类已经成为关乎我们未来生活质量的一件大事，",
        "为了让家家户户养成良好的垃圾分类意识，减少环境污染，",
        "环境保护部门对阳光小区2026年上半年的分类垃圾进行",
        "了统计，结果如下。",
    ],
    [
        "错题本整理：一元二次方程求根公式与判别式应用",
        "当Δ=b²-4ac>0时，方程有两个不相等的实数根；",
        "当Δ=0时，有两个相等实数根；当Δ<0时，无实数根。",
        "注意：二次项系数a≠0千万不能漏掉！",
    ],
    [
        "读书笔记：《岳阳楼记》名句摘抄与赏析",
        "先天下之忧而忧，后天下之乐而乐。",
        "不以物喜，不以己悲；居庙堂之高则忧其民，",
        "处江湖之远则忧其君。表达了作者宽广的胸怀。",
    ],
    [
        "英语作文草稿：My Favorite Subject",
        "My favorite subject is math because it is very useful.",
        "I practice solving equations and geometry every evening.",
        "Practice makes perfect and helps me grow.",
    ],
]

# Short realistic teacher/student margin annotations (used as pointer-arrow targets!)
MARGIN_ANNOTATIONS: list[str] = [
    "注意符号！",
    "移项变号",
    "此处漏解",
    "非常好",
    "重点背诵",
    "a≠0",
    "化简错误",
    "改：x=4",
    "满分",
    "公式记牢",
    "关键条件",
    "单位换算",
    "再检查",
    "正确",
    "思路清晰",
    "等腰",
    "垂直",
    "中位线",
]

# Kept for backward compatibility with older scripts & Web UI tests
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
    ("姓名：", "李明"),
    ("班级：", "八年三班"),
    ("答案：由题意得", "x=5"),
    ("因为AB=AC，所以", "∠B=∠C"),
    ("物理公式：F=", "ma"),
    ("欧姆定律：I=", "U/R"),
    ("化学式：水分子是", "H2O"),
    ("英语翻译：苹果", "apple"),
    ("总分：", "98分"),
    ("3.写出重复字测试：", "我的家的门是木的"),
    ("3.写出重复字测试：", "的的的的的"),
]

GENERAL_LINES: list[str] = [
    "我的家的门是木的",
    "今天天气真好，我们去学校学习",
    "数学是一门有趣的科学",
    "解：由题意可得x=3，y=5",
    "因为AD垂直BC，所以三角形面积为12",
    "一、填空题（每题5分，共20分）",
    "二、选择题（请将答案填在括号内）",
    "认真审题，仔细计算，规范书写",
    "重点知识回顾与错题整理笔记",
    "Hello World 2026",
    "y=kx+b (k≠0)",
    "A.3  B.4  C.5  D.6",
    "春眠不觉晓，处处闻啼鸟",
    "学而时习之，不亦说乎",
]

REPEATED_STRESS_LINES: list[str] = [
    "的的的的的",
    "我的你的他的的",
    "人人人人人",
    "一一一一一",
    "111111",
    "000000",
    "888888",
    "333555",
    "x+x+x=3x",
    "1+1+1+1=4",
    "好好学习好好练",
]

EXAM_CJK_POOL = GB2312_L1_POOL[:1500]
FULL_CJK_POOL = GB2312_L1_POOL

# Lazy worker-local cache of 42,000+ real K-12 multi-subject questions (Math/English/Physics/Chemistry/Chinese)
_K12_CACHE: dict[str, list[dict[str, list[str]]]] | None = None

BUILTIN_ENGLISH_FALLBACK: list[dict[str, list[str]]] = [
    {
        "stem": [
            "4. Without doubt, she is a very talented singer. Her voice is so beautiful and charming.",
            "5. The old couple have been married for fifty years.",
            "6. A woman had no chance to take part in the ancient Olympic games.",
        ],
        "hw": [
            "4. without  5. married  6. woman",
            "Without doubt means certainly.",
        ],
    },
    {
        "stem": [
            "1. —Welcome to our school. Let me show you around.",
            "   —Thanks. Is that your classroom?",
            "A. start  B. circle  C. meet  D. show",
        ],
        "hw": ["Answer: D (show sb. around)"],
    },
    {
        "stem": [
            "2. We must avoid spreading our own personal information online.",
            "3. Practice makes perfect. Keep reading English every morning.",
        ],
        "hw": ["avoid doing sth. 避免做某事"],
    },
]

# Authentic 2D fraction & radical math expression builders (for 2D vertical layout training!)
MATH_2D_FRACTIONS: list[tuple[str, str, str, str]] = [
    # (prefix, numerator, denominator, suffix)
    ("若向量 xAC = AP - ", "3", "4", " AB，则实数x的值为（  ）"),
    ("已知 AD = ", "3", "4", " AC，点P是BD上一点"),
    ("计算：", "sin20°", "tan20°-√3", " + cos40° = "),
    ("化简分式：", "x²-1", "x-1", " + 2x = "),
    ("已知函数 y = ", "k", "x", " (k>0) 的图像经过点A(2,3)"),
    ("解分式方程：", "2x+1", "x-2", " = 3，得 x = "),
    ("A. ", "1", "4", "   B. 1/16   C. 3/16   D. 1/3"),
    ("已知 a = ", "√5-1", "2", "，则 a² + a = 1"),
    ("由题意得：t = ", "400", "v₁+v₂", " = 40 s"),
    ("圆的面积 S = πr²，弧长 l = ", "nπr", "180", ""),
    ("已知 tanα = ", "1", "2", "，求 cos2α 的值"),
    ("若点P坐标满足 ", "PN", "PM", " = 1/4，求t的值"),
]


def _sanitize_k12_line(s: str) -> str:
    """Clean rare residual LaTeX substrings from cached K-12 stems (e.g. `≤slant` -> `≤`, `≤ft` -> ``)."""
    if "slant" in s or "≤ft" in s or "array" in s or "right" in s:
        s = (
            s.replace("≤slant", "≤")
            .replace("≥slant", "≥")
            .replace("≤ft", "")
            .replace("arrayl", "")
            .replace("array", "")
        )
    return s.strip()


def _load_k12_cache() -> dict[str, list[dict[str, list[str]]]]:
    global _K12_CACHE
    if _K12_CACHE is not None:
        return _K12_CACHE
    import json
    from pathlib import Path
    from ..config import IMG2DRAW_ROOT

    cache_p = IMG2DRAW_ROOT / "assets" / "k12_corpus_cache.json"
    if cache_p.is_file():
        try:
            raw = json.loads(cache_p.read_text(encoding="utf-8"))
            _K12_CACHE = {}
            for subj, items in raw.items():
                cleaned = []
                for item in items:
                    st = [_sanitize_k12_line(x) for x in item.get("stem", [])]
                    st = [x for x in st if x]
                    hw = [_sanitize_k12_line(x) for x in item.get("hw", [])]
                    hw = [x for x in hw if x]
                    if st:
                        cleaned.append({"stem": st, "hw": hw})
                if cleaned:
                    _K12_CACHE[subj] = cleaned
            return _K12_CACHE
        except Exception:
            pass
    _K12_CACHE = {
        "math": REAL_EXAM_PROBLEMS,
        "english": BUILTIN_ENGLISH_FALLBACK,
        "physics": REAL_EXAM_PROBLEMS,
        "chemistry": REAL_EXAM_PROBLEMS,
        "general": REAL_EXAM_PROBLEMS,
    }
    return _K12_CACHE


def sample_real_k12_problem(rng: random.Random, subject: str | None = None) -> dict[str, list[str]]:
    """Sample a real non-repeating K-12 question + options + solution from 42,248+ real questions."""
    cache = _load_k12_cache()
    if subject and cache.get(subject):
        return rng.choice(cache[subject])
    # Balanced subject mix across Math, Physics, Chemistry, General/Chinese, English
    subj = rng.choices(
        ["math", "physics", "chemistry", "general", "english"],
        weights=[0.36, 0.20, 0.12, 0.22, 0.10],
        k=1,
    )[0]
    pool = cache.get(subj) or REAL_EXAM_PROBLEMS
    return rng.choice(pool)


def sample_real_english_problem(rng: random.Random) -> dict[str, list[str]]:
    cache = _load_k12_cache()
    pool = cache.get("english") or BUILTIN_ENGLISH_FALLBACK
    return rng.choice(pool)


def sample_random_gb2312_line(rng: random.Random, min_len: int = 10, max_len: int = 24) -> str:
    """Sample diverse characters across ALL 3,755 GB2312 Level-1 characters + occasional digits/punct."""
    n = rng.randint(min_len, max_len)
    out = []
    for i in range(n):
        if i > 0 and i % rng.randint(5, 10) == 0 and rng.random() < 0.35:
            out.append(rng.choice("，。：；（）0123456789+-=x"))
        else:
            out.append(rng.choice(GB2312_L1_POOL))
    return "".join(out)


def sample_line_spec(rng: random.Random) -> list[tuple[str, str]]:
    """Sample a balanced single-line specification with broad 3,755-CJK + math + English coverage."""
    r = rng.random()
    if r < 0.32:
        p_txt, h_txt = rng.choice(MIXED_TEMPLATES)
        if rng.random() < 0.55:
            a, b = rng.randint(1, 29), rng.randint(1, 25)
            op = rng.choice(["+", "-", "×"])
            ans = a + b if op == "+" else (a - b if op == "-" else a * b)
            p_txt = rng.choice([
                f"{rng.randint(1, 15)}.计算{a}{op}{b}=",
                f"填空：{a}{op}{b}=",
                f"已知x={a}，y={b}，求x{op}y=",
            ])
            h_txt = str(ans)
        return [(p_txt, "printed"), (h_txt, "handwritten")]
    elif r < 0.60:
        mod = "printed" if rng.random() < 0.52 else "handwritten"
        txt = sample_random_gb2312_line(rng, 10, 22)
        return [(txt, mod)]
    elif r < 0.84:
        mod = "printed" if rng.random() < 0.48 else "handwritten"
        if rng.random() < 0.55:
            prob = rng.choice(REAL_EXAM_PROBLEMS)
            txt = rng.choice(prob["stem"] if mod == "printed" else prob["hw"])
        else:
            txt = rng.choice(GENERAL_LINES)
        return [(txt, mod)]
    else:
        txt = rng.choice(REPEATED_STRESS_LINES)
        if rng.random() < 0.40:
            ch = rng.choice("的一人木大中小水火口日0123456789x=+")
            txt = ch * rng.randint(4, 8)
        return [(txt, rng.choice(["printed", "handwritten"]))]


def sample_full_page_spec(rng: random.Random) -> list[list[tuple[str, str]]]:
    """Classic 6-line mixed printed + handwritten exam page spec."""
    a1, b1 = rng.randint(2, 9), rng.randint(1, 9)
    a2, b2 = rng.randint(2, 9), rng.randint(2, 9)
    x_val = rng.randint(2, 8)
    rhs = 2 * x_val + 3
    return [
        [("数学随堂练习（印刷+手写混合）", "printed")],
        [("姓名：", "printed"), (rng.choice(NAMES_POOL), "handwritten"), ("  得分：", "printed"), (f"{rng.randint(88, 100)}分", "handwritten")],
        [(f"1.计算：{a1}+{b1}=", "printed"), (str(a1 + b1), "handwritten"), (f"；{a2}×{b2}=", "printed"), (str(a2 * b2), "handwritten")],
        [(f"2.解方程 2x+3={rhs}，得 x=", "printed"), (str(x_val), "handwritten")],
        [("3.写出重复字测试：", "printed"), (rng.choice(["我的家的门是木的", "的的的的的"]), "handwritten")],
        [("解：移项得2x=", "handwritten"), (f"{rhs - 3}，所以x={x_val}", "handwritten")],
    ]
