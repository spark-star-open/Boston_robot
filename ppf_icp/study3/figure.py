"""Regenerate a single figure from the three independent CSV outputs."""

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

BASE = Path(__file__).resolve().parents[1] / "results/study3"
FONT = next(
    (
        s
        for s in [
            "PingFang SC",
            "Hiragino Sans GB",
            "Heiti SC",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
        ]
        if s in font_manager.get_font_names()
    ),
    "sans-serif",
)
mpl.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "axes.unicode_minus": False})
INK = "#132e42"
MUTED = "#4d6978"
TEAL = "#087970"
BLUE = "#2053a4"


def read(section, filename="summary"):
    with (BASE / section / (filename + ".csv")).open() as handle:
        return list(csv.DictReader(handle))


def points(section, labels):
    records = {r["arm"]: r for r in read(section)}
    return [
        (
            label,
            *[float(records[k][field]) for field in ("delta_pp", "low_pp", "high_pp")],
        )
        for k, label in labels
    ]


def predictions():
    table = {
        (r["method"], r["baseline"]): r
        for r in read("prediction", "paired")
        if r["metric"] == "final"
    }
    out = []
    for name, base, label in [
        ("s0", "s3", "第 3 步得分 与 初始得分"),
        ("potential", "s3", "潜力分 与 第 3 步得分"),
        ("lr_all", "lr03", "增加变化量、斜率和排名"),
        ("lr_motion", "lr03", "增加逐步分数、排名和运动信息"),
    ]:
        r = table[name, base]
        d, lo, hi = [100 * float(r[k]) for k in ("diff", "lo", "hi")]
        if name == "s0":
            d, lo, hi = -d, -hi, -lo
        out.append((label, d, lo, hi))
    return out


def signed(value):
    return format(
        Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "+.2f"
    )


def panel(fig, top, heading, subtitle, data, main):
    step = 0.038
    n = len(data)
    fig.text(0.045, top, heading, size=15, color=INK, weight=600, va="center")
    fig.text(0.96, top, subtitle, size=10.5, color=MUTED, ha="right", va="center")
    bound = top - 0.023
    ax = fig.add_axes([0.365, bound - n * step, 0.36, n * step])
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_facecolor("#f5f8fa")
    ax.spines[:].set_visible(False)
    left = min(0, min(p[2] for p in data))
    right = max(0, max(p[3] for p in data))
    pad = (right - left) * 0.10
    ax.set_xlim(left - pad, right + pad)
    ax.axvline(0, color="#7e94a3", lw=1, ls="--")
    ax.set_yticks([])
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.tick_params(axis="x", length=0, pad=4, labelsize=9, colors=MUTED)
    for i, (name, d, lo, hi) in enumerate(data):
        y = bound - (i + 0.5) * step
        accent = TEAL if i == main else BLUE
        ax.errorbar(
            d,
            n - 1 - i,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=accent,
            ms=7 if i == main else 5.5,
            lw=2,
            capsize=3,
        )
        fig.text(
            0.045, y, name, va="center", size=11, color=accent if i == main else INK
        )
        fig.text(
            0.806,
            y,
            signed(d),
            size=11,
            ha="right",
            va="center",
            color=accent,
            weight=600,
        )
        fig.text(
            0.96,
            y,
            f"[{signed(lo)},  {signed(hi)}]",
            size=10.3,
            ha="right",
            va="center",
            color=MUTED,
        )


def draw():
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(
        0.045,
        0.963,
        "有限预算下的 ICP  ·  最终召回率变化",
        size=22,
        color=INK,
        weight=600,
    )
    fig.text(
        0.045,
        0.929,
        "点为配对差值，横线为按场景重抽的 95% 区间。单位为百分点，各组横轴刻度不同。",
        size=12,
        color=MUTED,
    )
    a = points(
        "protection",
        [
            ("I1P2D1", "1 初始 + 2 潜力 + 1 多样性"),
            ("I2P2", "2 初始 + 2 潜力"),
            ("I1P3", "1 初始 + 3 潜力"),
        ],
    )
    panel(fig, 0.88, "01   固定保护名额", "相对原两轮 P    /    6,085 例", a, None)
    b = points(
        "budget",
        [
            (r["arm"], r["plan"])
            for r in read("budget")
            if r["cap"] == "100" and r["arm"] != "C"
        ],
    )
    panel(
        fig,
        0.686,
        "02   每个实例最多 100 步",
        "相对单轮 5×20    /    480 例    /    绿色为提案主对照",
        b,
        1,
    )
    panel(
        fig,
        0.3,
        "03   试跑 3 步后的筛选",
        "后两行相对仅用初始和第 3 步得分的模型    /    480 例",
        predictions(),
        0,
    )
    fig.text(
        0.045,
        0.043,
        "T-LESS PrimeSense     /     已知物体和参考可见掩码     /     MSSD < 0.1d     /     旧样本探索性分析，未校正多重比较",
        size=10.5,
        color=MUTED,
    )
    fig.savefig(BASE / "effects.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
