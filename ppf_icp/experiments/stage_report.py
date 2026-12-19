"""Rebuild the static report and the offline case explorer from checked CSVs."""

import json
from pathlib import Path

from panel_audit import table
from stage_cases import collect
from stages import RUN

PANELS = {
    "test": (
        "旧主测 · 480",
        "场景 4–15 的原分层样本，覆盖 20 种物体。主测已用于提出本轮问题。",
    ),
    "confirm": ("旧复核 · 400", "场景 16–20 的原复核样本，已在上一轮分析。"),
    "holdout": (
        "旧留出图像 · 304",
        "场景 4–20 的原留出帧，每帧取一例。已在上一轮分析。",
    ),
    "fresh": (
        "同场景新帧 · 205",
        "场景 2–3 共有 57 张未纳入上一轮的图像，覆盖 7 种物体。与开发集同场景。",
    ),
    "expand": (
        "同帧新增目标 · 4,901",
        "在旧数据的 849 张图像中补齐尚未作为评估目标的实例。场景、图像均与原实验重合。",
    ),
    "all": (
        "场景 4–20 全量 · 6,085",
        "850 帧，30 种物体。原主测、复核、留出和同帧新增实例按唯一键合并。排除可见比例低于 10% 的标注。",
    ),
}
LABELS = {
    "B": ("票数前五 · 鲁棒", 100),
    "C": ("联合分前五 · 鲁棒", 100),
    "D": ("多样性前五 · 鲁棒", 100),
    "P": ("联合分试探 · 鲁棒", 98),
    "E": ("多样性试探 · 鲁棒", 98),
    "F": ("E 加外部深度约束", 98),
    "O": ("C 全程加外部深度约束", 100),
    "S10": ("联合分前十 · 鲁棒", 200),
    "G": ("全部二十 · 鲁棒", 400),
    "Z": ("联合分前五 · Z-buffer", 100),
    "ZD": ("多样性前五 · Z-buffer", 100),
    "H": ("多样性试探 · Z-buffer", 98),
    "I": ("H 加外部深度约束", 98),
    "W": ("试探二十选二 · Z-buffer", 94),
    "Z20": ("全部二十 · Z-buffer", 400),
}
SUBSETS = ("test", "confirm", "holdout", "fresh")
EFFECTS = {
    "E": "无额外深度项",
    "rear": "只降低被挡点权重",
    "front": "只惩罚前方冲突",
    "inside": "只用掩码内深度",
    "outside": "只用掩码外深度",
    "F": "两种约束同时使用",
}
ROUTES = {
    "H": ("原采样", 98),
    "dense": ("仅密集采样", 98),
    "union": ("两路合并，渐进筛选", 98),
    "routed": ("低分时追加密集采样", 98),
    "all40": ("两路全部精配准", 800),
}


def grouped(path, key="arm"):
    return {x[key]: x for x in table(RUN / path)}


def panel(name):
    if name == "all":
        by = grouped("audit/all_summary.csv")
    else:
        summary = table(RUN / "progress" / name / "summary.csv")
        by = {x["arm"]: x for x in summary if x["subset"] == "all"}
        for x in summary:
            if x["subset"] == "severe":
                by[x["arm"]].update(severe_hits=x["hits"], severe_n=x["n"])
        by.update(grouped(f"cascade/{name}/summary.csv"))
    rows = []
    for a, (label, cap) in LABELS.items():
        result = {k: int(by[a][k]) for k in ("n", "hits", "severe_hits", "severe_n")}
        rows.append({"arm": a, "label": label, "cap": cap} | result)
    title, description = PANELS[name]
    return {"title": title, "text": description, "rows": rows}


def markdown_table(header, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join(
        [
            line(header),
            line(["---"] + ["---:"] * (len(header) - 1)),
            *[line(row) for row in rows],
        ]
    )


def build():
    panels = {p: panel(p) for p in PANELS}
    full = grouped("audit/all_summary.csv")

    def detail(a):
        row = full[a]
        return f"{a} 命中 {row['hits']} 个（{float(row['recall']):.2%}）"

    pooled = (
        "场景 4–20 的 6,085 个唯一实例中，"
        + "，".join(map(detail, ("C", "F", "Z", "H", "I")))
        + "。"
    )
    time = grouped("live/summary.csv")

    def seconds(arm):
        return float(time[arm]["median_s"])

    timing = (
        "实测中位数分别为"
        + "、".join(f"{a} 组 {seconds(a):.3f} 秒" for a in ("C", "E", "F", "Z", "H"))
        + "。候选充足时，C 评分 25 次，E 和 F 各需 34 次，分段求解还要重新建树。"
    )
    times = [
        [
            "emph" if a in ("F", "H", "I") else "",
            a,
            f"{seconds(a):.3f}",
            f"{float(r['p90_s']):.3f}",
            f"{float(r['median_solve_s']):.3f}",
            f"{r['matched']}/{r['n']}",
        ]
        for a, r in time.items()
    ]
    stress = {p: grouped(f"stress/{p}/summary.csv") for p in SUBSETS}
    effects = [
        ["emph" if a == "F" else "", name, *[stress[p][a]["hits"] for p in SUBSETS]]
        for a, name in EFFECTS.items()
    ]
    route = {(r["arm"], r["subset"]): r for r in table(RUN / "route/summary.csv")}
    density = []
    for a, (label, cap) in ROUTES.items():
        r = route[a, "all"]
        density.append(
            [
                "emph" if a == "union" else "",
                label,
                cap,
                r["hits"],
                route[a, "severe"]["hits"],
                route[a, "impossible20"]["hits"],
                r["fine"],
                f"{float(r['mean_match_s']):.3f}",
            ]
        )
    transfer = grouped("transfer/test/summary.csv")
    algo = next(k for k in transfer if k in ("expanded", "pair"))
    winner = "成对排序" if algo == "pair" else "扩充样本的逻辑回归"
    n = transfer[algo]["n"]
    cards = [
        [
            "01　多样性筛选",
            "按对称性消除等价姿态的重复奖励。开发集选出 λ=0.05。主测 230→234，复核 233→235，留出 197→197。原 36 个漏选中挽回 4 个。",
        ],
        [
            "02　渐进式 ICP",
            "先选 10 个试探 3 步，再选 4 个续跑 17 步。主测 E 比 C 多命中 10 个，挽回 13 个漏选并损失 3 个原有命中。取消多样性后 P 的总命中仍为 240。",
        ],
        [
            "03　外部深度约束",
            "F 相比 E 在主测多命中 3 个，挽回 12 个也损失 9 个。相对于原 C，F 在原先漏选的 36 例中命中 17 个。严重遮挡组 F 仅命中 7/115。",
        ],
        [
            "04　自适应求解器",
            "同样挑选五个候选，主测有 218 个实例两种方法都成功，鲁棒独有 12 个，Z-buffer 独有 28 个。按初始最高分 0.65 切换只命中 237 个，低于固定 Z-buffer 的 246 个。",
        ],
        [
            "05　学习候选排序",
            "逻辑回归在场景 16–20 的 7,065 个候选上 AUC 为 0.915，最终命中 243/438，固定评分为 253/438。同场景新帧上为 155/205，固定评分为 158/205。",
        ],
        [
            "补充　增加训练样本",
            f"按场景 4–12 训练、13–15 选型。验证集选中{winner}。在场景 16–20 的 {n} 个新增目标中，固定评分、原逻辑回归和新模型分别命中 {transfer['joint5']['hits']}、{transfer['frozen']['hits']} 和 {transfer[algo]['hits']} 个。",
        ],
    ]
    primary = next(
        r
        for r in table(RUN / "audit/all_paired.csv")
        if r["before"] == "C" and r["after"] == "F"
    )
    assert (int(primary["gained"]), int(primary["lost"])) == (315, 153)
    assert all(
        int(row["matched"]) == int(row["same_hit"]) == 100 for row in time.values()
    )
    assert [int(full[a]["hits"]) for a in ("C", "E", "F", "G", "Z", "I")] == [
        3697,
        3803,
        3859,
        3950,
        3673,
        3815,
    ]
    robustness = (
        "在 17 个场景中，F 相对 C 有 15 个场景改善。逐例看，挽回 315 个、丢失 153 个，净增 162 个。"
        "差值为 +2.66 个百分点，按场景配对重采样的 95% 区间为 +1.57 至 +4.04。每次剔除一个场景，增益仍为 +2.26 至 +2.92 个百分点。"
        "将 MSSD 阈值从 0.05d 取到 0.20d，六个测试阈值下均为正增益。"
    )
    obstruction = (
        "主测严重遮挡组的 115 例中，14 例没有候选，91 例遍历原鲁棒链路的 20 个候选都不达标。"
        "即便能用真值挑选最优结果，最多也只有 10/115。固定 Z-buffer 的相同上限为 14/115，达到 15% 至少需要 18 例。"
        "场景 4–20 全量重遮挡组中，C 命中 33/767，F 命中 51/767。要突破这一限制，必须改善候选生成或求解器本身。"
    )
    routing = (
        "允许按已知物体编号选择求解器时，在其他 16 个场景上学习每种物体的历史赢家，再预测留出的场景。"
        "在 F 和 I 之间选择，逐场景留出合计命中 3,903/6,085，比固定 F 多 44 个。"
        "只用场景 4–12 学习、在 16–20 复核时，命中从 1,425 增至 1,432（共 2,304 例），差值区间含零。"
        "这是观察到场景差异后追加的探索，尚不足以确定默认求解器。"
    )
    recommendation = (
        f"若每例最多约 100 步，优先验证 F。它在全量样本上比 C 多命中 162 个，"
        f"在 100 例计时样本上的中位数比 C 多 {(seconds('F') - seconds('C')) * 1000:.0f} 毫秒。"
        f"若允许遍历 20 个候选，G 的全量召回为 64.91%，实测中位数 {seconds('G'):.3f} 秒。"
        f"按原主测目标看，Z20 命中 265/480（55.21%），实测中位数 {seconds('Z20'):.3f} 秒，但严重遮挡只有 14/115（12.17%）。"
    )
    cases, trails = collect()
    assert len(cases) == 31 and sum(x["change"] == "gained" for x in cases) == 22
    data = {
        "panels": panels,
        "cards": cards,
        "effects": effects,
        "times": times,
        "timing": timing,
        "cases": cases,
        "trails": trails,
        "pooled": pooled,
        "robustness": robustness,
        "obstruction": obstruction,
        "routing": routing,
        "recommendation": recommendation,
        "route": density,
    }
    template = Path(__file__).with_name("research2.html").read_text()
    (RUN / "REPORT.html").write_text(
        template.replace(
            "__RESULTS__", json.dumps(data, ensure_ascii=False, allow_nan=False)
        )
    )
    counts = [
        [
            a + " " + name,
            cap,
            *[
                next(r for r in p["rows"] if r["arm"] == a)["hits"]
                for p in panels.values()
            ],
        ]
        for a, (name, cap) in LABELS.items()
    ]
    csv = table(RUN / "audit/all_paired.csv")
    pairs = [
        [
            r["before"] + " → " + r["after"],
            r["gained"],
            r["lost"],
            f"{float(r['delta_pp']):+.2f}",
            f"[{float(r['low']):+.2f}, {float(r['high']):+.2f}]",
        ]
        for r in csv
    ]
    md = [
        "# 有限预算下，哪些候选值得继续做 ICP？",
        "主测 480 个实例中，按原联合分保留五个候选命中 230 个，完整组合方案 F 命中 243 个。将渐进式求解器换成 Z-buffer 后，H 命中 255 个。固定 Z-buffer 本身已命中 246 个。"
        + pooled,
        "打开 [交互报告](REPORT.html) 可切换数据划分和检查 31 个变化实例。[复现命令与文献](../../experiments/RESEARCH2.md) 包含参数、方法定义和数据要求。",
        recommendation,
        "## 实例命中数",
        markdown_table(
            [
                "方法",
                "步数上限",
                "主测 480",
                "复核 400",
                "留出 304",
                "新帧 205",
                "新增 4901",
                "合计 6085",
            ],
            counts,
        ),
        "合计只含主测、复核、留出和同帧新增目标。205 个新帧实例属于场景 2–3，单列。开发集 100 例不计入。原始 A 为上一轮原 PPF 和原 ICP 组合，命中 16/480。",
        "## 五个研究方向",
        *[f"**{title}**　{body}" for title, body in cards],
        "先固定前三步和四名入围者，随后只改变 17 步中的深度证据。以下均为命中数。",
        markdown_table(
            ["深度项", "主测", "复核", "留出", "新帧"], [r[1:] for r in effects]
        ),
        "## 场景 4–20 全部合格目标的配对变化",
        markdown_table(
            ["组别", "新增命中", "失去命中", "差值（百分点）", "95% 场景区间"], pairs
        ),
        "按实例键一一配对，再按场景整组重采样 10,000 次。目标为实例平均召回，场景抽样不会把同帧不同目标当作独立图像。未校正多重比较。按物体和场景等权的结果另见 [汇总](audit/all_summary.csv)。",
        robustness,
        "将场景等权时，C 和 F 分别为 61.67% 和 64.57%。将物体等权时，两者分别为 62.74% 和 65.36%。Z-buffer 在主测上有优势，按全部实例平均时，Z 比 C 少 24 个。物体与场景的样本构成会影响两者的排序。",
        routing,
        "对应 [按物体选择的结果](control/staged_summary.csv)、[重采样区间](control/staged_pairs.csv)、[阈值扫描](audit/thresholds.csv) 与 [逐场景剔除](audit/leave_one_scene_out.csv)。",
        "## 计算成本",
        timing,
        markdown_table(
            ["组别", "中位秒", "P90 秒", "后处理中位秒", "与缓存一致"],
            [r[1:] for r in times],
        ),
        "Apple M4，主测每个物体均匀随机取五例。每例点云处理及 PPF 实测一次，共享给各组，随后轮换各组顺序逐个实跑。排除模型训练、文件读取、评估和分割。不能把迭代上限相近直接解释成提速。",
        "## 第二路候选能否突破原 20 个候选的限制？",
        markdown_table(
            [
                "生成方式",
                "步数上限",
                "主测 480",
                "重遮挡 115",
                "原均不达标 186",
                "密集匹配次数",
                "平均匹配秒",
            ],
            [r[1:] for r in density],
        ),
        "这项探索只在旧主测上回放。原模型步长比例 0.075，密集模型 0.05。合并两路从最多 40 个候选中试探 10 个。触发式方案在第一路最高分低于 0.65 或没有候选时追加第二路。时间是历史 PPF 匹配均值，不能与单进程总耗时中位数直接比较。合并两路后达到 265/480，但相对单路 H 的差值区间跨零，仍需新场景复核。",
        obstruction,
        "详见 [筛选失败分解](audit/causes.csv) 和 [改判实例](progress/test/flips.csv)。",
        "## 能得出什么结论",
        "用给定物体编号和参考可见掩码做条件定位，采用严格 MSSD < 0.1d，缺失输出算失败。可见度低于 50% 为严重遮挡，所有入组实例均至少可见 10%。该指标与官方多指标 AR 口径不同。历史面板已多次查看，新增 4,901 个目标与旧实验共用 849 张图像。57 张新图像只有两个场景，与开发场景重合。学习器的场景隔离只针对其训练与选择流程。",
        "主测组合方案 F 为 50.63%，其中重遮挡命中 7/115。单路 H 为 53.13%，重遮挡 11/115。双路渐进式为 55.21%，重遮挡 14/115。按需追加第二路仅触发 168/480 次，命中 263/480，值得单独验证。没有一组在可比的实时计时下同时证实三项目标。优先补充新场景、真实预测掩码和第二路完整耗时，再决定是否将双路候选加入默认算法。",
    ]
    (RUN / "REPORT.md").write_text("\n\n".join(md) + "\n")


if __name__ == "__main__":
    build()
