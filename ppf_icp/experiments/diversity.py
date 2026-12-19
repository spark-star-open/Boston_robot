"""Symmetry-aware PPF shortlisting and locked, paired replay on T-LESS.

The runtime API takes pre-ICP transforms, joint scores and object metadata only.
All indices are 0-based. The caller restores PPF order before final rescoring.
"""

import numpy as np

SCALE = 0.20  # in object diameters
CLUSTER_RADIUS = 0.15
GRID = (0.05, 0.10, 0.20, 0.30)


def pose_distances(poses, info):
    """Pairwise RMS displacement on a virtual sphere of radius diameter/2.

    Distance is in diameters. For two transforms the squared rotational
    component is ||R1 - R2||_F²/12. Minimize over object symmetries, keeping
    translations of off-origin symmetries. A continuous axis removes roll
    analytically; use the transformed axis offset as the sphere center.
    This fast proxy is used for shortlisting only, never for MSSD.
    """
    diameter = float(info["diameter"])
    transforms = np.asarray(poses, dtype=float)
    n = len(transforms)
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("Expected a positive, finite object diameter")
    if n == 0:
        return np.empty((0, 0))
    if transforms.shape != (n, 4, 4) or not np.isfinite(transforms).all():
        raise ValueError("Expected N finite 4x4 transforms")
    rot = transforms[:, :3, :3]
    trans = transforms[:, :3, 3]
    axes = info.get("symmetries_continuous", [])
    if len(axes) > 1:
        raise ValueError("Only one continuous axis is supported for T-LESS")
    axis = np.zeros(3)
    offset = np.zeros(3)
    direction = np.zeros((n, 3))
    if axes:
        axis = np.asarray(axes[0]["axis"], dtype=float)
        if (
            axis.shape != (3,)
            or not np.isfinite(axis).all()
            or np.linalg.norm(axis) == 0
        ):
            raise ValueError("Bad symmetry axis")
        axis = axis / np.linalg.norm(axis)
        offset = np.asarray(axes[0]["offset"], dtype=float)
        center = trans + rot @ offset
        direction = rot @ axis
    else:
        center = trans
    best = np.full((n, n), np.inf)
    for sym in [np.eye(4), *info.get("symmetries_discrete", [])]:
        mat = np.reshape(sym, (4, 4))
        rs = rot @ mat[:3, :3]
        cs = trans + rot @ mat[:3, 3]
        if axes:
            cs += rs @ offset
            # Angle between transformed *oriented* axes after removing roll.
            angular = (1 - direction @ (rs @ axis).T) / 3
        else:
            # Chord distance via trace; equivalent to Frobenius for rotations.
            angular = (3 - rot.reshape(n, 9) @ rs.reshape(n, 9).T) / 6
        delta = (center[:, None, :] - cs[None, :, :]) / diameter
        squared = np.einsum("ijk,ijk->ij", delta, delta) + np.maximum(angular, 0)
        np.minimum(best, squared, out=best)
    # Include inverse mappings even if the metadata matrix is slightly rounded.
    best = np.minimum(best, best.T)
    np.fill_diagonal(best, 0)
    return np.sqrt(best)


def _quality(poses, scores, k):
    quality = np.asarray(scores, dtype=float)
    if quality.shape != (len(poses),) or not np.isfinite(quality).all():
        raise ValueError("Need one finite quality score per pose")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Expected a positive integer budget")
    return quality


def select_diverse(poses, scores, info, k, strength):
    """Greedy quality + strength × nearest selected pose novelty in [0, 1]."""
    quality = _quality(poses, scores, k)
    if strength < 0 or not np.isfinite(strength):
        raise ValueError("Expected a finite nonnegative diversity weight")
    n = len(poses)
    if not n or strength == 0:
        return np.argsort(-quality, kind="stable")[:k].tolist()
    distance = pose_distances(poses, info)
    novelty = -np.expm1(-0.5 * (distance / SCALE) ** 2)
    bonus = np.zeros(n)
    selected = []
    for _ in range(min(n, k)):
        # argmax breaks exact ties by the input PPF order.
        index = int(np.argmax(quality + bonus))
        selected.append(index)
        if len(selected) == 1:
            bonus.fill(strength)
        np.minimum(bonus, strength * novelty[index], out=bonus)
        bonus[index] = -np.inf
    return selected


def select_cluster(poses, scores, info, k):
    """Greedy leader clustering, then backfill unused budget in quality order."""
    quality = _quality(poses, scores, k)
    distance = pose_distances(poses, info)
    leaders, followers = [], []
    for i in np.argsort(-quality, kind="stable").tolist():
        if leaders and distance[i, leaders].min() < CLUSTER_RADIUS:
            followers.append(i)
        else:
            leaders.append(i)
    return (leaders + followers)[:k]


def _subset_decision(rec, weights, selected, arm, budget, overhead):
    """Replay the original robust + pre policy with only the shortlist changed."""
    from report import decision

    selected = sorted(selected)
    pool = rec["candidates"]
    subset = rec | {"candidates": [pool[i] for i in selected]}
    row = decision(subset, ["robust", "pre"], "joint", weights, arm, budget)
    if row["rank"] is not None:
        row["rank"] = selected[row["rank"] - 1] + 1
    if arm != "votes5":
        row["seconds"] += sum(
            p["seconds"] + p["score_seconds"]
            for i, c in enumerate(pool)
            if i not in selected
            for p in [c["poses"]["pre"]]
        )
    row["seconds"] += overhead
    return row | {
        "shortlist_ms": 1000 * overhead,
        "refined": len(selected),
        "selected_ppf_ranks": "/".join(str(i + 1) for i in selected),
    }


def _replay(rec, info, weights, grid):
    from time import perf_counter

    initial = [c["poses"]["pre"] for c in rec["candidates"]]
    poses = [p["pose"] for p in initial]
    scores = [float(np.dot(p["features"], weights)) for p in initial]
    count = len(poses)
    methods = {
        "votes5": lambda: list(range(min(count, 5))),
        "joint5": lambda: select_diverse(poses, scores, info, 5, 0),
        "cluster5": lambda: select_cluster(poses, scores, info, 5),
    }
    for strength in grid:
        methods[f"div{strength:g}"] = lambda s=strength: select_diverse(
            poses, scores, info, 5, s
        )
    methods["all20"] = lambda: list(range(count))
    decisions = {}
    for arm, select in methods.items():
        start = perf_counter()
        selected = select()
        overhead = perf_counter() - start
        budget = 20 if arm == "all20" else 5
        decisions[arm] = _subset_decision(rec, weights, selected, arm, budget, overhead)
    return decisions


def _load_panel(name):
    import hashlib

    from sampling import OUT, model_info, read

    root = OUT if name in ("dev", "test") else OUT / name
    split = "dev" if name == "dev" else "test"
    lock = read(root / "primary/locked.json")
    split_file = root / "splits.json"
    if hashlib.sha256(split_file.read_bytes()).hexdigest() != lock["split_hash"]:
        raise ValueError(f"Panel {name} does not match archived split hash")
    if (lock["config"], lock["mode"], lock["weights"]) != (
        "mesh75-s2r5vox",
        "robust",
        [0.6, 0.2, 0.1, 0.1],
    ):
        raise ValueError(f"Unexpected archived policy for {name}")
    rows = read(split_file)[split]
    records = []
    directory = root / "measure" / lock["config"] / "visible"
    for r in rows:
        rec = read(directory / (r["key"] + ".json"))
        if (
            rec["row"] != r
            or rec["config"] != lock["config"]
            or rec["limit"] < 20
            or len(rec["candidates"]) > 20
            or rec["diameter"] != model_info()[str(r["o"])]["diameter"]
        ):
            raise ValueError(f"Incompatible archived measurements for {r['key']}")
        records.append(rec)
    return records, lock, root / "shortlist" / split / "decisions.csv"


def _check_controls(decisions, path):
    import csv

    names = {
        "robust_votes_5": "votes5",
        "robust_score_5": "joint5",
        "robust_votes_20": "all20",
    }
    with path.open() as f:
        archived = {
            (x["key"], names[x["arm"]]): x
            for x in csv.DictReader(f)
            if x["arm"] in names
        }
    if len(archived) != len(decisions) * len(names):
        raise ValueError(f"Incomplete controls in {path}")
    for rows in decisions:
        for arm in names.values():
            row = rows[arm]
            ref = archived[row["key"], arm]
            for key in (
                "rank",
                "stage",
                "selected_ppf_ranks",
                "hit",
                "possible",
                "mssd",
            ):
                value = "" if row[key] is None else str(row[key])
                if value != ref[key]:
                    raise ValueError(f"Control mismatch at {row['key']}, {arm}, {key}")


def _run(name, grid):
    from report import summarize
    from sampling import model_info

    records, lock, path = _load_panel(name)
    decisions = [
        _replay(rec, model_info()[str(rec["row"]["o"])], lock["weights"], grid)
        for rec in records
    ]
    _check_controls(decisions, path)
    summaries = {}
    for arm in decisions[0]:
        group = [g[arm] for g in decisions]
        summaries[arm] = summarize(group) | {
            "mean_refined": float(np.mean([g["refined"] for g in group])),
            "median_shortlist_ms": float(np.median([g["shortlist_ms"] for g in group])),
        }
    return records, decisions, summaries, lock


def _lock(summaries, config):
    # Choose only among nonzero strengths. Keep lambda=0 as a separate control.
    def criterion(s):
        row = summaries[f"div{s:g}"]
        return (-row["hits"], -row["oracle_hits"], row["mean_capped_loss"], s)

    return {
        "strength": min(GRID, key=criterion),
        "grid": list(GRID),
        "scale": SCALE,
        "cluster_radius": CLUSTER_RADIUS,
        "budget": 5,
        "config": config["config"],
        "weights": config["weights"],
        "mode": "robust",
        "rollback": True,
        "development_split": "dev",
        "base_split_hash": config["split_hash"],
        "development_n": summaries["joint5"]["n"],
        "criterion": "max hits, max pool hits, min mean capped MSSD/d, min positive strength",
        "control": "joint5",
    }


def freeze(out):
    from diagnose import save_csv
    from sampling import read, write

    _, decisions, summary, base = _run("dev", GRID)
    policy = _lock(summary, base)
    path = out / "lock.json"
    if path.exists() and read(path) != policy:
        raise ValueError("Frozen policy differs; use a separate output root")
    if not path.exists():
        write(path, policy)
    save_csv(out / "dev" / "summary.csv", list(summary.values()))
    save_csv(out / "dev" / "decisions.csv", [r for d in decisions for r in d.values()])
    print(policy)


def _failure(row, oracle):
    """Exclusive reason under a fixed pre + robust pool of at most 20."""
    if row["hit"]:
        return "hit"
    if row["rank"] is None:
        return "no_ppf"
    if not oracle["possible"]:
        return "no_viable_pose"
    return "final_choice" if row["possible"] else "shortlist"


def _transitions(decisions, arm):
    from robustness import paired_bootstrap

    before = [g["joint5"] for g in decisions]
    after = [g[arm] for g in decisions]
    contrast = paired_bootstrap(before, after)
    pool_interval = paired_bootstrap(
        [x | {"hit": x["possible"]} for x in before],
        [x | {"hit": x["possible"]} for x in after],
    )
    lost = [g for g in decisions if g["joint5"]["hit"] and not g[arm]["hit"]]
    missed = [g for g in decisions if _failure(g["joint5"], g["all20"]) == "shortlist"]
    rescued = sum(g[arm]["hit"] for g in missed)
    gained = sum(not g["joint5"]["hit"] and g[arm]["hit"] for g in decisions)
    assert gained - len(lost) == sum(y["hit"] - x["hit"] for x, y in zip(before, after))
    return contrast | {
        "shortlist_changed": sum(
            x["selected_ppf_ranks"] != y["selected_ppf_ranks"]
            for x, y in zip(before, after)
        ),
        "base_missed": len(missed),
        "pool_recovered": sum(g[arm]["possible"] for g in missed),
        "rescued": rescued,
        "fixed_final_choice": gained - rescued,
        "gains": gained,
        "new_shortlist_failure": sum(not g[arm]["possible"] for g in lost),
        "new_final_failure": sum(g[arm]["possible"] for g in lost),
        "losses": len(lost),
        "net": gained - len(lost),
        "pool_delta_pp": pool_interval["delta_pp"],
        "pool_low": pool_interval["low"],
        "pool_high": pool_interval["high"],
    }


def _symmetry(info):
    if info.get("symmetries_continuous"):
        return "axis"
    return "discrete" if info.get("symmetries_discrete") else "none"


def _base_fields(rec, info):
    r = rec["row"]
    visibility = "low" if r["v"] < 0.5 else "mid" if r["v"] < 0.85 else "high"
    return {
        "key": r["key"],
        "scene": r["s"],
        "image": r["i"],
        "mask_index": r["j"],
        "object": r["o"],
        "symmetry": _symmetry(info),
        "visibility": visibility,
        "visible": r["v"],
        "diameter": rec["diameter"],
        "n_candidates": len(rec["candidates"]),
    }


def _diagnostics(rec, group, info, weights, chosen, strength):
    """Use labels for failure attribution only, after all decisions are made."""
    fields = _base_fields(rec, info)
    threshold = 0.1 * rec["diameter"]
    viable = []
    pool = rec["candidates"]
    scores = [float(np.dot(c["poses"]["pre"]["features"], weights)) for c in pool]
    ranks = np.argsort(np.argsort(-np.asarray(scores), kind="stable")) + 1
    selected = {
        arm: set(map(int, row["selected_ppf_ranks"].split("/")))
        if row["refined"]
        else set()
        for arm, row in group.items()
    }
    joint_ranks = sorted(selected["joint5"])
    distances = pose_distances([c["poses"]["pre"]["pose"] for c in pool], info)
    candidates = []
    for i, c in enumerate(pool, 1):
        a, b = c["poses"]["pre"], c["poses"]["robust"]
        if min(a["error"], b["error"]) < threshold:
            viable.append(i)
        candidates.append(
            {
                "key": fields["key"],
                "ppf_rank": i,
                "votes": c["votes"],
                "joint_rank": ranks[i - 1],
                "pre_score": scores[i - 1],
                "robust_score": float(np.dot(b["features"], weights)),
                "pre_mssd_mm": a["error"],
                "robust_mssd_mm": b["error"],
                "pre_hit": int(a["error"] < threshold),
                "robust_hit": int(b["error"] < threshold),
                "joint_kept": int(i in selected["joint5"]),
                "cluster_kept": int(i in selected["cluster5"]),
                "diverse_kept": int(i in selected[chosen]),
                "nearest_joint_d": min(distances[i - 1, j - 1] for j in joint_ranks),
            }
        )
    assert bool(viable) == bool(group["all20"]["possible"])
    base = group["joint5"]
    # Any candidate whose quality falls below the kth quality by more than
    # lambda cannot beat the best remaining control at any of the first k picks.
    best_quality = max((scores[i - 1] for i in viable), default=None)
    cutoff = min((scores[i - 1] for i in joint_ranks), default=None)
    gap = (
        cutoff - best_quality
        if cutoff is not None and best_quality is not None
        else None
    )
    excluded = gap is not None and gap > strength + 1e-12
    assert not (excluded and group[chosen]["possible"])
    row = fields | {
        "base_failure": _failure(base, group["all20"]),
        "joint_cutoff": cutoff,
        "best_viable_pre_score": best_quality,
        "gap_to_cutoff": gap,
        "excluded_by_bonus_cap": int(excluded) if viable else None,
        "viable_ppf_ranks": "/".join(map(str, viable)),
        "viable_pre_ranks": "/".join(
            str(c["ppf_rank"]) for c in candidates if c["pre_hit"]
        ),
        "viable_robust_ranks": "/".join(
            str(c["ppf_rank"]) for c in candidates if c["robust_hit"]
        ),
        "best_viable_joint_rank": min((ranks[i - 1] for i in viable), default=None),
    }
    for arm, result in group.items():
        assert bool(selected[arm].intersection(viable)) == bool(result["possible"])
        for name in ("selected_ppf_ranks", "possible", "hit", "rank", "stage", "mssd"):
            row[f"{arm}_{name}"] = result[name]
        row[f"{arm}_outcome"] = _failure(result, group["all20"])
    return row, candidates


def _group_deltas(diagnostic, chosen):
    groups = []
    for field in ("symmetry", "visibility", "scene", "object"):
        for level in sorted({r[field] for r in diagnostic}):
            rows = [r for r in diagnostic if r[field] == level]
            baseline = sum(r["joint5_hit"] for r in rows)
            diverse = sum(r[f"{chosen}_hit"] for r in rows)
            missed = [r for r in rows if r["base_failure"] == "shortlist"]
            groups.append(
                {
                    "group": field,
                    "value": level,
                    "n": len(rows),
                    "joint5_hits": baseline,
                    "diverse_hits": diverse,
                    "delta_pp": 100 * (diverse - baseline) / len(rows),
                    "base_missed": len(missed),
                    "pool_recovered": sum(r[f"{chosen}_possible"] for r in missed),
                    "rescued": sum(r[f"{chosen}_hit"] for r in missed),
                    "losses": sum(r["joint5_hit"] > r[f"{chosen}_hit"] for r in rows),
                }
            )
    return groups


def _panel(out, name, policy):
    from diagnose import save_csv
    from sampling import model_info

    strength = policy["strength"]
    chosen = f"div{strength:g}"
    records, decisions, summary, base = _run(name, [strength])
    if base.get("frozen_from", base["split_hash"]) != policy["base_split_hash"]:
        raise ValueError("Prior screening weights differ from locked development split")
    if any(r["row"]["s"] <= 3 for r in records):
        raise ValueError("Panel includes a development scene")
    dest = out / name
    diag, candidates = [], []
    for rec, group in zip(records, decisions):
        row, details = _diagnostics(
            rec,
            group,
            model_info()[str(rec["row"]["o"])],
            base["weights"],
            chosen,
            strength,
        )
        diag.append(row)
        if (
            row["base_failure"] == "shortlist"
            or row["joint5_hit"] != row[f"{chosen}_hit"]
        ):
            candidates.extend(details)
    missed = [r for r in diag if r["base_failure"] == "shortlist"]
    if name == "test":
        counts = tuple(
            sum(r["base_failure"] == reason for r in diag)
            for reason in (
                "hit",
                "no_ppf",
                "no_viable_pose",
                "shortlist",
                "final_choice",
            )
        )
        if counts != (230, 15, 186, 36, 13):
            raise ValueError(f"Archived main split failure partition changed: {counts}")
    changes = [_transitions(decisions, arm) for arm in summary if arm != "joint5"]
    save_csv(dest / "summary.csv", list(summary.values()))
    save_csv(dest / "decisions.csv", [r for d in decisions for r in d.values()])
    save_csv(dest / "contrasts.csv", changes)
    save_csv(dest / "groups.csv", _group_deltas(diag, chosen))
    save_csv(dest / "outcomes.csv", diag)
    save_csv(dest / "missed.csv", missed)
    save_csv(
        dest / "changed.csv", [r for r in diag if r["joint5_hit"] != r[f"{chosen}_hit"]]
    )
    save_csv(dest / "candidate_details.csv", candidates)
    print(name, {a: g["hits"] for a, g in summary.items()})
    return summary, changes, diag


def _report(out, policy, panels):
    """Build a concise, reproducible explanation from per-instance outcomes."""
    import csv

    with (out / "dev/summary.csv").open() as f:
        dev = list(csv.DictReader(f))
    chosen = f"div{policy['strength']:g}"
    labels = {"test": "主测试", "confirm": "复核场景", "holdout": "留出图像"}
    arms = {
        "votes5": "票数前 5",
        "joint5": "联合分前 5",
        "cluster5": "聚类前 5",
        chosen: "多样性前 5",
        "all20": "全部至多 20",
    }
    deltas = [
        next(c for c in changes if c["after"] == chosen)
        for _, changes, _ in panels.values()
    ]
    main, confirm, holdout = deltas
    report = [
        "# 位姿多样性能救回多少漏选实例？",
        "",
        (
            f"**主测试原漏选 {main['base_missed']} 例，最终救回 {main['rescued']} 例。** "
            f"另外修正 {main['fixed_final_choice']} 次最终选择，新增 {main['losses']} 次失败。"
            f"主测试、复核与留出图像的净命中变化分别为 {main['net']:+d}、{confirm['net']:+d}、{holdout['net']:+d} 例。"
            "三个面板的提升幅度不同，复核和留出图像未给出一致的改善证据。"
        ),
        "",
        (
            "本次在原实验的逐候选缓存上回放。每个实例使用已知物体类别、真值可见掩码和相同的 PPF 候选。"
            "预筛只看初始位姿、观测特征与物体对称性。后续都用同一鲁棒 ICP，并在入选候选优化前后按原联合分选出一个结果。"
            "成功要求 CAD MSSD 严格小于直径的 10%，无候选计失败。这里只改变送入 ICP 的候选集合。"
        ),
        "",
        "## 开发集确定参数",
        "",
        (
            "原联合评分依次给 3D 匹配、轮廓 IoU、深度一致性和覆盖率 0.6、0.2、0.1、0.1 的权重。"
            "多样性法先取最高分，此后每次按当前得分加 λ × [1 − exp(−0.5 × (δ / 0.20)²)] 取最大值。"
            "δ 是到已选集合的最小位姿距离，单位为物体直径。平分按 PPF 次序。筛选结束后按原 PPF 次序恢复，最终分数不再加奖励。"
        ),
        "",
        (
            "距离用直径为 d 的虚拟球面位移的均方根除以 d。对绕原点旋转的物体，其平方为平移差平方除以 d² 加上旋转矩阵差的 Frobenius 范数平方除以 12。"
            "离散对称逐个比较所有等价变换并保留偏心旋转的平移，连续轴对称比较轴的朝向和轴上参考点，忽略绕轴转角。"
            "它是筛选用的快速近似。聚类对照按分数从高到低建立簇，距已有中心小于 0.15d 归入旧簇，每簇保留最高分，不满预算时按分数补齐。"
        ),
        "",
        "| 开发集 100 例 | 命中 | 候选池含合格解 |",
        "|---|---:|---:|",
    ]
    for row in dev:
        label = row["arm"]
        label = "多样性 λ=" + label[3:] if label.startswith("div") else arms[label]
        report.append(f"| {label} | {row['hits']} | {row['oracle_hits']} |")
    report.extend(
        [
            "",
            f"只在开发集的四个非零 λ 中按最终命中数、候选池含合格解的实例数、较小平均截断误差和较小 λ 依序选优。锁定 λ={policy['strength']:g} 后不再调整。λ=0 始终保留为联合分对照。",
            "",
            "## 三组旧数据回放",
            "",
            "| 数据 | 策略 | 命中 | 召回率 | 候选池含合格解 | MSSD 中位数 (mm) | 预计耗时中位数 (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, (summary, _, _) in panels.items():
        for a, x in summary.items():
            report.append(
                f"| {labels[name]} | {arms[a]} | {x['hits']}/{x['n']} | {x['recall']:.2%} | "
                f"{x['oracle_hits']} | {x['median_mssd']:.2f} | {x['median_s']:.3f} |"
            )
    report.extend(
        [
            "",
            (
                "耗时用原始缓存中的 PPF、ICP 与评分分项加本轮筛选函数耗时估算，不包含离线训练、读盘或真值评估。"
                "同一策略的候选组合会改变迭代成本，毫秒级差异不宜据此判断端到端提速。MSSD 中位数仅统计返回了位姿的实例。"
            ),
            "",
            (
                "下表各行均以联合分前 5 为参照。漏选指全部候选优化前后有合格解，联合分前 5 的候选池中却没有。"
                "“重新入选”指至少一个合格解重新出现在候选池，“救回”还要求最终选中合格位姿。新增失败包括候选被剔除和最终评分选错。"
            ),
            "",
            "| 数据 | 策略 | 重新入选/原漏选 | 救回 | 另修正最终选择 | 新增失败 | 净增 | 召回变化及 95% 区间（百分点） |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, (_, changes, _) in panels.items():
        for row in changes:
            report.append(
                f"| {labels[name]} | {arms[row['after']]} | {row['pool_recovered']}/{row['base_missed']} | "
                f"{row['rescued']} | {row['fixed_final_choice']} | {row['losses']} | {row['net']:+d} | "
                f"{row['delta_pp']:+.2f} [{row['low']:.2f}, {row['high']:.2f}] |"
            )
    _, _, diag = panels["test"]
    missed = [x for x in diag if x["base_failure"] == "shortlist"]
    capped = [x for x in missed if x["excluded_by_bonus_cap"]]
    post_only = [x for x in missed if not x["viable_pre_ranks"]]
    near = [x for x in missed if x["best_viable_joint_rank"] <= 10]
    report.extend(
        [
            "",
            (
                "按同一实例配对，以场景为簇重抽 10,000 次，保留整簇内所有实例，报告召回率差的百分位区间。"
                "主测试 12 个场景、复核仅 5 个场景。留出图像来自这 17 个场景的其他帧。三批记录在上一轮都已分析，区间作描述性参考。"
            ),
            "",
            "## 36 个漏选实例与新增失败",
            "",
            f"- {len(post_only)}/{len(missed)} 例只有优化后才存在合格解。按初始联合分，{len(near)}/{len(missed)} 例中最佳可行候选排在第 6–10 名。",
            (
                f"- 每一轮仍有至少一个原前五候选可选，而多样性奖励上限为 {policy['strength']:g}。"
                f"有 {len(capped)}/{len(missed)} 例中全部可行候选的初始分都比原第 5 名低得更多，因此它们不可能被这版奖励机制选中。"
            ),
            "- 下表只列主测试中最终达标状态改变的实例。编号为场景、图像、掩码索引。候选名次按 PPF 计，误差为最终位姿的 MSSD。",
            "",
            "| 实例 | 物体 | 变化 | 旧→新候选 | 旧→新误差 (mm) | 达标阈值 (mm) |",
            "|---|---:|---|---|---|---:|",
        ]
    )
    status = {
        "shortlist": "救回漏选",
        "final_choice": "修正最终选择",
        "hit": "新增失败",
    }
    for r in diag:
        if r["joint5_hit"] != r[f"{chosen}_hit"]:
            report.append(
                f"| {r['key']} | {r['object']} | {status[r['base_failure']]} | "
                f"{r['joint5_rank']}→{r[f'{chosen}_rank']} | {r['joint5_mssd']:.2f}→{r[f'{chosen}_mssd']:.2f} | "
                f"{0.1 * r['diameter']:.2f} |"
            )
    report.extend(
        [
            "",
            (
                f"主测试新增失败中，{main['new_shortlist_failure']} 例在筛选后丢失全部合格解，"
                f"{main['new_final_failure']} 例仍保留合格解却在最终评分时选错。"
                "建议保留 λ=0 作对照，继续测试短程 ICP 能否更早识别那些初始分偏低但优化后可达标的候选。"
            ),
            "",
            "## 复算和查表",
            "",
            (
                "在 ppf_icp 目录激活实验环境。将 RELIABILITY_OUT 指向旧测量归档解压后的目录，"
                "其中应有 splits.json、measure、primary、shortlist、confirm、holdout。TLESS_ROOT 指向含 models_cad 的数据目录。"
                "NEXT_ROOT 默认为 results/research2，输出写入其下的 diversity。复算使用已存档的原始观测分项，未重新运行 PPF 或 ICP。"
            ),
            "",
            "```bash",
            "export PYTHONPATH=src:experiments OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
            "python experiments/diversity.py --step freeze",
            "python experiments/diversity.py --step evaluate",
            "python -m pytest -q tests/test_diversity.py",
            "```",
            "",
            (
                "三个评估面板各包含 summary.csv、decisions.csv 和 contrasts.csv。逐实例归因见 outcomes.csv，"
                "原漏选见 missed.csv，命中状态变化见 changed.csv。candidate_details.csv 列出原漏选与多样性改变命中状态的全部候选，"
                "其中 joint_rank 为初始联合分名次，nearest_joint_d 为距原前五最近的归一化位姿距离。groups.csv 按对称性、可见度、物体和场景分组。"
            ),
        ]
    )
    (out / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def evaluate(out):
    from sampling import read

    policy = read(out / "lock.json")
    # Verify dev-only parameter selection before opening other panels.
    _, _, summary, base = _run("dev", GRID)
    if _lock(summary, base) != policy:
        raise ValueError("Dev-only selection does not reproduce the frozen policy")
    panels = {n: _panel(out, n, policy) for n in ("test", "confirm", "holdout")}
    _report(out, policy, panels)


if __name__ == "__main__":
    import argparse
    import os
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["freeze", "evaluate"], required=True)
    args = parser.parse_args()
    root = Path(os.getenv("NEXT_ROOT", "results/research2")) / "diversity"
    (freeze if args.step == "freeze" else evaluate)(root)
