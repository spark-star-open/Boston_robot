"""Frozen schedule comparison. Selection has access only to observed scores."""

import csv
import json

import numpy as np
from measure_tracks import HISTORY, OUT, rows

# (number of candidates, additional iterations). Earlier stages count toward the cap.
PRIMARY = "T10x4"
SPLITS = {
    "T8x6": ((8, 6), (4, 13)),
    PRIMARY: ((10, 4), (4, 15)),
    "T12x3": ((12, 3), (4, 16)),
    "T16x2": ((16, 2), (4, 17)),
    "T20x2": ((20, 2), (3, 20)),
    "T10x2": ((10, 2), (5, 16)),
    "T10x6": ((10, 6), (4, 10)),
    "Three": ((12, 2), (6, 4), (4, 13)),
}
PLANS = {
    "C": ((5, 20),),
    **SPLITS,
    "P": ((10, 3), (4, 17)),
    "S10": ((10, 20),),
    "G": ((20, 20),),
}
SEED = 261219
DRAWS = 10000


def cap(plan):
    return sum(n * extra for n, extra in plan)


def allocate(initial, plan, advance):
    """advance(index, start, end) returns only the new observed score.
    Order is stable by PPF ID, not by any geometric ground truth.
    """
    keep = list(range(len(initial)))
    quality = dict(enumerate(initial))
    stage_ids = []
    start = 0
    for slots, extra in plan:
        keep = sorted(sorted(keep, key=lambda i: (-quality[i], i))[:slots])
        stage_ids.append(keep)
        end = start + extra
        current = {i: advance(i, start, end) for i in keep}
        quality = {i: current[i] + (current[i] - initial[i]) for i in keep}
        start = end
    if not keep:
        return stage_ids, None, None
    options = [(current[i], True, -i) for i in keep] + [
        (initial[i], False, -i) for i in keep
    ]
    _, post, neg = max(options)
    return stage_ids, -neg, start if post else 0


def replay(row, arm, tracks, attempts, diameter):
    plan = PLANS[arm]
    scores, errors = tracks[:, :, 0], tracks[:, :, 1]
    ids, selected, t = allocate(scores[:, 0], plan, lambda i, a, b: scores[i, b])
    # A new invocation after an earlier convergence check takes one check to stop again.
    begin = used = allowed = 0
    for group, (_, extra) in zip(ids, plan, strict=True):
        used += sum(min(extra, max(1, int(attempts[i]) - begin)) for i in group)
        allowed += len(group) * extra
        begin += extra
    assert used <= allowed <= cap(plan)
    e = None if selected is None else float(errors[selected, t])
    possible = any(errors[i, d] < diameter * 0.1 for i in ids[-1] for d in (0, begin))
    return {
        "key": row["key"],
        "scene": row["s"],
        "object": row["o"],
        "visible": row["v"],
        "arm": arm,
        "stages": "|".join("/".join(str(i + 1) for i in g) for g in ids),
        "rank": "" if selected is None else selected + 1,
        "stage": "" if selected is None else ("post" if t else "pre"),
        "mssd": "" if e is None else e,
        "hit": int(e is not None and e < diameter * 0.1),
        "possible": int(possible),
        "cap": cap(plan),
        "available": allowed,
        "attempted": used,
        "scores": len(tracks) + sum(map(len, ids)),
    }


def write(name, items):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def read_ref():
    with (HISTORY / "progress/test/outcomes.csv").open() as f:
        ref = {
            (r["key"], r["arm"]): r
            for r in csv.DictReader(f)
            if r["arm"] in ("C", "P", "S10", "G")
        }
    assert len(ref) == 480 * 4
    return ref


def validate_record(out, expected):
    for k in ("rank", "stage", "hit", "possible"):
        if str(out[k]) != expected[k]:
            raise ValueError((out, k, expected[k]))
    if out["stages"].split("|")[-1] != expected["kept"]:
        raise ValueError((out, expected["kept"]))
    if out["mssd"] != "" and abs(out["mssd"] - float(expected["mssd"])) > 1e-7:
        raise ValueError((out, expected["mssd"]))


def summarize(records):
    groups, idx = np.unique([r["scene"] for r in records["C"]], return_inverse=True)
    assert groups.tolist() == list(range(4, 16))
    draws = np.random.default_rng(SEED).integers(len(groups), size=(DRAWS, len(groups)))
    denom = np.bincount(idx)[draws].sum(axis=1)
    hits = {a: np.array([v["hit"] for v in vs]) for a, vs in records.items()}
    summary, paired, strata = [], [], []
    for a, vs in records.items():
        values = hits[a]
        stats = {
            "arm": a,
            "plan": " + ".join(f"{n}×{t}" for n, t in PLANS[a]),
            "cap": cap(PLANS[a]),
            "n": len(values),
            "hits": values.sum(),
            "recall": values.mean(),
            "possible": sum(v["possible"] for v in vs),
            "mean_attempts": np.mean([v["attempted"] for v in vs]),
            "mean_scores": np.mean([v["scores"] for v in vs]),
        }
        for b in ("C", PRIMARY, "P"):
            diff = values - hits[b]
            totals = np.bincount(idx, weights=diff)
            lo, hi = np.quantile(
                100 * totals[draws].sum(axis=1) / denom, [0.025, 0.975]
            )
            contrast = {
                "gained": (diff > 0).sum(),
                "lost": (diff < 0).sum(),
                "net": diff.sum(),
                "delta_pp": 100 * diff.mean(),
                "low_pp": lo,
                "high_pp": hi,
            }
            if b == "C":
                stats.update(contrast)
            if a != b:
                paired.append(dict(arm=a, base=b, **contrast))
        summary.append(stats)
        for group, l, h in (
            ("severe", 0.1, 0.5),
            ("medium", 0.5, 0.85),
            ("high", 0.85, 1.01),
        ):
            mask = np.array([l <= v["visible"] < h for v in vs])
            strata.append(
                {
                    "arm": a,
                    "visibility": group,
                    "n": mask.sum(),
                    "hits": values[mask].sum(),
                    "recall": values[mask].mean(),
                    "net_vs_C": (values - hits["C"])[mask].sum(),
                }
            )
    write("summary.csv", summary)
    write("paired.csv", paired)
    write("visibility.csv", strata)


def primary_diagnostics(records):
    by_scene = []
    transitions = []
    for c, new in zip(records["C"], records[PRIMARY], strict=True):
        assert c["key"] == new["key"]
        if c["hit"] == new["hit"]:
            continue
        trials, kept = new["stages"].split("|")
        transitions.append(
            {
                "key": c["key"],
                "scene": c["scene"],
                "change": new["hit"] - c["hit"],
                "C_kept": c["stages"],
                "trial": trials,
                "finalists": kept,
                "C_rank": c["rank"],
                "new_rank": new["rank"],
                "new_rank_in_C": int(str(new["rank"]) in c["stages"].split("/")),
                "C_rank_still_kept": int(str(c["rank"]) in kept.split("/")),
                "C_mssd": c["mssd"],
                "new_mssd": new["mssd"],
            }
        )
    for scene in sorted({r["scene"] for r in records["C"]}):
        old = [r["hit"] for r in records["C"] if r["scene"] == scene]
        new_hits = [r["hit"] for r in records[PRIMARY] if r["scene"] == scene]
        by_scene.append(
            {
                "scene": scene,
                "n": len(old),
                "C": sum(old),
                PRIMARY: sum(new_hits),
                "net": sum(new_hits) - sum(old),
            }
        )
    write("primary_changes.csv", transitions)
    write("primary_scenes.csv", by_scene)


def run():
    ref = read_ref()
    records = {a: [] for a in PLANS}
    assert all(cap(p) == 100 for p in SPLITS.values())
    for row in rows():
        with np.load(OUT / "traces" / (row["key"] + ".npz")) as arc:
            tracks, attempts, diameter = (
                arc["tracks"],
                arc["attempts"],
                float(arc["diameter"]),
            )
        for arm in PLANS:
            out = replay(row, arm, tracks, attempts, diameter)
            if (row["key"], arm) in ref:
                validate_record(out, ref[row["key"], arm])
            records[arm].append(out)
    write("outcomes.csv", [r for g in records.values() for r in g])
    summarize(records)
    primary_diagnostics(records)
    audit = {
        "seed": SEED,
        "draws": DRAWS,
        "primary": PRIMARY,
        "plans": PLANS,
        "reference_rows_matched": len(ref),
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print((OUT / "summary.csv").read_text())


if __name__ == "__main__":
    run()
