"""Select which PPF poses to refine, with no access to refined states or labels."""

import argparse

import numpy as np
from diagnose import save_csv
from report import decision, load_measure, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, read


def indices(initial_features, weights, k, rule):
    """Return zero-based positions in PPF order, using only pre-ICP observations."""
    if rule not in ("votes", "score", "hybrid") or k < 1:
        raise ValueError("Invalid strategy or budget")
    n = len(initial_features)
    keep = {"votes": k, "score": 0, "hybrid": k // 2}[rule]
    occupied = list(range(min(n, keep)))
    rest = sorted(
        range(keep, n), key=lambda i: -float(np.dot(initial_features[i], weights))
    )
    return sorted(occupied + rest[: k - keep])


def pick(rec, weights, mode, k, rule):
    pool = rec["candidates"]
    selected = indices([p["poses"]["pre"]["features"] for p in pool], weights, k, rule)
    subset = rec | {"candidates": [pool[i] for i in selected]}
    result = decision(subset, [mode, "pre"], "joint", weights, f"{mode}_{rule}_{k}", k)
    if rule != "votes":
        result["seconds"] += sum(
            pose["seconds"] + pose["score_seconds"]
            for i, p in enumerate(pool)
            if i not in selected
            for pose in [p["poses"]["pre"]]
        )
    if result["rank"] is not None:
        result["rank"] = selected[result["rank"] - 1] + 1
    result["refined"] = len(selected)
    result["selected_ppf_ranks"] = "/".join(str(i + 1) for i in selected)
    return result


def main(split):
    rows = read(OUT / "splits.json")[split]
    lock = read_lock(OUT / "primary/locked.json")
    groups = {}
    for r in rows:
        rec = load_measure(r, lock["config"], "visible", 20)
        for m in ["robust", "zbuf"]:
            for k in [1, 5, 10, 20]:
                rules = ["votes"]
                if k < 20:
                    rules.append("score")
                if k in (5, 10):
                    rules.append("hybrid")
                for strategy in rules:
                    result = pick(rec, lock["weights"], m, k, strategy)
                    groups.setdefault(result["arm"], []).append(result)
    out = OUT / "shortlist" / split
    save_csv(
        out / "summary.csv",
        [
            summarize(g)
            | {
                "mean_s": np.mean([x["seconds"] for x in g]),
                "mean_refined": np.mean([x["refined"] for x in g]),
            }
            for g in groups.values()
        ],
    )
    save_csv(out / "decisions.csv", [r for g in groups.values() for r in g])
    pairs = []
    for name, group in groups.items():
        m, strategy, k = name.split("_")
        if strategy != "votes":
            for ref in [k, 20]:
                pairs.append(paired_bootstrap(groups[f"{m}_votes_{ref}"], group))
    save_csv(out / "contrasts.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    main(parser.parse_args().split)
