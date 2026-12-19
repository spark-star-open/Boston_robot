"""Vary only the ranking signal before ICP. Keep final verification fixed."""

import numpy as np
from diagnose import save_csv
from report import FEATURES, decision, load_measure, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, read
from shortlist import indices


def rank(rec, name, weights, final):
    pool = rec["candidates"]
    selected = indices(
        [p["poses"]["pre"]["features"] for p in pool], weights, 5, "score"
    )
    subset = rec | {"candidates": [pool[i] for i in selected]}
    result = decision(subset, ["robust", "pre"], "joint", final, name, 5)
    if result["rank"] is not None:
        result["rank"] = selected[result["rank"] - 1] + 1
    result["seconds"] += sum(
        c["poses"]["pre"]["seconds"] + c["poses"]["pre"]["score_seconds"]
        for j, c in enumerate(pool)
        if j not in selected
    )
    return result


if __name__ == "__main__":
    lock = read_lock(OUT / "primary/locked.json")
    groups = {}
    for r in read(OUT / "splits.json")["test"]:
        rec = load_measure(r, lock["config"], "visible", 20)
        for name, w in [
            ("joint", lock["weights"]),
            ("equal", [0.25] * 4),
            *zip(FEATURES, np.eye(4)),
        ]:
            groups.setdefault(name, []).append(rank(rec, name, w, lock["weights"]))
    save_csv(OUT / "components/summary.csv", [summarize(g) for g in groups.values()])
    save_csv(
        OUT / "components/contrasts.csv",
        [
            paired_bootstrap(g, groups["joint"])
            for k, g in groups.items()
            if k != "joint"
        ],
    )
    save_csv(OUT / "components/decisions.csv", [r for g in groups.values() for r in g])
