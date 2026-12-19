"""Diagnostic subgroups, using annotations only after the predictions are fixed."""

import csv
from collections import defaultdict

import numpy as np
from diagnose import save_csv
from sampling import OUT, model_info, read


def labels(r, info, development, primary):
    yield ("all", "all")
    obj = int(r["object"])
    yield ("object", str(obj))
    yield ("scene", str(r["scene"]))
    yield ("dev_identity", "seen" if obj in development else "new")
    yield ("main_identity", "seen" if obj in primary else "new")
    yield (
        "symmetry",
        "continuous"
        if info.get("symmetries_continuous")
        else "discrete"
        if info.get("symmetries_discrete")
        else "none",
    )
    visible = float(r["visible"])
    yield (
        "visibility",
        "low" if visible < 0.5 else "medium" if visible < 0.85 else "high",
    )
    yield ("depth_support", "low" if float(r["valid"]) < 0.9 else "high")


def errors(rows):
    n = len(rows)
    missing = sum(not r["mssd"] for r in rows)
    possible = sum(int(r["possible"]) for r in rows)
    hits = sum(int(r["hit"]) for r in rows)
    if not 0 <= hits <= possible <= n - missing:
        raise ValueError("Impossible error decomposition")
    valid = [float(r["mssd"]) for r in rows if r["mssd"]]
    return {
        "n": n,
        "hits": hits,
        "recall": hits / n,
        "no_output": missing,
        "all_failed": n - missing - possible,
        "selection_failed": possible - hits,
        "oracle_hits": possible,
        "median_mssd": np.median(valid) if valid else None,
    }


def slices():
    plan = read(OUT / "splits.json")
    dev, primary = ({r["o"] for r in plan[key]} for key in ["dev", "test"])
    table = []
    for panel, where in [
        ("test", OUT),
        ("confirm", OUT / "confirm"),
        ("holdout", OUT / "holdout"),
    ]:
        groups = defaultdict(list)
        with (where / "shortlist/test/decisions.csv").open() as f:
            for r in csv.DictReader(f):
                for kind, label in labels(r, model_info()[r["object"]], dev, primary):
                    groups[(kind, label, r["arm"])].append(r)
        for (dim, group, arm), rows in groups.items():
            table.append(
                {"panel": panel, "dimension": dim, "label": group, "arm": arm}
                | errors(rows)
            )
    save_csv(OUT / "subgroups.csv", table)


if __name__ == "__main__":
    slices()
