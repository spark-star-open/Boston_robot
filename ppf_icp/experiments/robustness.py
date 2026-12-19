"""Paired by frame, with cluster bootstrap over scenes, and fixed K sensitivity."""

import argparse
import csv
from pathlib import Path

import numpy as np
from diagnose import save_csv
from report import decision, load_measure, read_lock, summarize
from sampling import OUT, read


def paired_bootstrap(a, b, draws=10000):
    """Paired recall difference in percentage points. Resample whole scenes."""
    if (
        not a
        or len(a) != len(b)
        or any((x["key"], x["scene"]) != (y["key"], y["scene"]) for x, y in zip(a, b))
    ):
        raise ValueError("Pairs must be aligned, nonempty instances")
    scenes = sorted({x["scene"] for x in a})
    size = np.zeros(len(scenes))
    gain = np.zeros(len(scenes))
    for x, y in zip(a, b):
        i = scenes.index(x["scene"])
        size[i] += 1
        gain[i] += int(y["hit"]) - int(x["hit"])
    picks = np.random.default_rng(261211).integers(
        0, len(scenes), size=(draws, len(scenes))
    )
    values = 100 * gain[picks].sum(axis=1) / size[picks].sum(axis=1)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {
        "before": a[0]["arm"],
        "after": b[0]["arm"],
        "scenes": len(scenes),
        "n": len(a),
        "delta_pp": 100 * gain.sum() / size.sum(),
        "low": lo,
        "high": hi,
        "scenes_up": int(sum(gain > 0)),
        "scenes_down": int(sum(gain < 0)),
    }


def sensitivity(rec, lock):
    w, mode = lock["weights"], lock["mode"]
    decisions = []
    for k in [1, 5, 10, 20]:
        sample = rec | {"candidates": rec["candidates"][:k]}
        for label, modes in [
            ("pre", ["pre"]),
            ("post", [mode]),
            ("rollback", [mode, "pre"]),
        ]:
            decisions.append(decision(sample, modes, "joint", w, f"{label}{k}", k))
    return decisions


def analysis(lockfile, split):
    lock = read_lock(lockfile)
    rows = read(OUT / "splits.json")[split]
    records = [load_measure(r, lock["config"], "visible", 20) for r in rows]
    output = lockfile.parent / split
    output.mkdir(exist_ok=True, parents=True)
    groups = list(zip(*(sensitivity(rec, lock) for rec in records)))
    save_csv(output / "k_summary.csv", [summarize(group) for group in groups])
    save_csv(output / "k_decisions.csv", [r for group in groups for r in group])
    pairs: list[tuple] = [(groups[i], groups[i + 1]) for i in (1, 4, 7, 10)] + [
        (groups[5], groups[-1])
    ]
    with (output / "predictions.csv").open() as f:
        result = list(csv.DictReader(f))
    arms = {
        a: [r for r in result if r["arm"] == a]
        for a in ("A", "B", "C", "D", "E", "F", "G", "equal", "pre_only")
    }
    pairs.extend(
        (arms[a], arms[b])
        for a, b in [
            ("A", "B"),
            ("C", "D"),
            ("D", "E"),
            ("E", "F"),
            ("F", "G"),
            ("C", "G"),
            ("equal", "G"),
            ("pre_only", "G"),
        ]
    )
    assert [int(r["hit"]) for r in arms["G"]] == [r["hit"] for r in groups[5]]
    save_csv(output / "scene_bootstrap.csv", [paired_bootstrap(a, b) for a, b in pairs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, default=OUT / "primary/locked.json")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    analysis(args.lock, args.split)
