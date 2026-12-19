"""Replay a dev-locked 5→20 candidate policy on archived visible measurements.

Run --freeze before --evaluate. The latter never re-fits a threshold.
"""

import argparse
import hashlib
from math import fsum

import numpy as np
from diagnose import save_csv
from report import FEATURES, decision, read_lock
from robustness import paired_bootstrap
from sampling import OUT, read, write

DEST = OUT / "early_exit"
PRIMARY = OUT / "primary/locked.json"
CONFIG = "mesh75-s2r5vox"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(rec, weights):
    """The fixed policies use identical prefix order and tie-breaking as arm G."""
    options = []
    for k in (5, 20):
        prefix = rec["candidates"][:k]
        row = decision(
            rec | {"candidates": prefix},
            ["robust", "pre"],
            "joint",
            weights,
            f"fixed{k}",
            k,
        )
        row["count"] = len(prefix)
        row["score"] = None
        if prefix:
            item = prefix[row["rank"] - 1]["poses"][row["stage"]]
            row["score"] = float(np.dot(item["features"], weights))
        options.append(row)
    return tuple(options)


def adaptive(pair, threshold):
    """Only the first five scores decide whether to process the remaining ranks.

    If no further candidate exists, report no early exit and no savings.
    """
    first, all_rows = pair
    stop = all_rows["count"] > 5 and first["score"] >= threshold
    return (first if stop else all_rows) | {"arm": "adaptive", "stop": int(stop)}


def hits(rows):
    return sum(x["hit"] for x in rows)


def total(rows):
    return fsum(x["seconds"] for x in rows)


def fit(pairs):
    """Maximize dev time saved, allowing at most one net hit lost vs fixed 20."""
    full = [b for _, b in pairs]
    grid = []
    for i in range(102):  # 1.01 forces fixed 20 even for a perfect score.
        threshold = i / 100
        selected = [adaptive(p, threshold) for p in pairs]
        grid.append(
            {
                "threshold": threshold,
                "n": len(pairs),
                "hits20": hits(full),
                "hits": hits(selected),
                "eligible": int(hits(selected) >= hits(full) - 1),
                "stops": sum(x["stop"] for x in selected),
                "seconds_saved": total(full) - total(selected),
            }
        )
    best = max(
        (x for x in grid if x["eligible"]),
        key=lambda x: (x["seconds_saved"], x["hits"], x["threshold"]),
    )
    return best, grid


def load(root, split, weights, n, scenes):
    rows = read(root / "splits.json")[split]
    if (
        len({r["key"] for r in rows}) != n
        or len(rows) != n
        or {r["s"] for r in rows} != set(scenes)
    ):
        raise ValueError(f"Unexpected panel in {root}/{split}")
    pairs = []
    for row in rows:
        path = root / "measure" / CONFIG / "visible" / (row["key"] + ".json")
        rec = read(path)
        if rec["row"] != row or rec["config"] != CONFIG or rec["limit"] < 20:
            raise ValueError(f"Mismatched or incomplete record: {path}")
        pairs.append(replay(rec, weights))
    return pairs


def freeze():
    if (DEST / "locked.json").exists():
        raise FileExistsError("Use --evaluate for an existing lock")
    primary = read_lock(PRIMARY)
    if (primary["config"], primary["mode"], tuple(primary["features"])) != (
        CONFIG,
        "robust",
        FEATURES,
    ):
        raise ValueError("Unexpected primary config")
    dev = load(OUT, "dev", primary["weights"], 100, range(1, 4))
    best, grid = fit(dev)
    save_csv(DEST / "dev_grid.csv", grid)
    lock = {
        "dev": best,
        "primary": primary,
        "primary_hash": sha(PRIMARY),
        "grid_hash": sha(DEST / "dev_grid.csv"),
        "rule": "stop iff more than 5 available and max joint score in prefix 5 >= threshold",
        "grid": "0.00 through 1.01 in 0.01 steps",
        "optimization": "dev net loss <= 1, maximize seconds saved, then hits, then threshold",
    }
    write(DEST / "locked.json", lock)
    print("Dev only, frozen:", best)


def summarize(rows, full):
    n = len(rows)
    return {
        "arm": rows[0]["arm"],
        "n": n,
        "hits": hits(rows),
        "recall": hits(rows) / n,
        "no_proposal": sum(x["count"] == 0 for x in rows),
        "mean_candidates": sum(x["count"] for x in rows) / n,
        "mean_ms": total(rows) * 1000 / n,
        "median_ms": float(np.median([x["seconds"] for x in rows])) * 1000,
        "time_saved_pct_vs20": 100 * (1 - total(rows) / total(full)),
        "early_stops": sum(x.get("stop", 0) for x in rows),
        "lost_vs20": sum(x["hit"] < y["hit"] for x, y in zip(rows, full)),
        "gained_vs20": sum(x["hit"] > y["hit"] for x, y in zip(rows, full)),
    }


def contrast(before, after):
    """Paired cluster bootstrap. Same scene draws for recall (pp) and mean time (ms)."""
    stats = paired_bootstrap(before, after)
    scenes = sorted({x["scene"] for x in before})
    counts = np.zeros(len(scenes))
    diffs = np.zeros(len(scenes))
    for x, y in zip(before, after):
        j = scenes.index(x["scene"])
        counts[j] += 1
        diffs[j] += 1000 * (y["seconds"] - x["seconds"])
    picks = np.random.default_rng(261211).integers(
        len(scenes), size=(10000, len(scenes))
    )
    boot = diffs[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return stats | {"delta_ms": diffs.sum() / counts.sum(), "low_ms": lo, "high_ms": hi}


def evaluate():
    lock = read(DEST / "locked.json")
    if (
        sha(PRIMARY) != lock["primary_hash"]
        or sha(DEST / "dev_grid.csv") != lock["grid_hash"]
        or read_lock(PRIMARY) != lock["primary"]
    ):
        raise ValueError("Frozen inputs changed")
    primary = lock["primary"]
    confirm = OUT / "confirm"
    extra = read(confirm / "primary/locked.json")
    if extra != primary | {
        "frozen_from": primary["split_hash"],
        "split_hash": sha(confirm / "splits.json"),
    }:
        raise ValueError("Confirmation panel does not match frozen config")
    summary, comparisons, predictions, by_scene = [], [], [], []
    for panel, root, split, n, scenes in [
        ("dev", OUT, "dev", 100, range(1, 4)),
        ("test", OUT, "test", 480, range(4, 16)),
        ("confirm", confirm, "test", 400, range(16, 21)),
    ]:
        pairs = load(root, split, primary["weights"], n, scenes)
        first, full = zip(*pairs)
        early = [adaptive(pair, lock["dev"]["threshold"]) for pair in pairs]
        for rows in (first, early, full):
            summary.append({"panel": panel} | summarize(rows, full))
            for scene in scenes:
                subset = [x for x in rows if x["scene"] == scene]
                base = [x for x in full if x["scene"] == scene]
                by_scene.append(
                    {"panel": panel, "scene": scene} | summarize(subset, base)
                )
        for baseline in (first, full):
            comparisons.append({"panel": panel} | contrast(baseline, early))
        for a, b, e in zip(first, full, early):
            predictions.append(
                {
                    "panel": panel,
                    "key": a["key"],
                    "scene": a["scene"],
                    "object": a["object"],
                    "score5": a["score"],
                    "available": b["count"],
                    "processed": e["count"],
                    "stop": e["stop"],
                    "false_stop": int(e["hit"] < b["hit"]),
                    **{
                        f"{field}_{x['arm']}": x[field]
                        for x in (a, e, b)
                        for field in ("hit", "rank", "stage", "mssd", "seconds")
                    },
                }
            )
    for name, rows in [
        ("summary", summary),
        ("paired", comparisons),
        ("predictions", predictions),
        ("by_scene", by_scene),
    ]:
        save_csv(DEST / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        evaluate()
