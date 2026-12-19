"""Lock development weights and score paired arms without oracle decisions."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from diagnose import save_csv
from evaluate import MODES, OLD, result_path
from sampling import OUT, read, write

FEATURES = ("3d", "iou", "depth", "coverage")
MAIN = "ABCDEFG"


def load_measure(r, cfg, kind, top=5):
    record = read(result_path(r, cfg, kind))
    assert record["row"] == r and record["config"] == cfg and record["limit"] >= top
    return record | {"candidates": record["candidates"][:top]}


def pool(rec, modes):
    return [
        (i, p, c["poses"][p]) for p in modes for i, c in enumerate(rec["candidates"], 1)
    ]


def fit_weights(records, mode):
    # Fit on development only. Strictly positive weights, search in 10% steps.
    # Shared objective across post-only and pre/post, with the exact same
    # weights then used to isolate the effect of enabling rollback.
    W = np.array([w for w in product(range(1, 8), repeat=4) if sum(w) == 10]) / 10.0
    W = np.vstack([np.full(4, 0.25), W])
    hits = np.zeros(len(W), int)
    costs = np.zeros(len(W))
    for rec in records:
        for modes in [[mode], [mode, "pre"]]:
            group = pool(rec, modes)
            if not group:
                costs += 1.0
                continue
            pred = np.array([c["features"] for _, _, c in group]) @ W.T
            errors = np.array([c["error"] / rec["diameter"] for _, _, c in group])
            loss = errors[pred.argmax(axis=0)]
            hits += loss < 0.1
            costs += np.minimum(loss, 1)
    i = min(
        range(len(W)), key=lambda i: (-hits[i], costs[i], np.linalg.norm(W[i] - 0.25))
    )
    return W[i].tolist(), [
        dict(zip(FEATURES, w)) | {"hits": h, "cost": c}
        for w, h, c in zip(W, hits, costs)
    ]


def select(group, strategy, weights):
    if strategy == "first":
        return group[0]
    if strategy == "fitness":
        return max(group, key=lambda v: (v[2]["fitness"], -v[2]["rmse"]))
    if strategy == "joint":
        return max(group, key=lambda v: float(np.dot(v[2]["features"], weights)))
    raise ValueError(strategy)


def decision(rec, modes, strategy, weights, arm, top=5):
    group = pool(rec, modes)
    r = rec["row"]
    diameter = rec["diameter"]
    seconds = rec["match"] + rec.get("init", 0.0)
    if strategy == "joint":
        seconds += rec.get("verify_init", 0.0)
    for _, name, item in group:
        seconds += item["seconds"]
        if strategy == "joint":
            seconds += item["score_seconds"]
    if group:
        rank, p, chosen = select(group, strategy, weights)
        e = chosen["error"]
        ideal = min(x["error"] for _, _, x in group)
        tr = chosen["translation"]
    else:
        rank = p = e = ideal = tr = None
    return {
        "key": r["key"],
        "scene": r["s"],
        "object": r["o"],
        "visible": r["v"],
        "valid": r["valid_fraction"],
        "arm": arm,
        "top": top,
        "diameter": diameter,
        "rank": rank,
        "stage": p,
        "mssd": e,
        "translation": tr,
        "hit": int(e is not None and e < 0.1 * diameter),
        "oracle": ideal,
        "possible": int(ideal is not None and ideal < 0.1 * diameter),
        "regret": e - ideal if e is not None and ideal is not None else None,
        "seconds": seconds,
        "loss": 1 if e is None else min(e / diameter, 1),
    }


def evaluate(row, lock):
    cfg, mode, w = lock["config"], lock["mode"], lock["weights"]
    base = load_measure(row, OLD, "native")
    tuned = load_measure(row, cfg, "native")
    partial = load_measure(row, cfg, "visible")
    first = base | {"candidates": base["candidates"][:1]}
    results = [
        decision(first, ["pre"], "first", w, "A", 1),
        decision(first, ["native"], "first", w, "B", 1),
        decision(base, ["native"], "fitness", w, "C"),
        decision(tuned, ["native"], "fitness", w, "D"),
        decision(partial, [mode], "fitness", w, "E"),
        decision(partial, [mode], "joint", w, "F"),
        decision(partial, [mode, "pre"], "joint", w, "G"),
    ]
    for m in MODES:
        for suffix, modes, rule in [
            ("fit", [m], "fitness"),
            ("post", [m], "joint"),
            ("both", [m, "pre"], "joint"),
        ]:
            results.append(decision(partial, modes, rule, w, f"{m}_{suffix}"))
    for label, weights in [("equal", [0.25] * 4), *zip(FEATURES, np.eye(4))]:
        results.append(decision(partial, [mode, "pre"], "joint", weights, label))
    results.append(decision(partial, ["pre"], "joint", w, "pre_only"))
    return results


def dist(values):
    if not values:
        return None
    return float(np.median(values))


def summarize(rows):
    valid = [v for v in rows if v["mssd"] is not None]

    def median(k):
        return dist([r[k] for r in valid])

    return {
        "arm": rows[0]["arm"],
        "n": len(rows),
        "pred": len(valid),
        "hits": sum(r["hit"] for r in rows),
        "recall": sum(r["hit"] for r in rows) / len(rows),
        "median_mssd": median("mssd"),
        "median_translation": median("translation"),
        "oracle_hits": sum(r["possible"] for r in rows),
        "median_regret": median("regret"),
        "mean_capped_loss": float(np.mean([r["loss"] for r in rows])),
        "median_s": dist([r["seconds"] for r in rows]),
        "divergence": sum(v["mssd"] > 10 * v["diameter"] for v in valid),
    }


def read_lock(path):
    lock = read(path)
    if (
        lock["split_hash"]
        != hashlib.sha256((OUT / "splits.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Splits changed")
    return lock


def freeze(path, cfg, mode):
    if path.exists():
        raise FileExistsError(path)
    dev = read(OUT / "splits.json")["dev"]
    records = [load_measure(r, cfg, "visible") for r in dev]
    w, grid = fit_weights(records, mode)
    save_csv(path.parent / (path.stem + "_weights.csv"), grid)
    lock = {
        "config": cfg,
        "mode": mode,
        "weights": w,
        "features": FEATURES,
        "top": 5,
        "split_hash": hashlib.sha256((OUT / "splits.json").read_bytes()).hexdigest(),
    }
    print("Locked", lock)
    write(path, lock)


def degradation(rows, config, kind, mode):
    delta = []
    for r in rows:
        rec = load_measure(r, config, kind)
        for c in rec["candidates"]:
            a, b = c["poses"]["pre"]["error"], c["poses"][mode]["error"]
            delta.append((a, b, rec["diameter"]))
    return {
        "config": config,
        "mode": mode,
        "n": len(delta),
        "increased": sum(b - a > 1e-6 for a, b, _ in delta),
        "decreased": sum(a - b > 1e-6 for a, b, _ in delta),
        "median_change": dist([b - a for a, b, _ in delta]),
        "good_before": sum(a < 0.1 * d for a, b, d in delta),
        "lost": sum(a < 0.1 * d <= b for a, b, d in delta),
        "gained": sum(b < 0.1 * d <= a for a, b, d in delta),
    }


def summarize_all(path, split, tag=""):
    lock = read_lock(path)
    rows = read(OUT / "splits.json")[split]
    output = path.parent / (split + tag)
    output.mkdir(exist_ok=True, parents=True)
    results = [evaluate(r, lock) for r in rows]
    arms = {group[0]["arm"]: list(group) for group in zip(*results)}
    save_csv(output / "predictions.csv", [row for a in arms.values() for row in a])
    save_csv(output / "summary.csv", [summarize(group) for group in arms.values()])
    by = []
    for dim, buckets in [
        (
            "visible",
            {
                "high": lambda r: r["visible"] >= 0.85,
                "medium": lambda r: 0.5 <= r["visible"] < 0.85,
                "low": lambda r: r["visible"] < 0.5,
                "occluded": lambda r: r["visible"] < 0.85,
            },
        ),
        (
            "depth",
            {
                "missing": lambda r: r["valid"] < 0.9,
                "valid": lambda r: r["valid"] >= 0.9,
            },
        ),
        (
            "scene",
            {s: lambda r, s=s: r["scene"] == s for s in sorted({x["s"] for x in rows})},
        ),
        (
            "object",
            {
                o: lambda r, o=o: r["object"] == o
                for o in sorted({x["o"] for x in rows})
            },
        ),
    ]:
        for label, fn in buckets.items():
            for key in MAIN:
                group = [r for r in arms[key] if fn(r)]
                if group:
                    by.append(dict(group=dim, label=label, **summarize(group)))
    save_csv(output / "groups.csv", by)
    cfg = lock["config"]
    save_csv(
        output / "icp.csv",
        [degradation(rows, c, "native", "native") for c in [OLD, cfg]]
        + [degradation(rows, cfg, "visible", m) for m in MODES],
    )
    contrasts = []
    for a, b in [
        ("C", "G"),
        ("C", "D"),
        ("D", "E"),
        ("E", "F"),
        ("F", "G"),
        ("pre_only", "G"),
        ("equal", "G"),
    ]:
        pairs = list(zip(arms[a], arms[b]))
        assert all(x["key"] == y["key"] for x, y in pairs)
        diffs = [
            y["mssd"] - x["mssd"]
            for x, y in pairs
            if x["mssd"] is not None and y["mssd"] is not None
        ]
        contrasts.append(
            {
                "before": a,
                "after": b,
                "paired": len(diffs),
                "improved": sum(d < -1e-6 for d in diffs),
                "worse": sum(d > 1e-6 for d in diffs),
                "gains": sum(y["hit"] > x["hit"] for x, y in pairs),
                "losses": sum(x["hit"] > y["hit"] for x, y in pairs),
                "retained_pre": sum(y["stage"] == "pre" for x, y in pairs),
                "switched_rank": sum(y["rank"] != x["rank"] for x, y in pairs),
            }
        )
    save_csv(output / "contrasts.csv", contrasts)
    for a in MAIN:
        print(summarize(arms[a]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, default=OUT / "locked.json")
    parser.add_argument("--freeze", help="freeze a single config using only dev")
    parser.add_argument("--mode", choices=MODES, default="robust")
    parser.add_argument("--split", choices=["debug", "dev", "test"])
    args = parser.parse_args()
    if args.freeze:
        freeze(args.lock, args.freeze, args.mode)
    if args.split:
        summarize_all(args.lock, args.split)
