"""Replay the same artificial perturbations when selecting poses before ICP."""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
from diagnose import save_csv
from evaluate import data
from predict import Predictor
from report import read_lock
from robustness import paired_bootstrap
from sampling import OUT, frame, read, write
from stress import CONDITIONS, match, measure, perturb


def path(r, kind):
    return OUT / "stress" / ("screen_" + kind) / (r["key"] + ".json")


def compare(r, kind, predictor, metric):
    depth, mask, K, gt = frame(r)
    depth, mask = perturb(depth, mask, kind, r["key"])
    d = predictor.diameter
    candidates, elapsed = match(
        predictor.detector,
        depth,
        mask,
        K,
        d,
        predictor.model,
        predictor.normals,
        predictor.weights,
    )
    # Score the initial poses only. Preserve vote order for the final tie break.
    initial = [c for c in candidates if c["stage"] == "pre"]
    ranks = {c["rank"] for c in sorted(initial, key=lambda c: -c["score"])[:5]}
    shortlisted = [c for c in candidates if c["rank"] in ranks]
    chosen = max(
        shortlisted, key=lambda c: (c["score"], c["stage"] != "pre"), default=None
    )
    post = measure(candidates, elapsed, r, kind, d, metric, gt)
    ref = read(OUT / "stress" / kind / (r["key"] + ".json"))
    for a, b in zip(ref, post, strict=True):
        assert (a["stage"], a["rank"], a["hit"]) == (b["stage"], b["rank"], b["hit"])
        if a["rank"]:
            np.testing.assert_allclose(a["pose"], b["pose"], atol=1e-7, rtol=1e-8)
    result = {
        "key": r["key"],
        "scene": r["s"],
        "arm": kind + "_score5",
        "selected": sorted(ranks),
        "rank": None,
        "stage": None,
        "mssd": None,
        "hit": 0,
    }
    if chosen is not None:
        e = metric(chosen["pose"], gt)
        result.update(
            rank=chosen["rank"], stage=chosen["stage"], mssd=e, hit=int(e < 0.1 * d)
        )
    write(path(r, kind), result)


def work(task):
    rows, w = task
    todo = [
        (r, kind) for r in rows for kind in CONDITIONS if not path(r, kind).exists()
    ]
    if not todo:
        return True
    deadline = float(os.environ.get("DEADLINE", "inf"))
    if time.time() >= deadline:
        return False
    o = rows[0]["o"]
    predictor = Predictor(o, w)
    metric = data(o)[1]
    for r, kind in todo:
        if time.time() >= deadline:
            return False
        compare(r, kind, predictor, metric)
    print(time.ctime(), o, len(todo), flush=True)
    return True


def report(rows):
    details = []
    stats = []
    pairs = []
    for kind in CONDITIONS:
        before = [read(OUT / "stress" / kind / (r["key"] + ".json"))[0] for r in rows]
        after = [read(path(r, kind)) for r in rows]
        details.extend(after)
        pairs.append(paired_bootstrap(before, after))
        stats.append(
            {
                "condition": kind,
                "n": len(rows),
                "votes_hits": sum(r["hit"] for r in before),
                "score_hits": sum(r["hit"] for r in after),
                "gained": sum(a["hit"] < b["hit"] for a, b in zip(before, after)),
                "lost": sum(a["hit"] > b["hit"] for a, b in zip(before, after)),
                **{k: pairs[-1][k] for k in ("delta_pp", "low", "high")},
            }
        )
    save_csv(OUT / "stress_results/preselection.csv", stats)
    save_csv(OUT / "stress_results/preselection_decisions.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    rows = read(OUT / "splits.json")["test"]
    w = read_lock(OUT / "primary/locked.json")["weights"]
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    if not args.report_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(pool.imap_unordered(work, [(g, w) for g in groups.values()])):
                raise SystemExit("Reached deadline")
    report(rows)
