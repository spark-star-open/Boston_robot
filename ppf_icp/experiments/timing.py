"""Run three complete inference strategies, with paired inputs and rotated call order."""

import argparse
import csv
import multiprocessing as mp
import os
import time
from itertools import permutations

import numpy as np
from diagnose import save_csv
from predict import Predictor, observation
from report import load_measure, read_lock
from sampling import OUT, read, write

ARMS = ("votes_5", "score_5", "votes_20")
ORDERS = list(permutations(ARMS))


def path(r):
    return OUT / "traces" / "timings" / (r["key"] + ".json")


def run_group(group):
    todo = [(j, r) for j, r in group if not path(r).exists()]
    deadline = float(os.getenv("DEADLINE", "inf"))
    if not todo:
        return True
    if time.time() >= deadline:
        return False
    model = Predictor(todo[0][1]["o"])
    for j, r in todo:
        observation_data = observation(r["s"], r["i"], r["j"])
        choices = {}
        for arm in ORDERS[j % len(ORDERS)]:
            if time.time() >= deadline:
                return False
            rule, count = arm.split("_")
            choices[arm] = model.predict(
                *observation_data, mode="robust", rule=rule, top=int(count)
            )
        write(path(r), choices)
    print(time.ctime(), group[0][1]["o"], len(todo), flush=True)
    return True


def report(rows, cfg):
    by_arm = {arm: [] for arm in ARMS}
    with (OUT / "shortlist/test/decisions.csv").open() as f:
        ref = {(r["key"], r["arm"]): r for r in csv.DictReader(f)}
    for j, r in enumerate(rows):
        values = read(path(r))
        expected = load_measure(r, cfg, "visible", 20)
        assert tuple(values) == ORDERS[j % len(ORDERS)]
        for order, (arm, a) in enumerate(values.items(), 1):
            b = ref[r["key"], "robust_" + arm]
            if a["choice"]:
                pick = a["choice"]
                assert (
                    pick["ppf_rank"] == int(b["rank"]) and pick["stage"] == b["stage"]
                )
                pose = expected["candidates"][int(b["rank"]) - 1]["poses"][b["stage"]][
                    "pose"
                ]
                np.testing.assert_allclose(
                    pick["model_to_camera_mm"], pose, atol=1e-7, rtol=1e-8
                )
            else:
                assert not b["rank"] and b["hit"] == "0"
            by_arm[arm].append(
                {
                    "key": r["key"],
                    "scene": r["s"],
                    "object": r["o"],
                    "arm": arm,
                    "order": order,
                    "seconds": a["predict_s"],
                    "hit": int(b["hit"]),
                    "refined": len(a["ranks"]),
                }
            )
    summary = []
    for arm, group in by_arm.items():
        times = np.array([x["seconds"] for x in group])
        summary.append(
            {
                "arm": arm,
                "n": len(group),
                "hits": sum(x["hit"] for x in group),
                "median_s": np.median(times),
                "mean_s": times.mean(),
                "p90_s": np.quantile(times, 0.9),
                "total_s": times.sum(),
            }
        )
    save_csv(OUT / "timing/summary.csv", summary)
    save_csv(OUT / "timing/measurements.csv", [x for g in by_arm.values() for x in g])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    lock = read_lock(OUT / "primary/locked.json")
    assert lock["primary_contrast"] == ["robust_votes_5", "robust_score_5"] and lock[
        "weights"
    ] == [0.6, 0.2, 0.1, 0.1]
    rows = read(OUT / "splits.json")["test"]
    groups = {}
    for j, r in enumerate(rows):
        groups.setdefault(r["o"], []).append((j, r))
    if not args.report_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(pool.imap_unordered(run_group, groups.values())):
                raise SystemExit("Reached deadline")
    report(rows, lock["config"])
