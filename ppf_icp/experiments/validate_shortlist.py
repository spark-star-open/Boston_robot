"""Rerun the preselection workflow directly on unseen images without pose labels."""

import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np
from evaluate import data
from predict import Predictor, observation
from report import load_measure, read_lock
from sampling import OUT, frame, read, write


def output(r):
    return OUT / "traces" / "independent" / (r["key"] + ".json")


def replay(group):
    pending = [r for r in group if not output(r).exists()]
    deadline = float(os.getenv("DEADLINE", "inf"))
    if not pending:
        return True
    if time.time() >= deadline:
        return False
    model = Predictor(group[0]["o"])
    for r in pending:
        if time.time() >= deadline:
            return False
        example = observation(r["s"], r["i"], r["j"])
        write(output(r), model.predict(*example, rule="score", mode="robust", top=5))
    print(time.ctime(), group[0]["o"], len(pending), flush=True)
    return True


def verify(rows, lock):
    primary = read(OUT.parent / "splits.json")
    active = read(OUT.parent / "confirm/splits.json")["test"]
    earlier = {(r["s"], r["i"]) for r in primary["dev"] + primary["test"] + active}
    frames = {(r["s"], r["i"]) for r in rows}
    assert len(frames) == len(rows) and not frames & earlier
    with (OUT / "shortlist/test/decisions.csv").open() as f:
        ref = {r["key"]: r for r in csv.DictReader(f) if r["arm"] == "robust_score_5"}
    assert len(ref) == len(rows)
    times = []
    n = hits = 0
    for r in sorted(rows, key=lambda x: x["o"]):
        x = read(output(r))
        y = ref[r["key"]]
        times.append(x["predict_s"])
        assert (
            x["object"] == r["o"]
            and x["rule"] == "score"
            and x["mode"] == "robust"
            and x["budget"] == 5
        )
        assert "/".join(map(str, x["ranks"])) == y["selected_ppf_ranks"]
        choice = x["choice"]
        if not choice:
            assert not y["rank"] and not y["mssd"] and y["hit"] == "0"
            continue
        assert int(y["rank"]) == choice["ppf_rank"] and y["stage"] == choice["stage"]
        cached = load_measure(r, lock["config"], "visible", 20)
        expected = cached["candidates"][int(y["rank"]) - 1]["poses"][y["stage"]]["pose"]
        pose = np.asarray(choice["model_to_camera_mm"])
        np.testing.assert_allclose(pose, expected, rtol=1e-8, atol=1e-7)
        _, metric, d, *_ = data(r["o"])
        error = metric(pose, frame(r)[-1])
        assert np.isclose(error, float(y["mssd"])) and int(error < 0.1 * d) == int(
            y["hit"]
        )
        hits += int(error < 0.1 * d)
        n += 1
    audit = {
        "matched": len(rows),
        "predictions": n,
        "hits": hits,
        "overlap_images": len(frames & earlier),
        "objects": len({r["o"] for r in rows}),
        "median_predict_s": float(np.median(times)),
        "mean_predict_s": float(np.mean(times)),
    }
    write(OUT / "shortlist/test/independent.json", audit)
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--step", choices=["predict", "verify"], required=True)
    args = parser.parse_args()
    lock = read_lock(OUT / "primary/locked.json")
    assert lock["primary_contrast"] == ["robust_votes_5", "robust_score_5"] and lock[
        "weights"
    ] == [0.6, 0.2, 0.1, 0.1]
    rows = read(OUT / "splits.json")["test"]
    if args.step == "verify":
        verify(rows, lock)
    else:
        groups = {}
        for r in rows:
            groups.setdefault(r["o"], []).append(r)
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(pool.imap_unordered(replay, groups.values())):
                raise SystemExit("Reached deadline")
