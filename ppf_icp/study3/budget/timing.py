"""Independent single-process checks of post-PPF wall time and replay decisions."""

import csv
import json
import random
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from compare import OUT, PLANS, SPLITS, allocate, rows, write
from measure_tracks import PRIMARY, WEIGHTS, Sample, visibility

ARMS = ["C", "P", *SPLITS]
PER_OBJECT = 3


def solve(sample, start, arm):
    if not start:
        return [], None, None, None

    def score(pose):
        return float(np.dot(sample.check.features(pose), WEIGHTS))

    poses = list(start)

    def advance(i, before, after):
        poses[i] = visibility.refine_visible(
            sample.dense[:4000],
            sample.normals[:4000],
            sample.scene,
            sample.sn,
            poses[i],
            sample.K,
            sample.depth.shape,
            "robust",
            iterations=after - before,
        )
        return score(poses[i])

    ids, index, step = allocate([score(p) for p in start], PLANS[arm], advance)
    result = poses[index] if step else start[index]
    return ids[-1], index, step, result


def benchmark():
    rng = random.Random(261219)
    panel = rows()
    picked = []
    for obj in sorted({r["o"] for r in panel}):
        picked.extend(rng.sample([r for r in panel if r["o"] == obj], PER_OBJECT))
    with (OUT / "outcomes.csv").open() as f:
        ref = {(r["key"], r["arm"]): r for r in csv.DictReader(f)}
    measurements = []
    with ZipFile(PRIMARY / "measurements.zip") as raw:
        for j, row in enumerate(picked):
            key = row["key"]
            rec = json.loads(raw.read(f"measure/mesh75-s2r5vox/visible/{key}.json"))
            start = [np.asarray(c["poses"]["pre"]["pose"]) for c in rec["candidates"]]
            sample = Sample(row) if start else None
            if not j:
                solve(sample, start, "C")
            k = j % len(ARMS)
            for arm in ARMS[k:] + ARMS[:k]:
                t = perf_counter()
                kept, i, step, result = solve(sample, start, arm)
                ms = (perf_counter() - t) * 1000
                expected = ref[key, arm]
                rank = "" if i is None else str(i + 1)
                stage = "" if i is None else ("post" if step else "pre")
                assert (rank, stage) == (expected["rank"], expected["stage"])
                assert (
                    "/".join(str(x + 1) for x in kept)
                    == expected["stages"].split("|")[-1]
                )
                if result is not None:
                    assert sample is not None
                    error = sample.metric(result, sample.truth)
                    assert abs(error - float(expected["mssd"])) < 1e-7
                measurements.append(
                    {
                        "key": key,
                        "arm": arm,
                        "ms": ms,
                        "rank": rank,
                        "stage": stage,
                        "matched": 1,
                    }
                )
            if (j + 1) % 10 == 0:
                print("Timed", j + 1, flush=True)
    write("timings.csv", measurements)
    summary = []
    for arm in ARMS:
        times = np.asarray(
            [m["ms"] for m in measurements if m["arm"] == arm], dtype=float
        )
        summary.append(
            {
                "arm": arm,
                "n": len(times),
                "median_ms": np.median(times),
                "p90_ms": np.quantile(times, 0.9),
                "mean_ms": np.mean(times),
            }
        )
    write("timing_summary.csv", summary)
    print((OUT / "timing_summary.csv").read_text())


if __name__ == "__main__":
    benchmark()
