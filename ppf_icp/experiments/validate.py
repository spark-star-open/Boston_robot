"""Audit the frozen primary experiment against cached raw hypotheses and CAD geometry."""

import argparse
import csv
import hashlib
import platform
from pathlib import Path

import cv2
import numpy as np
import scipy
from evaluate import MODES, OLD, coarse, data, proper_pose
from report import load_measure, read_lock
from sampling import DATA, OUT, frame, read, write


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(split):
    import open3d

    plan = read(OUT / "splits.json")
    lock = read_lock(OUT / "primary/locked.json")
    assert not {r["s"] for r in plan["dev"]} & {r["s"] for r in plan["test"]}
    assert (
        len(plan["dev"]) == 100
        and len(plan["test"]) == (400 if "frozen_from" in lock else 480)
        and plan["debug"] == plan["dev"][:10]
    )
    if "frozen_from" in lock:
        parent = read(OUT.parent / "primary/locked.json")
        assert lock["frozen_from"] == parent["split_hash"]
        assert all(parent[k] == lock[k] for k in parent if k != "split_hash")
        assert {r["s"] for r in plan["test"]} == set(range(16, 21))
    else:
        assert {r["s"] for r in plan["test"]} == set(range(4, 16))
    cfg = lock["config"]
    directory = OUT / "primary" / split
    checks = {}
    for conf, method, k in [
        (OLD, "native", 5),
        (cfg, "native", 5),
        (cfg, "visible", 20),
    ]:
        poses, corrected, absent = 0, 0, 0
        digest = hashlib.sha256()
        for row in plan[split]:
            src = coarse(row, conf)
            digest.update(src.read_bytes())
            initial = read(src)
            item = load_measure(row, conf, method, k)
            assert initial["row"] == row and item["n"] == initial["n"]
            pool = initial["poses"][:k]
            assert len(pool) == len(item["candidates"])
            absent += int(not pool)
            gt = frame(row)[-1]
            _, metric, d, *_ = data(row["o"])
            assert item["diameter"] == d
            for (votes, p), current in zip(pool, item["candidates"]):
                assert votes == current["votes"]
                np.testing.assert_allclose(
                    proper_pose(p), current["poses"]["pre"]["pose"], atol=1e-9
                )
                corrected += int(current["rotation_fix"] > 1e-5)
                assert set(current["poses"]) == (
                    {"pre", "native"} if method == "native" else {"pre", *MODES}
                )
                for entry in current["poses"].values():
                    T = np.array(entry["pose"])
                    assert (
                        np.isfinite(T).all()
                        and abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-4
                    )
                    assert np.isclose(
                        metric(T, gt), entry["error"], rtol=1e-8, atol=1e-8
                    )
                    if method == "visible":
                        assert len(entry["features"]) == 4 and all(
                            0 <= v <= 1.000001 for v in entry["features"]
                        )
                    poses += 1
        checks[f"{conf}_{method}"] = {
            "poses": poses,
            "no_candidate": absent,
            "corrected_rotations": corrected,
            "source_hash": digest.hexdigest(),
        }
    with (directory / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (directory / "summary.csv").open() as f:
        for arm in csv.DictReader(f):
            subset = [r for r in rows if r["arm"] == arm["arm"]]
            assert len(subset) == len(plan[split]) == len({r["key"] for r in subset})
            valid = [float(r["mssd"]) for r in subset if r["mssd"]]
            hits = sum(
                1
                for r in subset
                if r["mssd"] and float(r["mssd"]) < float(r["diameter"]) * 0.1
            )
            assert hits == int(arm["hits"]) and len(valid) == int(arm["pred"])
            assert np.isclose(float(arm["median_mssd"]), np.median(valid))
            assert all(float(r["regret"]) >= 0 for r in subset if r["mssd"])
    write(
        directory / "audit.json",
        {
            "measures": checks,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cv2": cv2.__version__,
            "open3d": open3d.__version__,
            "lock_hash": checksum(OUT / "primary/locked.json"),
            "inputs": {
                str(o): checksum(DATA.model_path(o))
                for o in sorted({r["o"] for r in plan[split]})
            },
            "scripts": {
                str(f): checksum(f)
                for f in sorted(
                    [
                        *Path("experiments").glob("*.py"),
                        *Path("src/ppf_icp").glob("*.py"),
                    ]
                )
            },
        },
    )
    print(split, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    audit(parser.parse_args().split)
