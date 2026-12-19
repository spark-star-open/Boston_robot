"""Replay each archived PPF seed once. No decisions are made during measurement."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/study3/budget"
LEGACY = OUT.parent / "legacy"
os.environ["TLESS_ROOT"] = str(ROOT / "data/tless")
sys.path[:0] = [str(LEGACY / "src"), str(LEGACY / "experiments")]

import numpy as np
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]  # Re-exported by SciPy at runtime.
from scipy.spatial.transform import Rotation
from stages import WEIGHTS, Sample, score

from ppf_icp import visibility

STEPS = 22
PRIMARY = ROOT / "results/reliability"
HISTORY = ROOT / "results/research2"


def rows():
    records = json.loads((PRIMARY / "splits.json").read_text())["test"]
    assert len(records) == len({r["key"] for r in records}) == 480
    return records


def updates(sample, initial):
    """Instrument the archived robust solver. Reproduce both 3- and 20-step endpoints."""
    model = sample.dense[:4000]
    normals = sample.normals[:4000]
    lengths = np.linalg.norm(sample.sn, axis=1)
    valid = lengths > 1e-8
    scene = sample.scene[valid]
    sn = sample.sn[valid] / lengths[valid, None]
    tree = cKDTree(scene)
    pose = initial.copy()
    for _ in range(STEPS):
        pts = model @ pose[:3, :3].T + pose[:3, 3]
        facing = np.einsum("ij,ij->i", normals @ pose[:3, :3].T, pts) < 0
        pts = pts[facing & (pts[:, 2] > 0)]
        pts = pts[visibility._zbuffer(pts, sample.K, sample.depth.shape)]
        distances, idx = tree.query(pts, distance_upper_bound=5.0)
        match = np.isfinite(distances)
        idx = idx[match]
        rmse = float(np.sqrt(np.mean(distances[match] ** 2))) if len(idx) else 5.0
        update = None
        if len(idx) >= 6 and np.unique(idx).size >= 6:
            update = visibility._step(pts[match], scene[idx], sn[idx], True, True, 5.0)
        if update is None:
            yield pose, 0.0, 0.0, rmse, True
            return
        center, rot, shift = update
        prev = pose[:3, 3].copy()
        pose[:3, :3] = rot @ pose[:3, :3]
        pose[:3, 3] = rot @ (prev - center) + center + shift
        yield (
            pose,
            Rotation.from_matrix(rot).magnitude(),
            np.linalg.norm(pose[:3, 3] - prev),
            rmse,
            False,
        )


def trace_candidate(sample, poses, probe):
    initial = np.asarray(poses["pre"]["pose"])
    result = np.zeros((STEPS + 1, 5))
    result[0, :2] = score(poses["pre"]), poses["pre"]["error"]
    check = np.zeros(3)
    for t, (pose, rot, trans, rmse, stopped) in enumerate(updates(sample, initial), 1):
        s = float(np.dot(sample.check.features(pose), WEIGHTS))
        err = sample.metric(pose, sample.truth)
        result[t] = s, err, rot, trans, rmse
        if (t == 3 or (stopped and t < 3)) and probe is not None:
            check[0] = np.max(np.abs(pose - probe["pose"]))
            check[1] = abs(s - score(probe))
        if t == 20 or (stopped and t < 20):
            check[2] = np.max(np.abs(pose - poses["robust"]["pose"]))
        if stopped:
            result[t + 1 :] = result[t]
            break
    if not np.isfinite(result).all():
        raise ValueError("nonfinite trajectory")
    s20 = score(poses["robust"])
    e20 = poses["robust"]["error"]
    delta = np.r_[check, abs(s20 - result[20, 0]), abs(e20 - result[20, 1])]
    if max(delta) > 1e-7:
        raise ValueError(f"Reproduction failed: {delta}")
    return result, t, delta


def trace_record(args):
    row, data, probes, overwrite = args
    key = row["key"]
    path = OUT / "traces" / (key + ".npz")
    if path.exists() and not overwrite:
        return
    rec = json.loads(data)
    probes = json.loads(probes)
    assert (
        rec["row"] == row and rec["limit"] == 20 and rec["config"] == "mesh75-s2r5vox"
    )
    cs = rec["candidates"]
    tracks = np.zeros((len(cs), STEPS + 1, 5))
    attempts = np.zeros(len(cs), dtype=int)
    deltas = np.zeros((len(cs), 5))
    if cs:
        sample = Sample(row)
        assert len(sample.scene) == rec["n"] and sample.diameter == rec["diameter"]
        for i, candidate in enumerate(cs):
            tracks[i], attempts[i], deltas[i] = trace_candidate(
                sample, candidate["poses"], probes.get(str(i))
            )
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        tracks=tracks,
        attempts=attempts,
        diameter=rec["diameter"],
        delta=deltas,
        n_probe=len(probes),
    )
    tmp.replace(path)


def jobs(overwrite):
    with (
        ZipFile(PRIMARY / "measurements.zip") as src,
        ZipFile(HISTORY / "evidence.zip") as extra,
    ):
        for row in rows():
            name = row["key"] + ".json"
            yield (
                row,
                src.read("measure/mesh75-s2r5vox/visible/" + name),
                extra.read("run/trace3/" + name),
                overwrite,
            )


def export():
    columns = ["key", "rank"] + [
        f"{name}{t}" for name in ("s", "rot", "trans", "rmse") for t in (1, 2, 3)
    ]
    errors = np.zeros(5)
    n = n_probe = n_empty = 0
    with (OUT / "early.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows():
            key = row["key"]
            with np.load(OUT / "traces" / (key + ".npz")) as archive:
                traces = archive["tracks"]
                n += len(traces)
                n_empty += int(not len(traces))
                n_probe += int(archive["n_probe"])
                errors = np.maximum(errors, archive["delta"].max(axis=0, initial=0))
                for i, track in enumerate(traces, 1):
                    writer.writerow([key, i, *track[1:4, [0, 2, 3, 4]].T.ravel()])
    check = {
        "n": n,
        "empty": n_empty,
        "n_probe": n_probe,
        "max_delta": dict(
            zip(["pose3", "score3", "pose20", "score20", "error20"], errors.tolist())
        ),
    }
    print(check)
    (OUT / "trace_check.json").write_text(json.dumps(check, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, _ in enumerate(
            pool.imap_unordered(trace_record, jobs(args.overwrite), chunksize=2), 1
        ):
            if i % 20 == 0 or i == 2:
                print(i, round(time.perf_counter() - start, 1), flush=True)
    export()
