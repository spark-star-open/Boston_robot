"""Isolate Tukey weights and the point-to-point constraint in the z-buffer solver."""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
from diagnose import save_csv
from evaluate import data
from report import decision, load_measure, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, frame, points, read, write
from trust import classify

from ppf_icp.registration import _cloud
from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible

MODES = ["zbuf", "tukey", "anchor", "robust"]


def path(row):
    return OUT / "extensions" / "penalties" / (row["key"] + ".json")


def augment(r, cfg):
    if path(r).exists():
        return
    record = load_measure(r, cfg, "visible", 20)
    result = []
    if record["candidates"]:
        _, metric, diameter, dense, normals = data(r["o"])
        depth, mask, K, gt = frame(r)
        scene = points(depth, mask, K, cfg.split("-")[-1])
        sn = np.asarray(_cloud(scene, 5.0, 30, scene=True).normals).copy()
        verifier = Verifier(dense, scene, depth, mask, K, diameter)
        for i, c in enumerate(record["candidates"]):
            initial = c["poses"]["pre"]["pose"]
            item = {}
            # Reproduce both primary endpoints on the first hypothesis of every
            # nonempty instance as a check on this isolated solver change.
            for mode in MODES if i == 0 else MODES[1:3]:
                t = time.perf_counter()
                pose = refine_visible(
                    dense[:4000],
                    normals[:4000],
                    scene,
                    sn,
                    initial,
                    K,
                    depth.shape,
                    mode,
                )
                seconds = time.perf_counter() - t
                if mode in ("zbuf", "robust"):
                    np.testing.assert_allclose(
                        pose, c["poses"][mode]["pose"], atol=1e-7, rtol=1e-8
                    )
                    continue
                t = time.perf_counter()
                features = verifier.features(pose)
                item[mode] = {
                    "pose": pose.tolist(),
                    "seconds": seconds,
                    "features": features,
                    "score_seconds": time.perf_counter() - t,
                    "error": metric(pose, gt),
                    "translation": float(np.linalg.norm(pose[:3, 3] - gt[:3, 3])),
                }
            result.append(item)
    write(path(r), {"key": r["key"], "config": cfg, "extra": result})


def job(task):
    group, cfg = task
    for r in group:
        if time.time() >= float(os.environ.get("DEADLINE", "inf")):
            return False
        augment(r, cfg)
    print(time.ctime(), group[0]["o"], len(group), flush=True)
    return True


def report(rows, lock):
    arms = {}
    records = []
    for r in rows:
        rec = load_measure(r, lock["config"], "visible", 20)
        extra = read(path(r))
        assert extra["key"] == r["key"] and extra["config"] == lock["config"]
        for c, info in zip(rec["candidates"], extra["extra"], strict=True):
            c["poses"].update(info)
        records.append(rec)
        for k in [5, 20]:
            sub = rec | {"candidates": rec["candidates"][:k]}
            for m in MODES:
                label = f"{m}_{k}"
                arms.setdefault(label, []).append(
                    decision(sub, [m, "pre"], "joint", lock["weights"], label, k)
                )
    out = OUT / "penalties"
    save_csv(out / "summary.csv", [summarize(group) for group in arms.values()])
    save_csv(out / "predictions.csv", [x for group in arms.values() for x in group])
    save_csv(
        out / "classification.csv",
        [classify(m, records, m, lock["weights"]) for m in MODES],
    )
    save_csv(
        out / "contrasts.csv",
        [
            paired_bootstrap(arms[f"{a}_{k}"], arms[f"{b}_{k}"])
            for a, b in [
                ("zbuf", "tukey"),
                ("zbuf", "anchor"),
                ("tukey", "robust"),
                ("anchor", "robust"),
                ("zbuf", "robust"),
            ]
            for k in [5, 20]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    lock = read_lock(OUT / "primary/locked.json")
    rows = read(OUT / "splits.json")["test"]
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    if not args.report_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(
                pool.imap_unordered(job, [(v, lock["config"]) for v in groups.values()])
            ):
                raise SystemExit("Reached deadline")
    report(rows, lock)
