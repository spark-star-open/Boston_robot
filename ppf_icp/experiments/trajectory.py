"""Follow-up: match iteration budgets and retain intermediate poses for rollback."""

import argparse
import multiprocessing as mp
import os
import time
from time import perf_counter

import numpy as np
from diagnose import save_csv
from evaluate import coarse, data, proper_pose
from report import decision, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, frame, points, read, write

from ppf_icp.registration import _cloud
from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible

# Each path has 40 iterations maximum. The intermediate poses are cached
# as independent candidates; no data-dependent stopping or label access.
STEPS = (12, 12, 16)
PATHS = {"constant": (5.0, 5.0, 5.0), "scale": (0.18, 0.08, 0.035)}


def process_row(r, cfg):
    dest = OUT / "extensions" / cfg / (r["key"] + ".json")
    if dest.exists():
        return
    rec = read(coarse(r, cfg))
    _, metric, d, dense, normals = data(r["o"])
    depth, mask, K, gt = frame(r)
    xyz = points(depth, mask, K, rec["setting"])
    result = {"row": r, "match": rec["match"], "diameter": d, "candidates": []}
    if rec["poses"]:
        t = perf_counter()
        sn = np.asarray(_cloud(xyz, 5.0, 30, scene=True).normals).copy()
        verifier = Verifier(dense, xyz, depth, mask, K, d)
        result["init"] = perf_counter() - t

        def measure(T, seconds):
            t = perf_counter()
            features = verifier.features(T)
            timing = perf_counter() - t
            return {
                "pose": T.tolist(),
                "features": features,
                "seconds": seconds,
                "score_seconds": timing,
                "error": metric(T, gt),
                "translation": float(np.linalg.norm(T[:3, 3] - gt[:3, 3])),
            }

        for _, raw in rec["poses"][:20]:
            p = proper_pose(raw)
            states = {"pre": measure(p, 0.0)}
            for name, limits in PATHS.items():
                T = p
                for i, (limit, iters) in enumerate(zip(limits, STEPS), 1):
                    t = perf_counter()
                    T = refine_visible(
                        dense[:4000],
                        normals[:4000],
                        xyz,
                        sn,
                        T,
                        K,
                        depth.shape,
                        "robust",
                        cutoff=limit if name == "constant" else limit * d,
                        iterations=iters,
                    )
                    states[f"{name}{i}"] = measure(T, perf_counter() - t)
            result["candidates"].append({"poses": states})
    write(dest, result)


def job(args):
    rows, cfg = args
    for r in rows:
        if time.time() >= float(os.environ.get("DEADLINE", "inf")):
            return False
        process_row(r, cfg)
    print(time.ctime(), rows[0]["o"], len(rows), flush=True)
    return True


def strategies(rec, w):
    outcomes = []
    for k in [1, 5, 10, 20]:
        subset = rec | {"candidates": rec["candidates"][:k]}
        for path in PATHS:
            seq = [f"{path}{i}" for i in (3, 2, 1)]
            for label, modes in [
                ("end", seq[:1]),
                ("both", [seq[0], "pre"]),
                ("any", seq + ["pre"]),
            ]:
                arm = f"{path}_{label}_{k}"
                result = decision(subset, modes, "joint", w, arm, k)
                result["seconds"] += sum(
                    item["poses"][stage]["seconds"]
                    for item in subset["candidates"]
                    for stage in seq
                    if stage not in modes
                )
                outcomes.append(result)
    return outcomes


def analysis(lock, split, rows):
    out = OUT / "trajectory" / split
    arms = {}
    for r in rows:
        rec = read(OUT / "extensions" / lock["config"] / (r["key"] + ".json"))
        for decision_row in strategies(rec, lock["weights"]):
            arms.setdefault(decision_row["arm"], []).append(decision_row)
    save_csv(out / "summary.csv", [summarize(g) for g in arms.values()])
    save_csv(out / "predictions.csv", [r for g in arms.values() for r in g])
    contrasts = []
    for k in (5, 20):
        for a, b in [
            ("constant_end", "scale_end"),
            ("scale_end", "scale_both"),
            ("scale_both", "scale_any"),
        ]:
            contrasts.append(paired_bootstrap(arms[f"{a}_{k}"], arms[f"{b}_{k}"]))
    save_csv(out / "contrasts.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["debug", "dev", "test"], required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    lock = read_lock(OUT / "primary/locked.json")
    rows = read(OUT / "splits.json")[args.split]
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    if not args.report_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(
                pool.imap_unordered(job, [(g, lock["config"]) for g in groups.values()])
            ):
                raise SystemExit("Reached deadline")
    analysis(lock, args.split, rows)
