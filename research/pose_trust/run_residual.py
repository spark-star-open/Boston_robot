#!/usr/bin/env python3
"""Experiment B: 158 residual instances, shared candidate pool for score/votes arms.

Uses the existing Predictor pipeline semantics; the only change is that both
arms reuse ONE PPF match and one initial feature computation per instance, so
the candidate pool is exactly shared (protocol §3).

Run from the repo root with ppf_icp/.venv/bin/python (Open3D needed):
    .venv/bin/python research/pose_trust/run_residual.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PPF = ROOT / "ppf_icp"
RESEARCH = ROOT / "research" / "pose_trust"
# sampling.DATA reads this before import
os.environ["TLESS_ROOT"] = str(PPF / "data" / "tless")
sys.path.insert(0, str(PPF / "src"))
sys.path.insert(0, str(PPF / "experiments"))

from evaluate import data as eval_data, proper_pose  # noqa: E402
from predict import Predictor  # noqa: E402
from sampling import frame, points  # noqa: E402
from shortlist import indices  # noqa: E402
from ppf_icp.registration import _cloud  # noqa: E402
from ppf_icp.verification import Verifier  # noqa: E402
from ppf_icp.visibility import refine_visible  # noqa: E402


def manifest_rows():
    path = RESEARCH / "manifest" / "residual_158.csv"
    with path.open(encoding="utf-8") as f:
        return [
            {"key": r["key"], "s": int(r["scene"]), "i": int(r["image"]),
             "j": int(r["instance"]), "o": int(r["object"]),
             "v": float(r["visib_fract"]), "valid_fraction": float(r["valid_fraction"])}
            for r in csv.DictReader(f)
        ]


def shared_predict(predictor, depth, mask, K):
    """Same steps as Predictor.predict, but return both arms from one proposal set.

    Literally mirrors ppf_icp/experiments/predict.py lines 67-133: one PPF match
    (Top-20 by votes), features for all proposals once, each rule selects 5,
    refine_visible robust on the predictor's first 4,000 samples, compare post/pre
    with (score, post preferred on ties).
    """
    t0 = time.perf_counter()
    xyz = points(depth, mask, K, "s2r5vox")
    proposals = []
    sn = None
    if len(xyz) >= 3:
        cloud = _cloud(xyz, 5.0, 30, scene=True)
        sn = np.asarray(cloud.normals).copy()
        payload = np.ascontiguousarray(np.hstack([xyz, sn]), dtype=np.float32)
        for p in sorted(predictor.detector.match(payload, 0.05, 0.03), key=lambda x: -x.numVotes):
            if np.isfinite(p.pose).all():
                proposals.append(proper_pose(p.pose))
            if len(proposals) == 20:
                break
    t_match = time.perf_counter() - t0

    result = {"n_ppf": len(proposals), "ppf_match_s": t_match, "arms": {}}
    if not proposals:
        for rule in ("votes", "score"):
            result["arms"][rule] = {"ranks": [], "choice": None, "refine_s": 0.0}
        return result | {"total_ppf_initial_s": time.perf_counter() - t0}

    t1 = time.perf_counter()
    verifier = Verifier(predictor.model, xyz, depth, mask, K, predictor.diameter)
    features = [verifier.features(p) for p in proposals]
    t_features = time.perf_counter() - t1

    for rule in ("votes", "score"):
        t2 = time.perf_counter()
        selected = indices(features, predictor.weights, 5, rule)
        options = []
        for i in selected:
            p = proposals[i]
            q = refine_visible(predictor.model[:4000], predictor.normals[:4000], xyz, sn,
                               p, K, depth.shape, mode="robust")
            for stage, pose, f in [("robust", q, verifier.features(q)), ("pre", p, features[i])]:
                options.append({"ppf_rank": int(i + 1), "stage": stage,
                                "score": float(np.dot(f, predictor.weights)),
                                "pose": pose.tolist()})
        choice = max(options, key=lambda v: (v["score"], v["stage"] != "pre"))
        result["arms"][rule] = {"ranks": [int(i + 1) for i in selected],
                                "choice": choice, "refine_s": time.perf_counter() - t2}
    return result | {"total_ppf_initial_s": t_match + t_features}


def evaluate_pose(metric, diameter, pose, gt):
    if pose is None:
        return None, 0
    err = float(metric(np.asarray(pose, dtype=np.float64), gt))
    return err, int(err < 0.1 * float(diameter))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESEARCH / "eval" / "residual_158_results.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="debug only; must be 0 for the frozen run")
    args = ap.parse_args()
    if args.limit:
        raise SystemExit("--limit is disabled: the protocol requires all 158 instances")
    rows = sorted(manifest_rows(), key=lambda r: (r["o"], r["key"]))
    if len(rows) != 158:
        raise AssertionError(len(rows))
    outpath = Path(args.out); outpath.parent.mkdir(parents=True, exist_ok=True)
    if outpath.exists():
        raise SystemExit(f"refusing to overwrite existing output: {outpath}")

    # per-object evaluator/metric caches
    metrics = {}
    predictor = None
    current_obj = None
    results = []
    start_all = time.perf_counter()
    for n, r in enumerate(rows, 1):
        obj = r["o"]
        if obj != current_obj:
            predictor = Predictor(obj)
            _, metrics[obj], _, _, _ = eval_data(obj)
            current_obj = obj
            print(f"[{n}/158] trained Predictor for object {obj}", flush=True)
        depth, mask, K, gt = frame(r)
        sh = shared_predict(predictor, depth, mask, K)
        rec = {"key": r["key"], "scene": r["s"], "image": r["i"], "instance": r["j"],
               "object": obj, "visibility": r["v"], "n_ppf": sh["n_ppf"],
               "ppf_match_s": sh["ppf_match_s"], "initial_features_and_total_s": sh["total_ppf_initial_s"],
               "arms": {}}
        for rule in ("votes", "score"):
            arm = sh["arms"][rule]
            ch = arm["choice"]
            err, hit = evaluate_pose(metrics[obj], predictor.diameter,
                                     None if ch is None else np.asarray(ch["pose"]), gt)
            rec["arms"][rule] = {
                "ranks": arm["ranks"],
                "chosen_rank": None if ch is None else ch["ppf_rank"],
                "chosen_stage": None if ch is None else ch["stage"],
                "chosen_score": None if ch is None else ch["score"],
                "chosen_pose": None if ch is None else ch["pose"],
                "mssd_mm": err, "hit": hit, "refine_s": arm["refine_s"],
            }
        rec["elapsed_s"] = time.perf_counter() - start_all
        results.append(rec)
        if n % 10 == 0 or n == len(rows):
            print(f"[{n}/158] {r['key']} obj={obj} n_ppf={sh['n_ppf']} elapsed={rec['elapsed_s']:.1f}s", flush=True)

    results.sort(key=lambda x: x["key"])
    with outpath.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("wrote", outpath, "in", round(time.perf_counter() - start_all, 1), "s")


if __name__ == "__main__":
    main()
