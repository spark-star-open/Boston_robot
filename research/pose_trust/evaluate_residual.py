#!/usr/bin/env python3
"""Evaluate the 158 residual-instance supplementary check (protocol §3)."""
from __future__ import annotations
import argparse
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from evaluate_risk import primary_summary
from confidence import FROZEN_TAU

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research" / "pose_trust"
E = R / "eval"
SEED = 20261222
B = 10000


def main():
    global E
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(E / "residual_158_results.jsonl"))
    ap.add_argument("--outdir", default=str(E))
    args = ap.parse_args()
    E = Path(args.outdir); E.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in Path(args.results).open()]
    recs.sort(key=lambda r: r["key"])
    n = len(recs)
    sc = [int(r["arms"]["score"]["hit"]) for r in recs]
    vo = [int(r["arms"]["votes"]["hit"]) for r in recs]
    both = sum(a and b for a, b in zip(sc, vo))
    score_only = sum(a and not b for a, b in zip(sc, vo))
    votes_only = sum(b and not a for a, b in zip(sc, vo))
    both_wrong = n - both - score_only - votes_only
    net = sum(sc) - sum(vo)
    net_pp = 100 * net / n
    p = float(binomtest(score_only, score_only + votes_only, 0.5, alternative="two-sided").pvalue)
    # paired per-scene/object tables
    def group(key):
        d = defaultdict(lambda: {"n": 0, "score": 0, "votes": 0})
        for r in recs:
            d[r[key]]["n"] += 1
            d[r[key]]["score"] += int(r["arms"]["score"]["hit"])
            d[r[key]]["votes"] += int(r["arms"]["votes"]["hit"])
        return d
    gs, go = group("scene"), group("object")
    with (E / "residual_by_scene.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["scene", "n", "score_hits", "votes_hits", "diff_hits", "diff_pp"])
        for k in sorted(gs):
            d = gs[k]; w.writerow([k, d["n"], d["score"], d["votes"], d["score"] - d["votes"], 100 * (d["score"] - d["votes"]) / d["n"]])
    with (E / "residual_by_object.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["object", "n", "score_hits", "votes_hits", "diff_hits", "diff_pp"])
        for k in sorted(go):
            d = go[k]; w.writerow([k, d["n"], d["score"], d["votes"], d["score"] - d["votes"], 100 * (d["score"] - d["votes"]) / d["n"]])
    scene_equal = float(np.mean([100 * (v["score"] - v["votes"]) / v["n"] for v in gs.values()]))
    object_equal = float(np.mean([100 * (v["score"] - v["votes"]) / v["n"] for v in go.values()]))
    # leave-one-scene-out
    loo = []
    for drop in sorted(gs):
        nn = sum(v["n"] for k, v in gs.items() if k != drop)
        dh = sum(v["score"] - v["votes"] for k, v in gs.items() if k != drop)
        loo.append({"left_out_scene": drop, "n": nn, "diff_hits": dh, "diff_pp": 100 * dh / nn})
    # image-cluster bootstrap stratified within fixed scenes
    img = defaultdict(lambda: {"n": 0, "score": 0, "votes": 0})
    for r in recs:
        k = (r["scene"], r["image"])
        img[k]["n"] += 1
        img[k]["score"] += int(r["arms"]["score"]["hit"])
        img[k]["votes"] += int(r["arms"]["votes"]["hit"])
    rng = np.random.default_rng(SEED)
    nsum = np.zeros(B); ssum = np.zeros(B); vsum = np.zeros(B)
    for s in sorted(gs):
        keys = sorted(k for k in img if k[0] == s)
        ni = np.array([img[k]["n"] for k in keys]); si = np.array([img[k]["score"] for k in keys]); vi = np.array([img[k]["votes"] for k in keys])
        idx = rng.integers(0, len(keys), size=(B, len(keys)))
        nsum += ni[idx].sum(axis=1); ssum += si[idx].sum(axis=1); vsum += vi[idx].sum(axis=1)
    bd = 100 * (ssum - vsum) / nsum
    ci = np.percentile(bd, [2.5, 97.5]).tolist()
    # frozen confidence transfer via the same primary definitions
    rows = []
    for r in recs:
        a = r["arms"]["score"]
        rows.append({"key": r["key"], "scene": r["scene"], "object": r["object"],
                     "visibility": r["visibility"], "output": int(a["chosen_rank"] is not None),
                     "hit": a["hit"], "score_final": a["chosen_score"], "panel": "residual158"})
    transfer, st = primary_summary(rows, FROZEN_TAU)
    # timings (wall/per-case etc; not a primary outcome)
    outputs = [r for r in recs if r["arms"]["score"]["chosen_rank"] is not None]
    timings = {"sum_elapsed_s": max(r["elapsed_s"] for r in recs),
               "per_case_elapsed_median_s": float(np.median([r["elapsed_s"] for r in recs])) if False else None}
    # elapsed_s in the output is cumulative since process start; avoid presenting it as per-case.
    result = {"n": n, "score_hits": sum(sc), "votes_hits": sum(vo), "score_accuracy": sum(sc) / n,
              "votes_accuracy": sum(vo) / n, "both_correct": both, "score_only": score_only,
              "votes_only": votes_only, "both_wrong": both_wrong, "net_gain_hits": net,
              "net_gain_pp": net_pp, "mcnemar_exact_two_sided_p_reference": p,
              "scene_equal_diff_pp": scene_equal, "object_equal_diff_pp": object_equal,
              "bootstrap_image_cluster_within_scene": {"seed": SEED, "replicates": B, "ci95_delta_pp": ci},
              "leave_one_scene_out": loo,
              "by_scene": {str(k): v for k, v in sorted(gs.items())},
              "by_object": {str(k): v for k, v in sorted(go.items())},
              "frozen_threshold_transfer": transfer,
              "timing_note": "output elapsed_s is cumulative wall clock; timings are not a primary outcome and include PPF training per object.",
              "runner_outputs": len(outputs)}
    (E / "residual_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ["n", "score_hits", "votes_hits", "score_only", "votes_only", "net_gain_pp", "mcnemar_exact_two_sided_p_reference", "scene_equal_diff_pp", "object_equal_diff_pp", "bootstrap_image_cluster_within_scene"]}, indent=2))
    print("frozen threshold:", {k: transfer[k] for k in ["coverage_total", "risk", "random_out_risk", "delta_out_pp", "random_all_risk", "delta_all_pp", "accepted", "accepted_correct"]})


if __name__ == "__main__":
    main()
