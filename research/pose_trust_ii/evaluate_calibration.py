#!/usr/bin/env python3
"""Experiment C — cross-fitted empirical risk-targeted thresholds on 6,085 requests.

This is descriptive/post-hoc on Phase I data. Labels are used only (a) on the
16 training scenes to choose a threshold and (b) to evaluate the held-out scene.
No formal significance tests. No dev rows.
"""
from __future__ import annotations
import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "research/pose_trust"
sys.path.insert(0, str(P1))
from confidence import FROZEN_TAU  # noqa: E402
from evaluate_risk import acceptance_mask, load_rows  # noqa: E402

OUT = ROOT / "research/pose_trust_ii/eval"
ALPHAS = {0.05: 5, 0.10: 10, 0.15: 15, 0.20: 20}


def eval_rows():
    rows = [r for r in load_rows() if r["panel"] != "dev"]
    assert len(rows) == 6085, len(rows)
    assert len({r["key"] for r in rows}) == 6085
    assert {r["scene"] for r in rows} == set(range(4, 21))
    assert sum(r["output"] for r in rows) == 5964
    assert sum(1 - r["output"] for r in rows) == 121
    assert sum(r["hit"] for r in rows) == 3697
    return rows


def fit_threshold(train_rows, k):
    """Select t maximizing accepted count under 100*W <= k*A; ties whole score groups.

    Uses integer arithmetic for the risk constraint (k=5/10/15/20).  Uses only
    training rows.  Returns (threshold, fallback, train_A, train_W).  If no
    candidate is feasible, threshold=+inf, fallback=True, A=W=0.
    """
    outs = [(float(r["score_final"]), int(r["hit"])) for r in train_rows if r["output"] == 1]
    # group by score; sort descending. Python sorting by key score then iterate groups.
    outs.sort(key=lambda x: -x[0])
    a = w = 0
    best_a = -1; best_t = None; best_w = 0
    i = 0
    while i < len(outs):
        score = outs[i][0]
        # include every row tied at this score as one group
        j = i
        while j < len(outs) and outs[j][0] == score:
            a += 1
            w += 1 - outs[j][1]
            j += 1
        if a > 0 and 100 * w <= k * a:
            # All candidates considered; maximize A, then larger t on tie.
            if a > best_a or (a == best_a and (best_t is None or score > best_t)):
                best_a, best_t, best_w = a, score, w
        i = j
    if best_t is None:
        return float("inf"), True, 0, 0
    return float(best_t), False, int(best_a), int(best_w)


def _train_w(train_rows, threshold):
    if math.isinf(threshold):
        return 0, 0
    acc = acceptance_mask(train_rows, threshold)
    return int(acc.sum()), int((acc & np.array([r["hit"] for r in train_rows], bool)).sum())


def fit_fold(rows, heldout_scene, k):
    """Fit on the 16 other scenes.  Does not inspect held-out labels at all."""
    train = [r for r in rows if r["scene"] != heldout_scene]
    # Prevent accidental dependency: delete label copies from rows given to fit? fit_threshold
    # needs training hit, so pass only training rows; held-out rows are never passed.
    t, fallback, _, _ = fit_threshold(train, k)
    hold = [r for r in rows if r["scene"] == heldout_scene]
    acc = acceptance_mask(hold, t) if not math.isinf(t) else np.zeros(len(hold), bool)
    a = int(acc.sum())
    labels = [r["hit"] for r in hold]
    if all(v is not None for v in labels):
        y = np.array(labels, bool)
        hc, w = int((acc & y).sum()), int((acc & ~y).sum())
    else:
        # used by the threshold-fitting leakage test: held-out labels are blank
        hc = w = None
    # training A/W for reporting
    ta, tc = _train_w(train, t)
    return {"fallback": fallback, "threshold": t, "train_n": len(train),
            "train_outputs": sum(r["output"] for r in train), "train_accepted": ta,
            "train_correct": tc, "train_wrong": ta - tc,
            "heldout_n": len(hold), "heldout_accepted": a, "heldout_correct": hc,
            "heldout_wrong": w}


def crossfit(rows, alpha, k):
    details = []
    for scene in sorted({r["scene"] for r in rows}):
        d = fit_fold(rows, scene, k)
        d["scene"] = scene
        d["alpha"] = alpha
        details.append(d)
    A = sum(d["heldout_accepted"] for d in details)
    C = sum(d["heldout_correct"] for d in details)
    W = sum(d["heldout_wrong"] for d in details)
    assert A == C + W
    risk = None if A == 0 else W / A
    cov = A / 6085
    valid = [d for d in details if d["heldout_accepted"] > 0]
    zero = [d for d in details if d["heldout_accepted"] == 0]
    over = [d for d in valid if 1 - d["heldout_correct"] / d["heldout_accepted"] > alpha]
    worst = max(valid, key=lambda d: 1 - d["heldout_correct"] / d["heldout_accepted"]) if valid else None
    finite = [d["threshold"] for d in details if math.isfinite(d["threshold"])]
    summary = {
        "alpha": alpha, "pooled_accepted": A, "pooled_correct": C, "pooled_wrong": W,
        "pooled_risk": risk, "pooled_coverage": cov,
        "excess_pp": None if risk is None else 100 * (risk - alpha),
        "valid_scenes": len(valid), "zero_accept_scenes": len(zero),
        "training_fallback_folds": sum(d["fallback"] for d in details),
        "over_alpha_scenes": len(over),
        "worst_scene": None if worst is None else worst["scene"],
        "worst_scene_risk": None if worst is None else 1 - worst["heldout_correct"] / worst["heldout_accepted"],
        "threshold_min": min(finite) if finite else None,
        "threshold_median": float(np.median(finite)) if finite else None,
        "threshold_max": max(finite) if finite else None,
        "details": details,
    }
    return summary


def controls(rows):
    out = []
    # fixed tau* from Phase I
    acc = acceptance_mask(rows, FROZEN_TAU)
    y = np.array([r["hit"] for r in rows], bool)
    A = int(acc.sum()); C = int((acc & y).sum())
    out.append({"method": "fixed_tau_phase1", "alpha": None, "accepted": A, "correct": C,
                "wrong": A - C, "risk": None if not A else (A - C) / A, "coverage": A / len(rows)})
    # accept every output (no-output cannot be accepted)
    outs = [r for r in rows if r["output"] == 1]
    C2 = sum(r["hit"] for r in outs); A2 = len(outs)
    out.append({"method": "accept_all_outputs", "alpha": None, "accepted": A2, "correct": C2,
                "wrong": A2 - C2, "risk": (A2 - C2) / A2, "coverage": A2 / len(rows)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    rows = eval_rows()
    summaries = []
    all_details = []
    for alpha, k in ALPHAS.items():
        s = crossfit(rows, alpha, k)
        all_details += s.pop("details")
        summaries.append(s)
    # CSV outputs
    with (out / "calibration_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["alpha", "scene", "fallback", "threshold", "train_n", "train_outputs", "train_accepted",
                  "train_correct", "train_wrong", "heldout_n", "heldout_accepted", "heldout_correct",
                  "heldout_wrong"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_details)
    with (out / "calibration_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["alpha", "pooled_accepted", "pooled_correct", "pooled_wrong", "pooled_risk",
                  "pooled_coverage", "excess_pp", "valid_scenes", "zero_accept_scenes",
                  "training_fallback_folds", "over_alpha_scenes", "worst_scene", "worst_scene_risk",
                  "threshold_min", "threshold_median", "threshold_max"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summaries)
    ctrl = controls(rows)
    with (out / "calibration_controls.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ctrl[0])); w.writeheader(); w.writerows(ctrl)
    (out / "calibration_results.json").write_text(json.dumps({
        "protocol": "Pose-Trust II v1.1", "input_rows": len(rows), "tau": FROZEN_TAU,
        "alphas": summaries, "controls": ctrl, "details": all_details,
    }, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summaries, indent=2))
    print(json.dumps(ctrl, indent=2))


if __name__ == "__main__":
    main()
