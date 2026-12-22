#!/usr/bin/env python3
"""Observable confidence signals for the frozen PPF+ICP pose-selection pipeline.

No ground truth is read in this module.  Features are produced by the existing
``Verifier`` from the observation and CAD; ``votes`` and ranks come from PPF.
"""
from __future__ import annotations

import numpy as np

WEIGHTS = (0.6, 0.2, 0.1, 0.1)
# Median of the 99 final-only C scores on the 100 dev instances (protocol §2.1).
FROZEN_TAU = 0.8232011479415311


def weighted_score(features, weights=WEIGHTS) -> float:
    f = np.asarray(features, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if f.shape != (4,) or w.shape != (4,) or not np.isfinite(f).all():
        raise ValueError(f"expected four finite features, got {f.shape}")
    return float(np.dot(f, w))


def choose_from_kept(candidates, kept, weights=WEIGHTS):
    """Replay the C-arm arithmetic on a shortlist, without using error labels.

    ``kept`` is a list of 0-based candidate indices (sorted ascending, as in
    progressive.choose).  Post/robust poses come before pre poses in the max,
    matching ``report.decision`` with modes ['post', 'pre'] (ties -> earlier
    post, then earlier PPF rank).

    Returns dict(rank0, stage, score) using 0-based rank0.
    """
    kept = sorted(int(i) for i in kept)
    if len(kept) != len(set(kept)) or any(i < 0 or i >= len(candidates) for i in kept):
        raise ValueError("bad kept indices")
    best = None
    # pool order: post for each kept candidate, then pre for each kept candidate
    for i in kept:
        p = candidates[i]["poses"]["robust"]
        sc = weighted_score(p["features"], weights)
        if best is None or sc > best["score"]:
            best = {"rank0": i, "stage": "post", "score": sc}
    for i in kept:
        p = candidates[i]["poses"]["pre"]
        sc = weighted_score(p["features"], weights)
        if sc > best["score"]:
            best = {"rank0": i, "stage": "pre", "score": sc}
    return best


def observable_signals(candidates, kept, weights=WEIGHTS):
    """Return confidence signals that use only candidate features/structure.

    ``candidates`` is the measure record candidate list (all up to 20 PPF
    proposals), ``kept`` the top-5 initial-score indices.  The caller decides
    whether the fixed pipeline produced an output.  When there is no output we
    return None for all score fields; the evaluator handles this separately.
    """
    if not candidates:
        return {"n_candidates": 0, "initial_best": None, "initial_margin": None,
                "score_final": None, "final_margin": None}
    s0 = np.array([weighted_score(c["poses"]["pre"]["features"], weights)
                   for c in candidates], dtype=np.float64)
    initial_best = float(s0.max())
    initial_margin = float(np.sort(s0)[-1] - np.sort(s0)[-2]) if len(s0) >= 2 else None
    if kept:
        chosen = choose_from_kept(candidates, kept, weights)
        # For each kept candidate, take the better of its pre and post score.
        profile = []
        for i in kept:
            post = weighted_score(candidates[i]["poses"]["robust"]["features"], weights)
            pre = weighted_score(candidates[i]["poses"]["pre"]["features"], weights)
            profile.append(max(post, pre))
        final_margin = float(np.sort(profile)[-1] - np.sort(profile)[-2]) if len(profile) >= 2 else None
        return {"n_candidates": len(candidates), "initial_best": initial_best,
                "initial_margin": initial_margin, "score_final": chosen["score"],
                "final_margin": final_margin, "chosen_stage": chosen["stage"],
                "chosen_rank0": chosen["rank0"]}
    return {"n_candidates": len(candidates), "initial_best": initial_best,
            "initial_margin": initial_margin, "score_final": None, "final_margin": None,
            "chosen_stage": None, "chosen_rank0": None}
