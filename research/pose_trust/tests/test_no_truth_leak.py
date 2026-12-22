"""The decision layer must not depend on any label-derived field.

This test exercises the pure decision functions (weighted score, choice,
acceptance) and checks that shuffling all truth-derived columns leaves the
chosen ranks/scores and the acceptance masks unchanged.
"""
import copy, random
import numpy as np
from confidence import choose_from_kept, weighted_score, FROZEN_TAU


def make_fake_records(rng):
    out = []
    for k in range(20):
        cands = []
        for i in range(int(rng.integers(1, 6))):
            fpre = rng.random(4).tolist(); fpost = rng.random(4).tolist()
            cands.append({"poses": {"pre": {"features": fpre, "error": rng.random()},
                                    "robust": {"features": fpost, "error": rng.random()}},
                          "votes": int(rng.integers(1, 100))})
        out.append(cands)
    return out


def test_shuffling_labels_leaves_choices_and_acceptance_unchanged():
    rng = np.random.default_rng(7); random.seed(7)
    records = make_fake_records(rng)
    kept = [list(range(min(5, len(c)))) for c in records]
    base = []
    for c, k in zip(records, kept):
        ch = choose_from_kept(c, k)
        base.append((ch["rank0"], ch["stage"], ch["score"], ch["score"] >= FROZEN_TAU))
    # attach noisy label fields and shuffle them across records
    labels = [{"hit": int(rng.integers(0,2)), "mssd": float(rng.random()), "error": float(rng.random()),
               "oracle": float(rng.random()), "possible": int(rng.integers(0,2)),
               "regret": float(rng.random()), "category": random.choice(["hit","wrong"]),
               "visible": float(rng.random()), "valid": float(rng.random())} for _ in records]
    shuffled = copy.deepcopy(labels); random.shuffle(shuffled)
    for c, lab in zip(records, shuffled):
        for x in c:
            for key, val in lab.items():
                x[key] = val
            for p in x["poses"].values():
                p.update({k: lab[k] for k in ("error", "hit") if k in lab})
    after = []
    for c, k in zip(records, kept):
        ch = choose_from_kept(c, k)
        after.append((ch["rank0"], ch["stage"], ch["score"], ch["score"] >= FROZEN_TAU))
    assert after == base
