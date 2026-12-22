import copy, math, random, sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from evaluate_calibration import fit_threshold, fit_fold, eval_rows, crossfit, ALPHAS
from evaluate_risk import acceptance_mask


def row(score, hit, scene=1, output=1, key=None):
    return {"score_final": score, "hit": hit, "scene": scene, "output": output,
            "key": key or f"s{scene}_{score}"}


def test_integer_risk_boundary_exactly_five_percent():
    # 20 accepted, 1 wrong: 100*W == k*A (100 == 5*20) must be feasible.
    rows = [row(float(100 - i), 0 if i == 0 else 1) for i in range(20)]
    t, fallback, A, W = fit_threshold(rows, 5)
    assert not fallback and A == 20 and W == 1 and t == 81.0


def test_no_feasible_returns_inf_fallback():
    rows = [row(float(100 - i), 0) for i in range(20)]
    t, fallback, A, W = fit_threshold(rows, 5)
    assert math.isinf(t) and fallback and A == 0 and W == 0


def test_ties_are_never_split_by_threshold_groups():
    # top tie group of 2 both correct; then 3 wrong; at alpha 20% best A=2.
    rows = [row(10.0, 1, key="a"), row(10.0, 1, key="b")] + [row(9.0, 0, key=str(i)) for i in range(3)]
    t, fallback, A, W = fit_threshold(rows, 20)
    assert not fallback and t == 10.0 and A == 2 and W == 0


def test_dev_is_not_in_calibration_rows():
    rows = eval_rows()
    assert len(rows) == 6085 and len({r["key"] for r in rows}) == 6085
    assert all(r["panel"] != "dev" for r in rows)
    assert {r["scene"] for r in rows} == set(range(4, 21))
    assert sum(r["output"] for r in rows) == 5964 and sum(r["hit"] for r in rows) == 3697


def test_every_fold_heldout_labels_blank_no_leak_into_threshold_or_decisions():
    """Protocol §3: all 17 folds ×4 alphas, blank held-out hit then refit from candidates."""
    import numpy as np
    rows = eval_rows()
    scenes = sorted({r["scene"] for r in rows})
    for alpha, k in ALPHAS.items():
        for scene in scenes:
            base = fit_fold(rows, scene, k)
            rs = copy.deepcopy(rows)
            # EVERY held-out label blank; training labels for the other 16 scenes untouched.
            for r in rs:
                if r["scene"] == scene:
                    r["hit"] = None
            ch = fit_fold(rs, scene, k)
            assert ch["threshold"] == base["threshold"]
            assert ch["fallback"] == base["fallback"]
            assert ch["train_accepted"] == base["train_accepted"]
            assert ch["train_wrong"] == base["train_wrong"]
            assert ch["heldout_correct"] is None and ch["heldout_wrong"] is None
            # per-key acceptance decisions unchanged
            hold0 = [r for r in rows if r["scene"] == scene]
            hold1 = [r for r in rs if r["scene"] == scene]
            a0 = acceptance_mask(hold0, base["threshold"]) if math.isfinite(base["threshold"]) else np.zeros(len(hold0), bool)
            a1 = acceptance_mask(hold1, ch["threshold"]) if math.isfinite(ch["threshold"]) else np.zeros(len(hold1), bool)
            assert np.array_equal(a0, a1)
