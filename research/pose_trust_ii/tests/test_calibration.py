import copy, math, random, sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from evaluate_calibration import fit_threshold, fit_fold, eval_rows, crossfit, ALPHAS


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


def test_heldout_labels_do_not_leak_into_fold_threshold_choice():
    rows = eval_rows()
    # one real fold (scene 4); take all 4 alphas to be sure
    for alpha, k in ALPHAS.items():
        base = fit_fold(rows, 4, k)
        rs = copy.deepcopy(rows)
        rnd = random.Random(20261222 + k)
        # Replace every held-out label by random 0/1; leave training labels untouched.
        for r in rs:
            if r["scene"] == 4:
                r["hit"] = rnd.randrange(2)
        ch = fit_fold(rs, 4, k)
        assert ch["threshold"] == base["threshold"]
        assert ch["fallback"] == base["fallback"]
        # decisions depend on scores and threshold only
        assert ch["heldout_accepted"] == base["heldout_accepted"]
        # training stats are identical (training labels untouched)
        assert ch["train_accepted"] == base["train_accepted"] and ch["train_wrong"] == base["train_wrong"]
