import numpy as np
from confidence import choose_from_kept, observable_signals, weighted_score, FROZEN_TAU


def mk(features):
    return {"poses": {"pre": {"features": list(features)},
                      "robust": {"features": list(features)}}}


def test_weighted_score():
    assert abs(weighted_score([1, 0, 0, 0]) - 0.6) < 1e-12
    assert abs(weighted_score([0, 1, 0, 0]) - 0.2) < 1e-12
    assert abs(FROZEN_TAU - 0.8232011479415311) == 0


def test_choose_from_kept_tie_prefers_post_then_lower_rank():
    c = [mk([1, 0, 0, 0]), mk([1, 0, 0, 0]), mk([0.5, 0, 0, 0])]
    # post and pre scores tie: post must win
    r = choose_from_kept(c, [0, 1], (0.6, 0.2, 0.1, 0.1))
    assert r["stage"] == "post" and r["rank0"] == 0
    # only same-score post ties -> earlier candidate
    r = choose_from_kept(c, [0, 1], (0.6, 0.2, 0.1, 0.1))
    assert r["rank0"] == 0


def test_observable_signals_ignore_label_fields():
    c = [{"poses": {"pre": {"features": [0.5, 0.5, 0.5, 0.5], "error": 99.0}, "robust": {"features": [0.6, 0.6, 0.6, 0.6], "error": 1.0}}},
         {"poses": {"pre": {"features": [0.4, 0.4, 0.4, 0.4], "error": 88.0}, "robust": {"features": [0.3, 0.3, 0.3, 0.3], "error": 2.0}}}]
    kept = [0, 1]
    a = observable_signals(c, kept)
    c2 = [dict(x, hit=0, mssd=1e9, oracle=0, possible=1, visible=0.01, category="wrong") for x in c]
    b = observable_signals(c2, kept)
    assert a == b
    assert abs(a["initial_best"] - 0.5) < 1e-12
    assert abs(a["initial_margin"] - 0.1) < 1e-12
    assert a["final_margin"] > 0
