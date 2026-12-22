import numpy as np
from evaluate_risk import bootstrap, compute_scene_stats, primary_summary, random_risks


def row(scene, obj, output, hit, score):
    return {"scene": scene, "object": obj, "output": output, "hit": hit, "score_final": score,
            "visibility": 0.9, "panel": "test", "key": f"{scene}_{obj}_{output}"}


def test_output_conditioned_random_baseline_hand_example():
    rows = []
    # scene 1: n=5, outputs=4, correct=2, accepted=2, accepted_correct=2
    for hit, out, sc in [(1,1,0.95),(1,1,0.9),(0,1,0.5),(0,1,0.2),(0,0,0)]:
        rows.append(row(1,1,out,hit,sc))
    # scene 2: n=5, outputs=3, correct=1, accepted=1, accepted_correct=0
    for hit, out, sc in [(0,1,0.9),(0,0,0),(0,0,0),(1,1,0.1),(0,1,0.2)]:
        rows.append(row(2,2,out,hit,sc))
    tau = 0.8232011479415311
    out, st = primary_summary(rows, tau)
    assert out["n"] == 10 and out["outputs"] == 7 and out["accepted"] == 3 and out["accepted_correct"] == 2
    assert np.isclose(out["risk"], 1/3)
    # primary baseline samples from outputs O_s; expected correct = A1*C1/O1 + A2*C2/O2 = 1 + 1/3
    assert np.isclose(out["random_out_risk"], 1 - (1 + 1/3) / 3)
    assert np.isclose(out["delta_out_pp"], 100 * ((1 - (1 + 1/3) / 3) - 1/3))
    # secondary all-request baseline includes no-output in N_s
    assert np.isclose(out["random_all_risk"], 1 - (2*2/5 + 1*1/5) / 3)
    assert out["coverage_total"] == 0.3


def test_zero_acceptance_risk_is_none_and_not_improved():
    rows = [row(1,1,1,1,0.2), row(1,1,1,0,0.1), row(1,1,0,0,0)]
    out, st = primary_summary(rows, 0.8232011479415311)
    assert out["accepted"] == 0
    assert out["risk"] is None and out["delta_out_pp"] is None
    assert out["scenes_with_positive_output_baseline_delta"] == 0
    assert random_risks(st)["random_out"] is None


def test_zero_scene_excluded_from_equal_mean():
    # one scene has accepted=0; equal mean must only use valid scene
    rows = [row(1,1,1,1,0.9), row(1,1,1,0,0.9), row(2,2,0,0,0.1)]
    out, st = primary_summary(rows, 0.8232011479415311)
    assert out["scenes_valid"] == 1 and out["scenes_total"] == 2
    assert out["scene_equal_risk"] == 0.5


def test_bootstrap_coverage_defined_for_zero_accept_draws():
    # two equal scenes: scene1 accepts all 10, scene2 accepts none of 10.
    # bootstrap mean coverage must be 0.5, not 2/3 (coverage=0 draws must stay 0).
    stats = {1: {"n": 10, "outputs": 10, "correct": 5, "accepted": 10, "accepted_correct": 5},
             2: {"n": 10, "outputs": 10, "correct": 5, "accepted": 0, "accepted_correct": 0}}
    b = bootstrap(stats, n_boot=10000, seed=1)
    assert b["invalid_draws"] > 0
    assert abs(b["coverage_mean"] - 0.5) < 0.01
    assert b["coverage_ci95"][0] == 0.0
