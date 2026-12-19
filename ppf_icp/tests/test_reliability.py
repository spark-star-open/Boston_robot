"""Offline checks for ablation bookkeeping, including missing predictions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import diagnose
import evaluate
import report
import sampling


def record():
    def pose(score, error, fit):
        return {
            "features": [score] * 4,
            "error": error,
            "fitness": fit,
            "rmse": 0.7,
            "translation": error,
            "seconds": 1,
            "score_seconds": 0.1,
        }

    return {
        "row": {"key": "r", "s": 2, "o": 3, "v": 0.9, "valid_fraction": 0.9},
        "diameter": 100,
        "match": 2,
        "verify_init": 0.1,
        "init": 0.3,
        "candidates": [
            {"poses": {"pre": pose(0.9, 5, 0.6), "robust": pose(0.6, 14, 0.8)}},
            {"poses": {"pre": pose(0.4, 23, 0.4), "robust": pose(0.7, 11, 0.5)}},
        ],
    }


def decide(r, rollback):
    modes = ["robust", "pre"] if rollback else ["robust"]
    return report.decision(r, modes, "joint", [0.25] * 4, "G" if rollback else "F")


def test_rollback_only_changes_selection_with_better_observed_score():
    r = record()
    assert decide(r, False)["rank"] == 2
    selected = decide(r, True)
    assert (selected["rank"], selected["stage"], selected["hit"]) == (1, "pre", 1)
    r["candidates"][0]["poses"]["pre"]["error"] = 20
    assert decide(r, True)["hit"] == 0
    assert decide(r, True)["rank"] == 1
    assert decide(r, True)["regret"] == 9
    r["candidates"][0]["poses"]["pre"]["features"] = [0.7] * 4
    assert decide(r, True)["stage"] == "robust"


def test_missing_is_miss_but_not_spurious_zero_and_threshold_is_strict():
    r = record()
    rows = [decide(r, True), decide(r | {"candidates": []}, True)]
    s = report.summarize(rows)
    assert s["median_mssd"] == 5 and s["recall"] == 0.5 and s["pred"] == 1
    r["candidates"][0]["poses"]["pre"]["error"] = 10.0
    assert decide(r, True)["hit"] == 0


def test_weight_search_deterministic_and_normalized():
    w, _ = report.fit_weights([record()], "robust")
    assert min(w) > 0 and sum(w) == pytest.approx(1.0)
    assert w == [0.25] * 4


def test_so3_projection_and_no_modification():
    p = np.diag([0.5, 1.1, -1, 1])
    p[:3, 3] = [1, 2, 3]
    corr = evaluate.proper_pose(p)
    assert p[0, 0] == 0.5
    assert np.linalg.det(corr[:3, :3]) == pytest.approx(1)
    np.testing.assert_allclose(corr[:3, :3].T @ corr[:3, :3], np.eye(3))
    np.testing.assert_array_equal(corr[:, 3], p[:, 3])


def test_stride_and_preprocessing():
    im = np.full((6, 6), 100.0)
    im[-1, -1] = 900
    mask = np.ones_like(im, bool)
    assert len(sampling.points(im, mask, np.eye(3), "s4r5raw")) == 4
    assert len(sampling.points(im, mask, np.eye(3), "s1r10sor")) == 35
    k = np.diag([200, 200, 1])
    assert len(sampling.points(im, mask, k, "s1r5vox")) == 5


def test_partial_config_does_not_win():
    a = {"n": 99, "hit5": 90, "capped_norm5": 0.2, "match_s": 0.5}
    b = a | {"n": 100, "hit5": 60}
    assert diagnose.choice([a, b]) == b


def test_paired_bootstrap_keeps_scenes_and_checks_identity():
    from robustness import paired_bootstrap

    a = [
        {"scene": 1, "key": "x", "arm": "a", "hit": 0},
        {"scene": 1, "key": "y", "arm": "a", "hit": 1},
    ]
    b = [x | {"arm": "b", "hit": 1} for x in a]
    report = paired_bootstrap(a, b)
    assert report["delta_pp"] == report["low"] == report["high"] == 50
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[::-1])


def test_preselection_never_uses_refined_score_or_error_and_bills_all_initials():
    from shortlist import indices, pick

    weights = [0.25] * 4
    r = record()
    r["candidates"][1]["poses"]["robust"]["features"] = [1.0] * 4
    winner = pick(r, weights, "robust", 1, "score")
    assert winner["rank"] == 1
    assert winner["stage"] == "pre"
    assert winner["seconds"] == pytest.approx(2 + 0.1 + 0.3 + 3 * 1.1)
    r["candidates"][1]["poses"]["pre"]["features"] = [0.91] * 4
    assert pick(r, weights, "robust", 1, "score")["rank"] == 2
    assert pick(r, weights, "robust", 1, "votes")["rank"] == 1
    assert indices([[0.1] * 4, [0.7] * 4, [0.95] * 4], weights, 2, "hybrid") == [0, 2]
    assert indices([[0.6] * 4] * 3, weights, 1, "score") == [0]
    assert indices([], weights, 5, "score") == []


def test_merge_requires_identical_observations_and_counts_both_matches():
    from density import merge

    a = record() | {"config": "mesh75-s2r5vox", "n": 5}
    b = a | {"config": "mesh50-s2r5vox", "match": 4}
    select = merge([a, b], 2)
    assert len(select["candidates"]) == 2 and select["match"] == 6
    with pytest.raises(ValueError):
        merge([a, b | {"config": "mesh50-s1r5vox"}], 2)
    with pytest.raises(ValueError):
        merge([a, b], 3)


def test_mask_perturbation_does_not_wrap_or_modify_observation():
    from stress import perturb

    mask = np.eye(12, dtype=bool)
    z = np.full_like(mask, 100, dtype=float)
    shifted = perturb(z, mask, "right3", "01_0300_03")[1]
    assert not shifted[:, :3].any() and shifted.sum() == 9
    first = perturb(z, mask, "drop30", "01_0300_03")[0]
    second = perturb(z, mask, "drop30", "01_0300_03")[0]
    np.testing.assert_array_equal(first, second)
    assert np.all(z == 100) and mask.sum() == 12


def test_symmetry_and_failure_partition():
    from slices import errors, labels

    rows = [
        {"mssd": v, "hit": h, "possible": p}
        for v, h, p in [("", 0, 0), ("11", 0, 0), ("12", 0, 1), ("3", 1, 1)]
    ]
    summary = errors(rows)
    assert [
        summary[k] for k in ["hits", "no_output", "all_failed", "selection_failed"]
    ] == [1, 1, 1, 1]
    r = {"visible": 0.5, "valid": 0.91, "object": "3", "scene": 1}
    label = dict(labels(r, {"symmetries_discrete": [1]}, set(), {3}))
    assert label["visibility"] == "medium"
    assert label["symmetry"] == "discrete" and label["dev_identity"] == "new"


def test_same_surface_seed_and_distinct_repeats():
    from types import SimpleNamespace

    from surface import sample_surface

    mesh = SimpleNamespace(vertices=np.eye(3), triangles=[[0, 1, 2]])
    a = sample_surface(mesh, 10)[0]
    b = sample_surface(mesh, 10, seed=261211)[0]
    c = sample_surface(mesh, 10, seed=261212)[0]
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    np.testing.assert_allclose(a.sum(1), 1)


def test_no_mask_and_empty_mask_predict():
    from predict import Predictor, observation

    with pytest.raises(ValueError):
        observation(1, 1)
    with pytest.raises(ValueError):
        observation(1, 1, 0, "mask.png")
    model = Predictor.__new__(Predictor)
    model.obj = 1
    d = np.ones((10, 10))
    m = np.zeros_like(d, dtype=bool)
    prediction = model.predict(d, m, np.eye(3))
    assert prediction["n_ppf"] == 0 and prediction["choice"] is None
    with pytest.raises(ValueError):
        model.predict(d, m, np.eye(3), top=0)
