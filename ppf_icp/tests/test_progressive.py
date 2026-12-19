"""Regression tests for the staged budget, tie-breaking and evaluation boundary."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import live_stage
from progressive import breakdown, choose
from stages import finalists
from transfer_rank import pair_data


def test_momentum():
    pre = {0: 0.7, 1: 0.35, 2: 0.61}
    q = {0: 0.75, 1: 0.71, 2: 0.64}
    assert finalists(pre, q, 0, 1) == [0]
    assert finalists(pre, q, 1, 1) == [1]
    assert finalists({4: 1, 3: 1}, {4: 1, 3: 1}, 0, 1) == [3]
    assert finalists({}, {}, 1) == []


@pytest.mark.parametrize(
    "a,b,beta,k",
    [({1: 1}, {}, 0, 1), ({}, {}, 1, 0), ({}, {}, float("nan"), 1), ({}, {}, -1, 1)],
)
def test_bad_params(a, b, beta, k):
    with pytest.raises(ValueError):
        finalists(a, b, beta, k)


def fake_record():
    def p(score, err):
        return {
            "features": [score] * 4,
            "error": err,
            "translation": 0,
            "score_seconds": 0,
            "seconds": 0,
        }

    return {
        "row": {"key": "a", "s": 1, "o": 1, "v": 0.3, "valid_fraction": 0.91},
        "diameter": 100,
        "match": 0,
        "candidates": [
            {"poses": {"pre": p(1, 2), "robust": p(0.2, 1)}},
            {"poses": {"pre": p(0.8, 2), "robust": p(0.2, 9)}},
            {"poses": {"pre": p(0.5, 3), "robust": p(0.8, 10)}},
        ],
    }


def test_rollback_is_only_for_finalists():
    r = fake_record()
    result = choose(r, [2, 1], "E")
    assert result["rank"] == 3 and result["stage"] == "post" and result["hit"] == 0
    assert choose(r, [1], "E")["stage"] == "pre"
    assert choose(r, [], "E")["hit"] == 0
    assert breakdown(result, choose(r, [], "G")) == "empty"
    r["candidates"][2]["poses"]["robust"]["error"] = 0.9
    changed = choose(r, [2, 1], "E")
    assert changed["rank"] == 3 and changed["hit"] == 1


def test_pairwise_balancing():
    records = [{"candidates": [0] * n} for n in [0, 2, 3, 2]]
    x = np.arange(14).reshape(-1, 2)
    delta, labels, weights = pair_data(records, x, np.array([1, 0, 1, 0, 0, 1, 1]))
    assert len(delta) == 6
    np.testing.assert_array_equal(delta[:3], -delta[3:])
    np.testing.assert_array_equal(labels, [1, 1, 1, 0, 0, 0])
    np.testing.assert_allclose(weights, [1, 0.5, 0.5, 1, 0.5, 0.5])


@pytest.mark.parametrize(
    "arm,steps,scores",
    [
        ("E", 98, 34),
        ("F", 98, 34),
        ("H", 98, 34),
        ("I", 98, 34),
        ("D", 100, 25),
        ("C", 100, 25),
        ("Z", 100, 25),
        ("G", 400, 40),
        ("Z20", 400, 40),
    ],
)
def test_live_budget(monkeypatch, arm, steps, scores):
    calls = []
    checked = []

    class Mock:
        model = normals = np.ones((8, 3))
        diameter = 100
        obj = 1

        def __init__(self, *args):
            pass

        def features(self, pose):
            checked.append(1)
            return [0.5] * 4

    def solve(*args, **kwargs):
        calls.append((args[-1], kwargs))
        return args[4]

    monkeypatch.setattr(live_stage, "Verifier", Mock)
    monkeypatch.setattr(live_stage, "refine_visible", solve)
    monkeypatch.setattr(live_stage, "refine_occluded", solve)
    monkeypatch.setattr(live_stage, "model_info", lambda: {"1": {"diameter": 100}})
    result = live_stage.solve(
        Mock(),
        np.ones((4, 4)),
        np.ones((4, 4)),
        np.eye(3),
        (Mock.model, Mock.normals, [np.eye(4)] * 20),
        arm,
        {"diversity": 0.05, "beta": 1.0, "strength": 1.0},
    )
    assert result["rank"] == 1 and result["stage"] == "post"
    assert sum(c[1]["iterations"] for c in calls) == steps
    assert len(checked) == scores
    assert sum(c[1].get("start_iteration", 0) == 3 for c in calls) == (
        4 if arm in ("F", "I") else 0
    )


def test_object_route_only_learns_from_other_scenes():
    from rank_control import cross_validate, fit

    route, default = fit([(1, 0, 1), (2, 1, 0), (3, 1, 1)])
    assert default == "C" and route == {1: "Z", 2: "C", 3: "C"}

    def row(scene, r, z):
        return {
            mode: {"scene": scene, "object": 1, "key": str(scene), "hit": v}
            for mode, v in [("C", r), ("Z", z)]
        }

    for r, z in [(0, 1), (1, 0)]:
        assert cross_validate([row(1, 0, 1), row(2, r, z)], {1}, {2})[0]["route"] == "Z"
    with pytest.raises(ValueError):
        cross_validate([], {1}, {1})
