"""Pre-ICP feature boundary, split isolation, ranking and downstream scoring."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import learn_rank as lr


def test_scenes_disjoint():
    for a, b in combinations(lr.SCENES.values(), 2):
        assert set(a).isdisjoint(b)
    assert set().union(*lr.SCENES.values()) == set(range(2, 21))


def test_finite_empty_and_single():
    assert lr.features([], [], [], 0, {}).shape == (0, len(lr.NAMES))
    x = lr.features([np.eye(4)], [[1, 0, 0, 1]], [0], 0, {"diameter": 100})
    assert np.isfinite(x).all()
    assert x[0, lr.NAMES.index("neighbors_0.2")] == 0


def test_distance_and_counts():
    moved = np.eye(4)
    moved[0, 3] = 10
    x = lr.features(
        [moved, np.eye(4)], [[1] * 4, [0] * 4], [10, 1], 200, {"diameter": 100}
    )
    assert np.allclose(x[:, lr.NAMES.index("nearest")], 0.1)
    assert np.allclose(x[:, lr.NAMES.index("neighbors_0.2")], 1)
    assert np.allclose(x[:, lr.NAMES.index("relative_votes")], [1, 0.1])
    with pytest.raises(ValueError):
        lr.features([moved], [[np.nan] * 4], [1], 2, {"diameter": 100})


def test_order_ties():
    assert lr.shortlist([]) == []
    assert lr.shortlist([0.2, 0.1, 0.1, 0.9], 3) == [0, 1, 3]
    assert lr.shortlist([0.3, 0.3, 0.3], 2) == [0, 1]


def test_downstream():
    rec = {
        "row": {"key": "example", "s": 16, "o": 1, "v": 0.8, "valid_fraction": 0.9},
        "match": 0,
        "diameter": 100,
        "candidates": [],
    }
    assert lr.choose(rec, [], "model")["hit"] == 0
    pre = {
        "error": 10,
        "translation": 3,
        "features": [0.8] * 4,
        "seconds": 0,
        "score_seconds": 0,
    }
    post = pre | {"error": 1, "features": [0.5] * 4}
    rec["candidates"] = [{"poses": {"pre": pre, "robust": post}}] * 6
    result = lr.choose(rec, [3, 5], "model")
    assert result["rank"] == 4 and result["stage"] == "pre"
    assert result["hit"] == 0 and result["possible"] == 1


def test_validation_rule():
    rows = [
        {"arm": name, "hits": hits, "mean_capped_loss": loss}
        for name, hits, loss in [
            ("b", 8, 0.35),
            ("a", 8, 0.35),
            ("c", 8, 0.4),
            ("d", 7, 0.1),
        ]
    ]
    assert lr.winner(rows) == "a"
