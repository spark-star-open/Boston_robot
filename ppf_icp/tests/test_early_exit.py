"""Offline unit checks for the threshold and prefix budget."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import early_exit as ex


def candidate(score, error):
    return {
        "poses": {
            "robust": {
                "features": [score] * 4,
                "error": error,
                "translation": 2,
                "seconds": 0.2,
                "score_seconds": 0.05,
            },
            "pre": {
                "features": [0.2] * 4,
                "error": 44,
                "translation": 1,
                "seconds": 0.0,
                "score_seconds": 0.05,
            },
        }
    }


def pair(n=6):
    rec = {
        "row": {"key": "one", "o": 7, "s": 6, "v": 1, "valid_fraction": 1},
        "candidates": (
            [candidate(0.75, 10.0) for _ in range(5)] + [candidate(0.90, 2.0)]
        )[:n],
        "diameter": 100,
        "match": 0.5,
        "init": 0.3,
        "verify_init": 0.2,
    }
    return ex.replay(rec, [0.25] * 4)


def test_threshold_equality_ties_and_no_double_charge():
    a, b = pair()
    assert a["score"] == 0.75 and a["rank"] == 1 and b["rank"] == 6
    early = ex.adaptive((a, b), 0.75)
    assert early["stop"] == 1 and early["count"] == 5
    assert early["hit"] == 0  # equal to 0.1d is a miss
    assert early["seconds"] == pytest.approx(1 + 5 * 0.3)
    late = ex.adaptive((a, b), 0.76)
    assert late["stop"] == 0 and late["hit"] == 1
    assert late["seconds"] == pytest.approx(1 + 6 * 0.3)
    assert ex.summarize([early], [b])["lost_vs20"] == 1


def test_exit_does_not_inspect_labels_or_later_score():
    a, b = pair()
    changed = (a | {"hit": 1}, b | {"score": 1.0, "hit": 0})
    assert ex.adaptive(changed, 0.75)["stop"] == 1
    assert ex.adaptive(changed, 0.76)["stop"] == 0


@pytest.mark.parametrize("n", [0, 1, 5])
def test_missing_and_short_lists_never_invent_savings(n):
    a, b = pair(n)
    result = ex.adaptive((a, b), 0.0)
    assert result["stop"] == 0 and result["count"] == n
    assert result["seconds"] == a["seconds"] == b["seconds"]
    if n == 0:
        assert result["hit"] == 0 and result["score"] is None


def test_admissibility_first_then_savings_then_higher_threshold():
    a, b = pair()
    low = (a | {"score": 0.25}, b)
    best, grid = ex.fit([low, (a, b)])
    assert len(grid) == 102 and not grid[25]["eligible"]
    assert best["threshold"] == 0.75 and best["hits"] == 1
    assert best["stops"] == 1 and best["seconds_saved"] == pytest.approx(0.3)


def test_paired_interval_resamples_scenes_together():
    a, b = pair()
    comparison = ex.contrast([b], [a])
    assert comparison["low"] == comparison["high"] == -100
    assert comparison["delta_ms"] == pytest.approx(-300)
    assert comparison["low_ms"] == comparison["high_ms"] == comparison["delta_ms"]
