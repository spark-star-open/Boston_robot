"""Checks for the pre-ICP gate and its paired denominators."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import adaptive


def record():
    def obs(score, error):
        return {
            "features": [score] * 4,
            "error": error,
            "translation": 1,
            "seconds": 0.05,
            "score_seconds": 0.01,
        }

    return {
        "row": {"key": "one", "o": 3, "s": 2, "v": 1, "valid_fraction": 1},
        "candidates": [
            {
                "poses": {
                    "pre": obs(q, 9),
                    "robust": obs(0.80, 10),
                    "zbuf": obs(0.81, 8),
                }
            }
            for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.75)
        ],
        "diameter": 100,
        "match": 0.4,
    }


def replay(rec, policy):
    return adaptive.replay(rec, [0.25] * 4, policy)


def test_gate_uses_selected_initial_scores_including_equality():
    rec = record()
    votes = adaptive.select(replay(rec, "votes"), 0.75)
    joint = adaptive.select(replay(rec, "score"), 0.75)
    assert votes["solver"] == "robust" and votes["quality"] == 0.50
    assert joint["solver"] == "zbuf" and joint["quality"] == 0.75
    assert votes["selected_ppf_ranks"] == "1/2/3/4/5"
    assert joint["selected_ppf_ranks"] == "2/3/4/5/6"
    assert joint["refined"] == 5
    assert joint["seconds"] == pytest.approx(0.4 + 11 * 0.06)


def test_solver_is_insensitive_to_post_observations_and_labels():
    rec = record()
    for c in rec["candidates"]:
        c["poses"]["pre"]["error"] = 0
        for mode in adaptive.SOLVERS:
            c["poses"][mode]["features"] = [0.99] * 4
            c["poses"][mode]["error"] = 20 if mode == "zbuf" else 1
    rec["row"]["v"] = 0.2
    assert adaptive.select(replay(rec, "score"), 0.75)["solver"] == "zbuf"
    assert adaptive.select(replay(rec, "votes"), 0.75)["solver"] == "robust"


def test_empty_no_solver_no_imputed_degradation():
    options = replay(record() | {"candidates": []}, "score")
    decision = adaptive.select(options, 0.5)
    assert decision["solver"] is decision["quality"] is None
    assert decision["hit"] == 0
    stats = adaptive.summary([decision])
    assert stats["n_empty"] == 1
    assert stats["degradation_rate"] is None


def test_final_solver_oracle_and_candidate_oracle_differ():
    options = replay(record(), "score")
    assert options["robust"]["degraded"] == options["robust"]["lost"] == 5
    assert options["robust"]["hit"] == 0  # Exact MSSD threshold is a miss.
    assert options["zbuf"]["improved"] == 5
    assert options["zbuf"]["hit"] == 1
    neither = options | {"zbuf": options["robust"]}
    table = adaptive.complement([options, neither])
    assert table["zbuf_only"] == table["neither"] == 1
    assert table["solver_oracle_hits"] == 1
    assert table["candidate_oracle_hits"] == 2


def test_contrast_requires_common_shortlist():
    a, b = replay(record(), "votes"), replay(record(), "score")
    with pytest.raises(ValueError, match="Candidate pools"):
        adaptive.contrast([a["robust"]], [b["zbuf"]])
    delta = adaptive.contrast([a["robust"]], [a["zbuf"]])
    assert delta["gains"] == 1 and delta["delta_pp"] == 100


def test_fit_shares_threshold_requires_support_and_breaks_ties():
    good = replay(record(), "score")
    bad = replay(record(), "votes")
    groups = {p: [good] * 10 + [bad] * 10 for p in adaptive.POLICIES}
    best, grid = adaptive.fit(groups)
    assert len(grid) == 19 and best["threshold"] == 0.75
    assert best["score_robust"] == 10 and best["votes_zbuf"] == 10
    assert not grid[0]["eligible"] and not grid[-1]["eligible"]
