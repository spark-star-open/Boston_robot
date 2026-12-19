"""Synthetic checks of symmetry, budget, label isolation and pool attribution."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import diversity as dv

INFO = {"diameter": 100}
WEIGHTS = [0.6, 0.2, 0.1, 0.1]


def pose(x=0, rotvec=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[0, 3] = x
    return T


def test_virtual_sphere_distance_matches_six_axis_extremes():
    axes = np.vstack((np.eye(3), -np.eye(3))) * 50
    left = pose(7, [0.8, -0.4, 1.2])
    right = pose(-5, [0.2, 0.3, 0.6])
    actual = dv.pose_distances([left, right], INFO)
    diff = axes @ (left - right)[:3, :3].T + (left - right)[:3, 3]
    expected = np.sqrt(np.sum(diff**2) / len(axes)) / INFO["diameter"]
    np.testing.assert_allclose(actual, [[0, expected], [expected, 0]])


def test_discrete_symmetry_applies_off_center_translation_in_object_frame():
    # T-LESS 25/26 have a 180 degree symmetry with -14 mm translation.
    symmetry = pose(-14, [0, 0, np.pi])
    info = INFO | {"symmetries_discrete": [symmetry.ravel().tolist()]}
    world = pose(15, [0.4, 1.2, 0.3])
    poses = [world, world @ symmetry, world @ pose(0, [0, 0, np.pi])]
    d = dv.pose_distances(poses, info)
    assert d[0, 1] < 1e-7 and d[0, 2] == pytest.approx(0.14)
    assert dv.pose_distances(poses, INFO)[0, 1] > 0.8
    np.testing.assert_allclose(d, d.T)


def test_axis_roll_is_equivalent_but_end_for_end_flip_is_distinct():
    info = INFO | {"symmetries_continuous": [{"axis": [0, 2, 0], "offset": [10, 0, 0]}]}
    poses = [pose(), pose(20, [0, np.pi, 0]), pose(0, [np.pi, 0, 0])]
    d = dv.pose_distances(poses, info)
    assert d[0, 1] < 1e-7 and d[0, 2] > 0.8
    assert dv.select_diverse(poses, [1, 0.99, 0.98], info, 2, 0.05) == [0, 2]
    assert dv.select_cluster(poses, [1, 0.99, 0.98], info, 2) == [0, 2]


def test_greedy_refreshes_distance_and_backfills_without_duplicates():
    poses = [pose(x) for x in [0, 0, 80, 79, 40]]
    scores = [1, 0.99, 0.98, 0.98, 0.97]
    # 79 mm is also far from zero, but redundant once 80 mm has been chosen.
    assert dv.select_diverse(poses, scores, INFO, 3, 0.05) == [0, 2, 4]
    assert dv.select_diverse(poses, scores, INFO, 3, 0) == [0, 1, 2]
    assert dv.select_cluster(poses, scores, INFO, 7) == [0, 2, 4, 1, 3]
    assert dv.select_diverse([pose()] * 3, [0.2] * 3, INFO, 7, 0.1) == [0, 1, 2]
    assert dv.select_diverse([], [], INFO, 5, 0.05) == []


@pytest.mark.parametrize(
    "k,scores,weight",
    [(0, [1], 0), (1, [], 0), (1, [1], -1), (1, [np.nan], 0), (1, [1], np.nan)],
)
def test_invalid_inputs(k, scores, weight):
    with pytest.raises(ValueError):
        dv.select_diverse([pose()], scores, INFO, k, weight)


def test_quality_gap_above_reward_cap_cannot_enter_shortlist():
    poses = [pose()] * 5 + [pose(200)]
    assert dv.select_diverse(poses, [0.9] * 5 + [0.849], INFO, 5, 0.05) == list(
        range(5)
    )


def _example():
    def state(x, score, error):
        return {
            "features": [score] * 4,
            "pose": pose(x).tolist(),
            "error": error,
            "translation": 2.0,
            "seconds": 1.0,
            "score_seconds": 0.1,
        }

    candidates = [
        {
            "votes": 10,
            "poses": {"pre": state(0, 0.90, 10), "robust": state(0, 0.91, 10)},
        }
        for _ in range(5)
    ]
    candidates.append(
        {
            "votes": 8,
            "poses": {"pre": state(80, 0.89, 12), "robust": state(80, 0.95, 5)},
        }
    )
    return {
        "row": {
            "key": "x",
            "s": 9,
            "o": 2,
            "i": 1,
            "j": 0,
            "v": 0.9,
            "valid_fraction": 1,
        },
        "diameter": 100,
        "match": 1,
        "candidates": candidates,
    }


def test_replay_no_label_leakage_and_distinguishes_pool_from_final_rescue():
    record = _example()
    rows = dv._replay(record, INFO, WEIGHTS, [0.05])
    assert rows["joint5"]["hit"] == 0  # MSSD equals threshold.
    div = rows["div0.05"]
    assert div["selected_ppf_ranks"] == "1/2/3/4/6"
    assert (div["rank"], div["hit"]) == (6, 1)
    assert div["seconds"] - div["shortlist_ms"] / 1000 == pytest.approx(1 + 11 * 1.1)
    diag, _ = dv._diagnostics(record, rows, INFO, WEIGHTS, "div0.05", 0.05)
    assert diag["base_failure"] == "shortlist"
    assert diag["best_viable_joint_rank"] == 6 and diag["div0.05_outcome"] == "hit"

    robust = record["candidates"][-1]["poses"]["robust"]
    robust["error"] = 99
    changed = dv._replay(record, INFO, WEIGHTS, [0.05])["div0.05"]
    assert changed["hit"] == 0 and changed["rank"] == 6
    robust["features"], robust["error"] = [0.1] * 4, 5
    revised = dv._replay(record, INFO, WEIGHTS, [0.05])
    assert revised["div0.05"]["selected_ppf_ranks"] == div["selected_ppf_ranks"]
    assert revised["div0.05"]["possible"] == 1 and not revised["div0.05"]["hit"]
    summary = dv._transitions([revised], "div0.05")
    assert summary["pool_recovered"] == 1 and summary["rescued"] == 0


def test_zero_candidates_count_as_failure():
    record = _example() | {"candidates": []}
    rows = dv._replay(record, INFO, WEIGHTS, [0.05])
    row, details = dv._diagnostics(record, rows, INFO, WEIGHTS, "div0.05", 0.05)
    assert not details and not row["joint5_hit"] and row["div0.05_outcome"] == "no_ppf"
