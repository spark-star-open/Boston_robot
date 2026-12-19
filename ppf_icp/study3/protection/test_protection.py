import numpy as np
from replay import contrast, evaluate, select


def test_diversity_uses_pose_and_skips_duplicates():
    scores = {i: 1 - i * 0.05 for i in range(11)}
    poses = {i: np.eye(4) for i in range(10)}
    poses[8][0, 3] = 5
    choices = select(scores, scores, poses, {"diameter": 10.0})
    assert choices["I1P2D1"] == [0, 1, 2, 8]
    assert choices["I2P2"] == [0, 1, 2, 3]
    assert choices["I1P3"] == [0, 1, 2, 3]
    assert choices["P"] == [0, 1, 2, 3]


def test_protected_seats_do_not_change_probe_pool():
    s0 = {i: 0.8 for i in range(11)}
    s3 = {i: i / 10 for i in range(11)}
    poses = {i: np.eye(4) for i in range(10)}
    choices = select(s0, s3, poses, {"diameter": 10})
    assert choices["P"] == [9, 8, 7, 6]
    assert choices["I2P2"] == [0, 1, 9, 8]
    assert choices["I1P3"] == [0, 9, 8, 7]
    assert choices["I1P2D1"] == [0, 9, 8, 7]


def test_empty_and_sparse():
    assert all(v == [] for v in select({}, {}, {}, {}).values())
    assert all(v == [0] for v in select({0: 0}, {0: 0}, {}, {}).values())
    assert evaluate([], [], 10)["hit"] == 0


def test_rollback_and_strict_threshold():
    record = {
        "pre": {"features": [1] * 4, "error": 1},
        "robust": {"features": [0] * 4, "error": 0},
    }
    result = evaluate([{"poses": record}], [0], 10)
    assert result["stage"] == "pre" and not result["hit"] and result["possible"]
    record["robust"]["features"] = [1] * 4
    assert evaluate([{"poses": record}], [0], 10)["stage"] == "post"


def test_gain_loss_categories():
    c = np.array([True, False, False, True])
    p = np.array([False, True, False, True])
    assert contrast(c, p, ~p) == {
        "gained": 2,
        "lost": 2,
        "rescued_63": 1,
        "sacrificed_164": 1,
        "gained_both_miss": 1,
        "lost_both_hit": 1,
    }
