"""Small numerical checks plus archive-based end-to-end validation."""

import csv
import json

import numpy as np
import pilot
from sklearn.metrics import roc_auc_score


def test_scene_resampling_counts_ties():
    scenes = np.repeat(np.arange(3), 4)
    scores = np.array([0.4, 0.2, 0.4, 0.9, 0.3, 0.5, 0.2, 0.8, 0.7, 0.7, 0.1, 0.3])
    y = np.tile([1, 0, 0, 1], 3)
    mult = np.array([[1, 1, 1], [0, 2, 1], [2, 0, 1], [0, 0, 3]])
    wanted = [roc_auc_score(y, scores, sample_weight=row[scenes]) for row in mult]
    np.testing.assert_allclose(pilot.auc_draws(y, scores, scenes, mult), wanted)


def test_held_out_targets_do_not_affect_predictions():
    scenes = np.repeat(np.arange(3), 6)
    y = np.tile([1, 0, 1, 0, 0, 1], 3)
    x = np.arange(36).reshape(-1, 2)
    p = pilot.crossfit(x, y, scenes)
    y[scenes == 1] = 1 - y[scenes == 1]
    q = pilot.crossfit(x, y, scenes)
    np.testing.assert_array_equal(p[scenes == 1], q[scenes == 1])


def test_keeps_ppf_order_on_ties_and_counts_missing_as_failure():
    assert pilot.select([], "score") == {"ordered4": "", "top1": 0, "top4": 0}
    trial = [{"score": 1, "hit": int(i == 4), "rank": i} for i in range(5, 0, -1)]
    assert pilot.select(trial, "score") == {"ordered4": "1/2/3/4", "top1": 0, "top4": 1}


def test_final_ties_and_strict_threshold():
    rows = [
        {
            "rank": i,
            "error20": 1.0,
            "error0": 0.5,
            "threshold": 1.0,
            "s0": 0.8,
            "s20": 0.8,
        }
        for i in (2, 1)
    ]
    choice = pilot.final_choice(rows, "2/1")
    assert choice == {"rank": 1, "stage": "post", "mssd": 1.0, "final": 0}
    rows[0]["s0"] = 0.9
    assert pilot.final_choice(rows, "2/1")["final"] == 1
    assert pilot.final_choice(rows, "1")["final"] == 0
    assert pilot.final_choice(rows, "")["final"] == 0


def test_archive_reproduction(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    trajectory = pilot.ROOT / "study3/budget/early.csv"
    pilot.run(trajectory if trajectory.exists() else None)
    with (tmp_path / "summary.csv").open() as fp:
        summary = {r["method"]: r for r in csv.DictReader(fp)}
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert (meta["n"], meta["empty"], meta["positives"], meta["oracle"]) == (
        480,
        15,
        920,
        258,
    )
    assert summary["potential"]["final"] == "240"
    assert summary["s0"]["top4"] == "231" and summary["potential"]["top4"] == "246"
    assert summary["s3"]["top1"] == "215" and summary["s3"]["top4"] == "247"
    assert all(
        set(features) <= {"s0", "s3", "delta", "slope", "rank_change", *pilot.MOTION}
        for features in meta["features"].values()
    )
    if trajectory.exists():
        assert "lr_motion" in summary and meta["max_s3_diff"] <= 1e-8
