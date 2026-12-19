"""Schedule, decision, reconstruction and numerical regression checks."""

import itertools
import json

import numpy as np
from compare import PLANS, SPLITS, allocate, cap, replay
from measure_tracks import OUT, STEPS, Sample, jobs, score, trace_candidate

ROW = {"key": "toy", "s": 4, "o": 1, "v": 0.65}


def test_locked_budgets():
    assert len(SPLITS) == 8
    for plan in SPLITS.values():
        assert cap(plan) == 100
        assert sum(t for _, t in plan) <= STEPS
        assert all(1 <= a <= 20 and 0 < t for a, t in plan)
        assert all(a > b for (a, _), (b, _) in itertools.pairwise(plan))
    assert cap(PLANS["C"]) == 100 and cap(PLANS["P"]) == 98


def test_truncation_and_tie_breaking():
    # A low initial rank can overtake a higher candidate after the probe.
    seen = []

    def advance(i, a, b):
        seen.append((i, a, b))
        return (0.8, 0.75, 1)[i] if a == 0 else 0.9

    ids, idx, t = allocate([0.8, 0.5, 0.4], ((2, 3), (1, 17)), advance)
    assert seen == [(0, 0, 3), (1, 0, 3), (1, 3, 20)]
    assert (ids, idx, t) == ([[0, 1], [1]], 1, 20)
    ids, idx, t = allocate([0.6] * 20, PLANS["Three"], lambda i, a, b: 0.6)
    assert list(map(len, ids)) == [12, 6, 4] and (idx, t) == (0, 19)


def test_empty_and_early_stop():
    data = np.zeros((0, 23, 5))
    r = replay(ROW, "T10x4", data, [], 10)
    assert r["hit"] == r["possible"] == r["attempted"] == r["scores"] == 0
    # One failed attempt in the first stage and a single check after restart.
    r = replay(ROW, "T10x4", np.zeros((1, 23, 5)), [1], 10)
    assert (r["attempted"], r["available"], r["cap"]) == (2, 19, 100)


def test_rollback_strict_cutoff_and_no_oracle_selection():
    data = np.zeros((2, 23, 5))
    data[1, 0, :2] = 0.8, 1
    miss = replay(ROW, "T10x4", data, [22, 22], 10)
    assert (miss["rank"], miss["stage"], miss["hit"], miss["possible"]) == (
        2,
        "pre",
        0,
        1,
    )
    data[:, :, 1] = 0
    hit = replay(ROW, "T10x4", data, [22, 22], 10)
    assert (hit["rank"], hit["stage"], hit["hit"]) == (2, "pre", 1)


def test_candidate_recomputed_from_observation():
    row, raw, probes, _ = next(jobs(False))
    rec = json.loads(raw)
    probes = json.loads(probes)
    k = next(iter(probes))
    poses = rec["candidates"][int(k)]["poses"]
    track, attempted, delta = trace_candidate(Sample(row), poses, probes[k])
    assert delta.max() < 1e-7
    np.testing.assert_allclose(track[3, 0], score(probes[k]), rtol=0, atol=1e-10)
    with np.load(OUT / "traces" / (row["key"] + ".npz")) as data:
        np.testing.assert_allclose(track, data["tracks"][int(k)], rtol=0, atol=1e-8)
        assert attempted == data["attempts"][int(k)]


def test_change_diagnostics_use_complete_ppf_ids(monkeypatch):
    import compare

    tables = {}
    monkeypatch.setattr(
        compare, "write", lambda name, items: tables.update({name: items})
    )
    base = {
        "key": "k",
        "scene": 9,
        "rank": 10,
        "stages": "1/10/11",
        "hit": 1,
        "mssd": 2,
    }
    trial = {**base, "rank": 1, "stages": "1/10/11/18|1/10", "hit": 0}
    compare.primary_diagnostics({"C": [base], compare.PRIMARY: [trial]})
    r = tables["primary_changes.csv"][0]
    assert r["new_rank_in_C"] == r["C_rank_still_kept"] == 1
    trial.update(rank=18, stages="1/10/11/18|11/18")
    compare.primary_diagnostics({"C": [base], compare.PRIMARY: [trial]})
    r = tables["primary_changes.csv"][0]
    assert r["new_rank_in_C"] == r["C_rank_still_kept"] == 0
