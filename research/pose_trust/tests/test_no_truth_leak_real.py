"""Real-cache leak checks (skipped if the ignored archives are unavailable)."""
import copy
import csv
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pytest

from confidence import FROZEN_TAU, observable_signals, choose_from_kept
from evaluate_risk import (acceptance_mask, compute_scene_stats, evaluate_signals, load_rows, signal_order)
from replay_cache import MEASURE_PREFIX

ROOT = Path(__file__).resolve().parents[3]
E = ROOT / "research/pose_trust/eval"
REL = ROOT / "ppf_icp/results/reliability/measurements.zip"
R2 = ROOT / "ppf_icp/results/research2/evidence.zip"


def test_actual_scores_acceptances_and_denominators_ignore_shuffled_labels():
    if not (E / "panel_C_scores.csv").exists():
        pytest.skip("run replay_cache.py --write first")
    rows = [r for r in load_rows() if r["panel"] != "dev"]
    base = [(r["key"], r["output"], r["score_final"]) for r in rows]
    acc = acceptance_mask(rows)
    n = len(rows); outputs = sum(int(r["output"]) for r in rows); accepted = int(acc.sum())
    assert n == 6085 and outputs == 5964 and accepted == 2362
    # actual production stats path: denominators + acceptance depend only on observable outputs/scores
    st0 = compute_scene_stats(rows)
    # signals' actual ordering must be unchanged under label shuffling (handled below)
    orders0 = {sig: signal_order(rows, sig)[2] for sig in ["score_final", "initial_best", "initial_margin", "final_margin", "rule_agreement"]}
    # Shuffle all truth-derived columns across requests.
    labels = [(r["hit"], r["visibility"], r["valid_fraction"], r["mssd"], r["diameter"]) for r in rows]
    random.Random(99).shuffle(labels)
    for r, lab in zip(rows, labels):
        r["hit"], r["visibility"], r["valid_fraction"], r["mssd"], r["diameter"] = lab
    # Decision fields (scores/output/keys) and denominators still identical.
    assert [(r["key"], r["output"], r["score_final"]) for r in rows] == base
    assert np.array_equal(acceptance_mask(rows), acc)
    st1 = compute_scene_stats(rows)
    for scene in st0:
        assert st0[scene]["n"] == st1[scene]["n"] and st0[scene]["outputs"] == st1[scene]["outputs"]
        assert st0[scene]["accepted"] == st1[scene]["accepted"]
    assert sum(int(r["output"]) for r in rows) == outputs and int(acceptance_mask(rows).sum()) == accepted
    # the protocol signal ordering reads confidence + key only: unchanged after labels shuffle
    assert {sig: signal_order(rows, sig)[2] for sig in orders0} == orders0
    # Only label-based numerators may differ after the shuffle.
    wrong_accepted = sum(bool(a) and int(r["hit"]) == 0 for a, r in zip(acc, rows))
    assert wrong_accepted != 166


def test_threshold_equality_is_accepted_and_ranking_tie_is_label_independent():
    tau = FROZEN_TAU
    # exactly tau, output present -> must be accepted (>=, not >)
    rows = [
        {"key": "b", "output": 1, "hit": 0, "score_final": tau},
        {"key": "a", "output": 1, "hit": 1, "score_final": tau},
        {"key": "c", "output": 0, "hit": 0, "score_final": None},
    ]
    assert bool(acceptance_mask(rows, tau)[0]) and bool(acceptance_mask(rows, tau)[1])
    assert not bool(acceptance_mask(rows, tau)[2])
    st = compute_scene_stats([dict(r, scene=1, object=1) for r in rows], tau)
    assert st[1]["accepted"] == 2 and st[1]["accepted_correct"] == 1
    # equal confidence: tie order is ascending key, not hit label.
    o1 = signal_order(rows, "score_final")[2]
    rows2 = [dict(r, hit=1 - r["hit"]) for r in rows]  # flip labels only
    o2 = signal_order(rows2, "score_final")[2]
    assert o1 == [1, 0] and o2 == o1


def test_actual_feature_arrays_ignore_pose_error_fields():
    if not (REL.exists() and R2.exists() and (E / "panel_C_scores.csv").exists()):
        pytest.skip("ignored archives/panel scores unavailable")
    rows = [r for r in csv.DictReader((E / "panel_C_scores.csv").open(encoding="utf-8"))
            if r["panel"] in ("test", "confirm", "holdout", "expand") and r["output"] == "1"][:60]
    zrel, z2 = zipfile.ZipFile(REL), zipfile.ZipFile(R2)
    changed = 0
    for row in rows:
        panel, key = row["panel"], row["key"]
        prefix = MEASURE_PREFIX[panel]
        name = f"{prefix}mesh75-s2r5vox/visible/{key}.json"
        rec = json.loads((z2 if panel == "expand" else zrel).read(name))
        kept = [int(x) - 1 for x in row["kept"].split("/") if x]
        a = observable_signals(rec["candidates"], kept)
        b = observable_signals(rec["candidates"], kept)
        assert a == b
        # Perturb/remove every error-type label inside candidate poses; decisions must not change.
        rec2 = copy.deepcopy(rec)
        for cand in rec2["candidates"]:
            for pose in cand["poses"].values():
                for f in ("error", "translation", "hit", "oracle", "possible", "regret"):
                    if f in pose:
                        pose[f] = 1e9 if f != "hit" else 0
        c = observable_signals(rec2["candidates"], kept)
        assert c == a
        # Deepest check: which candidate/stage is chosen also unchanged (uses only features).
        ch1 = choose_from_kept(rec["candidates"], kept)
        ch2 = choose_from_kept(rec2["candidates"], kept)
        assert (ch1["rank0"], ch1["stage"], ch1["score"]) == (ch2["rank0"], ch2["stage"], ch2["score"])
        changed += 1
    assert changed == 60


def test_no_output_never_accepted_and_counts_preserved():
    if not (E / "panel_C_scores.csv").exists():
        pytest.skip("run replay_cache.py --write first")
    rows = [r for r in load_rows() if r["panel"] != "dev"]
    empty = [r for r in rows if r["output"] == 0]
    assert len(empty) == 121
    assert all(r["score_final"] is None for r in empty)
    assert all(not acceptance_mask([r]).astype(bool)[0] for r in empty)
