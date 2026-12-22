import copy, math, random, sys
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from evaluate_predmask import arm_metrics, bootstrap_paired, summarize_boot, state_vector, FROZEN_TAU


def row(key, scene, hit, accepted_ok=True, output=1):
    score = (FROZEN_TAU + 0.1) if accepted_ok else (FROZEN_TAU - 0.1)
    return {"key": key, "scene": scene, "object": 1, "output": int(output),
            "hit": int(hit), "score_final": float(score) if output else None}


def test_metrics_no_output_and_zero_accept():
    rows = [row("a", 1, 1), row("b", 1, 0), row("c", 2, 0, output=0)]
    m = arm_metrics(rows)
    assert m["n"] == 3 and m["outputs"] == 2 and m["accepted"] == 2
    assert m["accepted_correct"] == 1 and m["accepted_wrong"] == 1
    assert m["risk"] == 0.5 and abs(m["coverage_total"] - 2/3) < 1e-12
    assert m["auroc_all_480"] is not None and m["auroc_outputs_only"] is not None
    # zero accept -> risk NA; coverage 0
    rows = [row("a", 1, 0, accepted_ok=False), row("b", 1, 1, accepted_ok=False)]
    z = arm_metrics(rows)
    assert z["accepted"] == 0 and z["risk"] is None and z["coverage_total"] == 0.0
    # state vector
    st, acc = state_vector(rows)
    assert list(st) == ["rejected", "rejected"]


def test_bootstrap_order_invariance_independent_key_maps():
    gt = [row("a",1,1), row("b",1,0), row("c",2,1), row("d",2,0), row("e",3,0), row("f",3,1)]
    pred = [row("a",1,0), row("b",1,0), row("c",2,1), row("d",2,0), row("e",3,1), row("f",3,1)]
    b1 = bootstrap_paired(gt, pred, n_boot=300, seed=3)
    g2 = copy.deepcopy(gt); p2 = copy.deepcopy(pred)
    random.Random(123).shuffle(g2); random.Random(456).shuffle(p2)
    b2 = bootstrap_paired(g2, p2, n_boot=300, seed=3)
    for arm in ("gt", "pred"):
        for name, x in b1["arms"][arm].items():
            assert np.array_equal(x, b2["arms"][arm][name], equal_nan=True)
    for name, x in b1["contrasts"].items():
        assert np.array_equal(x, b2["contrasts"][name], equal_nan=True)


def test_bootstrap_wrong_per480_is_normalized_for_unequal_scene_sizes():
    gt=[]; pred=[]
    for s,n in ((4,2),(5,3)):
        for j in range(n):
            k=f"{s}_{j}"; gt.append(row(k,s,0)); pred.append(row(k,s,0))
    b=bootstrap_paired(gt,pred,n_boot=100,seed=1)
    # all accepted and wrong; each draw wrongPer480 must remain 480
    assert np.allclose(b["arms"]["gt"]["wrong_per480"],480.0)
    assert np.allclose(b["arms"]["pred"]["wrong_per480"],480.0)
    assert b["N"].min()!=b["N"].max()  # variable denominators exist


def test_bootstrap_duplicate_scenes_zero_accept_and_invalid_counts():
    # scene 4 accepts all, scene 5 accepts none -> some draws (all scene 5) have zero accept
    gt=[]; pred=[]
    for j in range(2): gt.append(row(f"4_{j}",4,1)); pred.append(row(f"4_{j}",4,1))
    for j in range(3): gt.append(row(f"5_{j}",5,0,accepted_ok=False)); pred.append(row(f"5_{j}",5,0,accepted_ok=False))
    b=bootstrap_paired(gt,pred,n_boot=400,seed=7)
    # duplicate selected scenes -> actual N varies; coverage remains defined (0) when zero accept
    assert len(set(map(float,b["N"])))>1
    inv=(~np.isfinite(b["arms"]["gt"]["risk"])).sum()
    assert inv>0
    assert np.isfinite(b["arms"]["gt"]["coverage"]).all()
    ss=summarize_boot(b)
    assert ss["arms"]["gt"]["risk"]["invalid"]==int(inv)
