import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluate_stress import condition_metrics, bootstrap_all, typed_row
from confidence import FROZEN_TAU


def fake(cond="clean", n_per_scene=2, scores_hits=None, scenes=(4,5)):
    out=[]; k=0
    for s in scenes:
        for j in range(n_per_scene):
            k+=1; hit=scores_hits.get((s,j), (1,0.9))[0]; score=scores_hits.get((s,j), (1,0.9))[1]
            out.append({"condition":cond,"key":f"{s:02d}_{j:04d}_00","scene":str(s),"object":"1",
                        "rank":"1" if score is not None else "","stage":"robust" if score is not None else "",
                        "score":"" if score is None else str(score),"mssd":"1","hit":str(hit),"n_ppf":"1","seconds":"0"})
    return out


def test_condition_metrics_frozen_threshold_and_no_output():
    rows=fake(scores_hits={(4,0):(1,0.9),(4,1):(0,0.7),(5,0):(0,0.85),(5,1):(0,None)})
    m=condition_metrics(rows)
    assert m["n"]==4 and m["outputs"]==3 and m["accepted"]==2
    assert m["accepted_correct"]==1 and m["accepted_wrong"]==1
    assert abs(m["risk"]-0.5)<1e-12 and abs(m["coverage_total"]-0.5)<1e-12
    assert m["wrong_accepted_per_480"]==1
    assert m["auroc_all_480"] is not None
    assert m["auroc_outputs_only"] is not None


def test_bootstrap_smoke_paired_scenes_and_shapes():
    # 2 scenes x 2 keys x 5 conditions; only tiny smoke test (n_boot=10)
    conds=["clean","erode2","dilate2","right3","drop30"]
    rows=[]
    for c in conds:
        for s in (4,5):
            for j in range(2):
                hit=int((s+j+len(c))%2==0); score=0.9 if hit else 0.7
                rows.append({"condition":c,"key":f"{s:02d}_{j:04d}_00","scene":str(s),"object":"1",
                             "rank":"1","stage":"robust","score":str(score),"mssd":"1","hit":str(hit),
                             "n_ppf":"1","seconds":"0"})
    b=bootstrap_all(rows, n_boot=10, seed=1)
    assert b["replicates"]==10 and b["scenes_n"]==2
    for c in conds:
        assert len(b[c]["risk"]["ci95"])==2
    assert "delta_risk_pp" in b["erode2"]["contrasts"]


def test_bootstrap_wrong_per480_is_normalized_for_unequal_scene_sizes():
    # scene 4 has 2 rows, scene 5 has 3 rows; resampled requests n != 480.
    # All outputs accepted and wrong: per-480 count must be 480 in every draw, not raw n.
    conds=["clean","erode2","dilate2","right3","drop30"]
    rows=[]
    for c in conds:
        for s,n in ((4,2),(5,3)):
            for j in range(n):
                rows.append({"condition":c,"key":f"{s:02d}_{j:04d}_00","scene":str(s),"object":"1",
                             "rank":"1","stage":"robust","score":"0.9","mssd":"1","hit":"0",
                             "n_ppf":"1","seconds":"0"})
    b=bootstrap_all(rows,n_boot=20,seed=1)
    for c in conds:
        assert abs(b[c]["wrong_per480"]["mean"] - 480.0) < 1e-9
