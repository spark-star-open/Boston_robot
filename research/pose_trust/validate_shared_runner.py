#!/usr/bin/env python3
"""Check shared-candidate residual output against Predictor.predict semantics.

Uses the first residual key (sorted) for each object (10 cases, all objects),
runs Predictor.predict separately for votes/score top5 (which re-runs PPF),
and compares ranks, chosen rank/stage, chosen score and pose with the shared
runner output stored in eval/residual_158_results.jsonl.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PPF = ROOT / "ppf_icp"
RESEARCH = ROOT / "research" / "pose_trust"
os.environ["TLESS_ROOT"] = str(PPF / "data" / "tless")
sys.path.insert(0, str(PPF / "src")); sys.path.insert(0, str(PPF / "experiments"))
from predict import Predictor, observation  # noqa: E402


def main():
    res = {r["key"]: r for r in (json.loads(l) for l in (RESEARCH/"eval/residual_158_results.jsonl").open())}
    rows = []
    import csv
    with (RESEARCH/"manifest/residual_158.csv").open() as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["key"])
    chosen = []
    seen = set()
    for r in rows:
        if r["object"] not in seen:
            seen.add(r["object"]); chosen.append(r)
    if len(chosen) < 8 or len(seen) < 4:
        raise SystemExit("need >=8 cases / >=4 objects; have %d/%d" % (len(chosen), len(seen)))
    pred = None; cur = None
    import csv as _csv
    out = []
    for r in chosen:
        o = int(r["object"])
        if o != cur:
            pred = Predictor(o); cur = o
        for rule in ("votes", "score"):
            # reuse observation via existing CLI helper (depth mm, mask, K)
            depth, mask, K = observation(int(r["scene"]), int(r["image"]), int(r["instance"]))
            got = pred.predict(depth, mask, K, mode="robust", top=5, rule=rule)
            shared = res[r["key"]]["arms"][rule]
            ch = got["choice"]
            ok = (got["ranks"] == shared["ranks"] and
                  (ch is None) == (shared["chosen_rank"] is None))
            if ch is not None:
                ok = ok and ch["ppf_rank"] == shared["chosen_rank"] and ch["stage"] == shared["chosen_stage"]
                ok = ok and abs(ch["score"] - shared["chosen_score"]) < 1e-9
                ok = ok and np.max(np.abs(np.asarray(ch["model_to_camera_mm"]) - np.asarray(shared["chosen_pose"]))) < 1e-6
            row = {"key": r["key"], "object": o, "rule": rule, "predictor_ranks": str(got["ranks"]),
                   "shared_ranks": str(shared["ranks"]), "predictor_rank": "" if ch is None else ch["ppf_rank"],
                   "shared_rank": shared["chosen_rank"], "predictor_stage": "" if ch is None else ch["stage"],
                   "shared_stage": shared["chosen_stage"], "ok": int(ok)}
            out.append(row)
            print(row["key"], rule, "OK" if ok else "MISMATCH")
    outp = RESEARCH / "eval" / "predictor_consistency.csv"
    with outp.open("w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    bad = sum(not r["ok"] for r in out)
    print(f"checked {len(out)} arm-runs; mismatches={bad}; wrote {outp}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
