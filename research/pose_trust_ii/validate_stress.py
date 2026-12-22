#!/usr/bin/env python3
"""Hard checks for Experiment D (by protocol v1.1 §2) + cross-precision report."""
from __future__ import annotations
import argparse, ast, csv, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_ii"
P1 = ROOT / "research/pose_trust"
sys.path.insert(0, str(P1))
from confidence import FROZEN_TAU  # noqa: E402

CONDS = ["clean", "erode2", "dilate2", "right3", "drop30"]


def load_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_selected(v):
    if v in (None, ""):
        return []
    try:
        x = json.loads(v)
    except Exception:
        x = ast.literal_eval(v)
    return sorted(int(i) for i in x)


def is_out(r):
    return str(r.get("rank", "")).strip() not in ("", "nan", "None")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=str(R / "eval")); args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    stress = load_csv(out / "stress_C_scores.csv")
    old = load_csv(ROOT / "ppf_icp/results/reliability/study/stress_results/preselection_decisions.csv")
    # completeness
    keys_new = [(r["condition"], r["key"]) for r in stress]
    if len(stress) != 2400 or len(set(keys_new)) != 2400:
        raise SystemExit(f"stress rows not 2400 unique: {len(stress)}")
    if {c for c, _ in keys_new} != set(CONDS):
        raise SystemExit("conditions differ")
    oldmap = {}
    for r in old:
        arm = r["arm"]
        if not arm.endswith("_score5"):
            raise SystemExit("unexpected old arm " + arm)
        oldmap[(arm[:-7], r["key"])] = r
    if len(oldmap) != 2400:
        raise SystemExit(len(oldmap))
    mismatches = []
    max_mssd = 0.0
    for r in stress:
        k = (r["condition"], r["key"]); o = oldmap.get(k)
        if o is None:
            mismatches.append((k, "missing_old")); continue
        outn, outo = is_out(r), bool(o["rank"])
        if outn != outo:
            mismatches.append((k, "output_mismatch", outn, outo)); continue
        if parse_selected(r["selected"]) != parse_selected(o["selected"]):
            mismatches.append((k, "selected", r["selected"], o["selected"]))
        if outn:
            if int(float(r["rank"])) != int(float(o["rank"])) or r["stage"] != o["stage"]:
                mismatches.append((k, "choice", r["rank"], r["stage"], o["rank"], o["stage"]))
            m1, m2 = float(r["mssd"]), float(o["mssd"])
            max_mssd = max(max_mssd, abs(m1 - m2))
            if abs(m1 - m2) >= 1e-6:
                mismatches.append((k, "mssd", m1, m2))
            if int(r["hit"]) != int(o["hit"]):
                mismatches.append((k, "hit", r["hit"], o["hit"]))
        else:
            if (r["selected"] not in ("[]", "") or r["stage"] not in ("", "None") or r["rank"] not in ("", "None")
                or int(r["hit"]) != 0 or o["selected"] not in ("[]", "") or o["stage"] not in ("", "None")
                or o["rank"] not in ("", "None") or int(o["hit"]) != 0 or (r["mssd"] or "").strip() not in ("", "None", "nan")
                or (o["mssd"] or "").strip() not in ("", "None", "nan")
                or (r["score"] or "").strip() not in ("", "None", "nan")):
                mismatches.append((k, "empty_fields", {x: r[x] for x in ["selected", "rank", "stage", "mssd", "hit"]}, {x: o[x] for x in ["selected", "rank", "stage", "mssd", "hit"]}))
    d1 = {"ok": not mismatches, "n_new": len(stress), "n_old": len(oldmap),
          "max_abs_mssd_diff": max_mssd, "mismatch_count": len(mismatches),
          "mismatch_examples": mismatches[:20],
          "rule": "same stress precision; selected/rank/stage/hit exact; |mssd|<1e-6; empty consistent"}
    (out / "stress_validation.json").write_text(json.dumps(d1, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: d1[k] for k in ["ok", "n_new", "n_old", "max_abs_mssd_diff", "mismatch_count"]}, indent=2))
    if mismatches:
        print("first mismatches:", mismatches[:3]); raise SystemExit(1)

    # Independent clean Predictor-precision validation vs Phase I panel_C_scores test
    pc = load_csv(out / "clean_predictor_scores.csv")
    p1 = [r for r in load_csv(P1 / "eval/panel_C_scores.csv") if r["panel"] == "test"]
    if len(pc) != 480 or len(p1) != 480: raise SystemExit("clean validation n != 480")
    if len({r["key"] for r in pc}) != 480: raise SystemExit("clean validation keys not unique")
    p1map = {r["key"]: r for r in p1}
    if {r["key"] for r in pc} != set(p1map): raise SystemExit("clean validation key set != panel_C_scores test")
    mism2 = []; max_score = max_mssd2 = 0.0
    for r in pc:
        o = p1map.get(r["key"])
        if o is None: mism2.append((r["key"], "missing_old")); continue
        outn, outo = is_out(r), o["output"] == "1"
        if outn != outo: mism2.append((r["key"], "output")); continue
        kept = [] if not o["kept"] else [int(x) for x in o["kept"].split("/") if x]
        if parse_selected(r["selected"]) != sorted(kept):
            mism2.append((r["key"], "selected", r["selected"], o["kept"]))
        if outn:
            st_o = "post" if r["stage"] == "robust" else r["stage"]
            if int(float(r["rank"])) != int(float(o["rank"])) or st_o != o["stage"]:
                mism2.append((r["key"], "choice", r["rank"], r["stage"], o["rank"], o["stage"]))
            max_score = max(max_score, abs(float(r["score"]) - float(o["score_final"])))
            max_mssd2 = max(max_mssd2, abs(float(r["mssd"]) - float(o["mssd"])))
            if abs(float(r["score"]) - float(o["score_final"])) >= 1e-9: mism2.append((r["key"], "score", r["score"], o["score_final"]))
            if abs(float(r["mssd"]) - float(o["mssd"])) >= 1e-6: mism2.append((r["key"], "mssd", r["mssd"], o["mssd"]))
            if int(r["hit"]) != int(o["hit"]): mism2.append((r["key"], "hit"))
        else:
            if (r["selected"] != "[]" or r["stage"] not in ("", "None") or r["rank"] not in ("", "None")
                or (r["score"] or "").strip() not in ("", "None", "nan")
                or (str(o.get("score_final", "")).strip()) not in ("", "None", "nan")):
                mism2.append((r["key"], "empty"))
    d2 = {"ok": not mism2, "n": len(pc), "max_abs_score_diff": max_score,
          "max_abs_mssd_diff": max_mssd2, "mismatch_count": len(mism2), "examples": mism2[:20],
          "rule": "Predictor original-precision C arm vs Phase I panel_C_scores test; score<1e-9, mssd<1e-6"}
    (out / "clean_precision_validation.json").write_text(json.dumps(d2, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: d2[k] for k in ["ok", "n", "max_abs_score_diff", "max_abs_mssd_diff", "mismatch_count"]}, indent=2))
    if mism2:
        print("first mismatches:", mism2[:3]); raise SystemExit(1)

    # Cross-precision comparison (report only; no pass/fail)
    stress_clean = {r["key"]: r for r in stress if r["condition"] == "clean"}
    pc_by_key = {r["key"]: r for r in pc}
    both = 0; diff_sel = 0; diff_accept = 0; diff_choice = 0; diffs = []
    for k, a in stress_clean.items():
        b = pc_by_key[k]
        if is_out(a) and is_out(b):
            both += 1
            diffs.append(abs(float(a["score"]) - float(b["score"])))
        if parse_selected(a["selected"]) != parse_selected(b["selected"]): diff_sel += 1
        aa = is_out(a) and float(a["score"]) >= FROZEN_TAU
        bb = is_out(b) and float(b["score"]) >= FROZEN_TAU
        if aa != bb: diff_accept += 1
        if (a["rank"], a["stage"]) != (b["rank"], b["stage"]): diff_choice += 1
    d3 = {"n": len(stress_clean), "both_outputs": both,
          "max_abs_score_diff": max(diffs) if diffs else None,
          "mean_abs_score_diff": float(np.mean(diffs)) if diffs else None,
          "selected_set_diff_count": diff_sel, "chosen_rank_stage_diff_count": diff_choice,
          "tau_acceptance_diff_count": diff_accept,
          "tau": FROZEN_TAU, "note": "report only; expected tiny numerical difference from float32 normals"}
    (out / "clean_precision_compare.json").write_text(json.dumps(d3, indent=2) + "\n")
    print(json.dumps(d3, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
