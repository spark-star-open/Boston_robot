#!/usr/bin/env python3
"""Hard validation for Phase III: GT control vs Phase II baseline + mask/pred integrity."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_iii"
P1 = ROOT / "research/pose_trust"
P2 = ROOT / "research/pose_trust_ii"
sys.path.insert(0, str(P1))
from confidence import FROZEN_TAU  # noqa: E402


def load(p):
    with open(p, encoding="utf-8") as f: return list(csv.DictReader(f))


def out(r):
    return str(r["rank"]).strip() not in ("", "None", "nan")


def sel(r):
    v = r.get("selected", "")
    if v in ("", "None"): return []
    return sorted(json.loads(v))


def isfinite(v):
    return v not in ("", None, "None", "nan") and math.isfinite(float(v))


def check_arm(rows, name):
    keys = [r["key"] for r in rows]
    expected = {r["key"]: r for r in json.loads((ROOT/"ppf_icp/results/reliability/splits.json").read_text())["test"]}
    errs = []
    if len(rows) != 480: errs.append((name, "n", len(rows)))
    if len(set(keys)) != 480: errs.append((name, "keys_not_unique"))
    if set(keys) != set(expected): errs.append((name, "key_set_diff"))
    for r in rows:
        e = expected.get(r["key"])
        if e is None: continue
        if int(r["scene"]) != e["s"] or int(r["object"]) != e["o"]:
            errs.append((name, r["key"], "scene/object", r["scene"], e["s"], r["object"], e["o"]))
        if out(r):
            if r["n_ppf"] in ("", "0"): errs.append((name, r["key"], "output_but_n_ppf", r["n_ppf"]))
            if not isfinite(r["score"]) or not isfinite(r["mssd"]): errs.append((name, r["key"], "nonfinite", r["score"], r["mssd"]))
            if r["stage"] not in ("robust", "pre"): errs.append((name, r["key"], "stage", r["stage"]))
            if r["rank"] in ("", "0"): errs.append((name, r["key"], "rank", r["rank"]))
            try: json.loads(r["selected"])
            except Exception: errs.append((name, r["key"], "selected_json"))
        else:
            for f in ("rank", "stage", "score", "mssd"):
                if f in r and r[f] not in ("", "None", "nan"): errs.append((name, r["key"], "no_out_field", f, r[f]))
            if int(r["hit"]) != 0 or int(r["n_ppf"]) != 0: errs.append((name, r["key"], "no_out_0", r["hit"], r["n_ppf"]))
            try:
                if json.loads(r["selected"]) != []: errs.append((name, r["key"], "selected_not_empty"))
            except Exception: errs.append((name, r["key"], "selected_json"))
    return errs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=str(R / "eval")); args = ap.parse_args()
    outdir = Path(args.outdir)
    base = load(P2 / "eval/clean_predictor_scores.csv")
    ctrl = load(outdir / "gt_control_scores.csv")
    pred = load(outdir / "predmask_C_scores.csv")
    maskq = load(outdir / "mask_quality.csv")
    expected = {r["key"]: r for r in json.loads((ROOT/"ppf_icp/results/reliability/splits.json").read_text())["test"]}
    problems = []
    problems += check_arm(base, "phase2_clean"); problems += check_arm(ctrl, "gt_control"); problems += check_arm(pred, "predmask")
    bmap = {r["key"]: r for r in base}; cmap = {r["key"]: r for r in ctrl}; pmap = {r["key"]: r for r in pred}
    mism2 = []; maxs = maxm = 0.0
    for k, b in bmap.items():
        c = cmap.get(k)
        if c is None: mism2.append((k, "missing_ctrl")); continue
        if out(b) != out(c): mism2.append((k, "output_side")); continue
        if out(b):
            if sel(b) != sel(c) or b["rank"] != c["rank"] or b["stage"] != c["stage"] or b["hit"] != c["hit"]:
                mism2.append((k, "choice", b["selected"], c["selected"], b["rank"], c["rank"], b["stage"], c["stage"], b["hit"], c["hit"]))
            if not (isfinite(b["score"]) and isfinite(c["score"])): mism2.append((k, "score_nonfinite")); continue
            ds = abs(float(b["score"]) - float(c["score"])); dm = abs(float(b["mssd"]) - float(c["mssd"]))
            maxs = max(maxs, ds); maxm = max(maxm, dm)
            if ds >= 1e-9: mism2.append((k, "score", ds))
            if dm >= 1e-6: mism2.append((k, "mssd", dm))
            if (float(b["score"]) >= FROZEN_TAU) != (float(c["score"]) >= FROZEN_TAU):
                mism2.append((k, "acceptance"))
        else:
            if sel(b) != [] or sel(c) != [] or b["n_ppf"] != "0" or c["n_ppf"] != "0":
                mism2.append((k, "no_output_fields", b, c))
    # mask quality / files
    merror = []
    if len(maskq) != 480 or len({r["key"] for r in maskq}) != 480 or {r["key"] for r in maskq} != set(expected):
        merror.append(("maskq_keys", len(maskq)))
    for r in maskq:
        p = ROOT / r["mask_path"]
        if not p.exists(): merror.append((r["key"], "mask_missing_file")); continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha != r["mask_sha256"]: merror.append((r["key"], "mask_sha"))
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) > 0
        if int(m.sum()) != int(float(r["pred_area"])): merror.append((r["key"], "pred_area", int(m.sum()), r["pred_area"]))
        if r["mask_missing"] not in ("0", "1") or r["mask_empty"] not in ("0", "1"):
            merror.append((r["key"], "missing_flag"))
        if r["mask_missing"] == "1" and r["mask_empty"] == "1": merror.append((r["key"], "missing_and_empty"))
        if r["mask_missing"] == "1" and m.sum() != 0: merror.append((r["key"], "missing_but_nonzero"))
        # mask shape must match the depth image for this instance
        dpath = ROOT / "ppf_icp/data/tless" / f"test_primesense/{int(r['scene']):06}/depth/{int(expected[r['key']]['i']):06}.png"
        dep = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
        if dep is None or m.shape != dep.shape: merror.append((r["key"], "mask_shape"))
        if r["mask_missing"] == "0" and m.sum() == 0 and r["mask_empty"] != "1": merror.append((r["key"], "empty_flag"))
        if r["mask_missing"] == "0" and m.sum() > 0 and r["mask_empty"] != "0": merror.append((r["key"], "empty_flag2"))
    d = {"ok": not problems and not mism2 and not merror,
         "arm_problems": problems,
         "baseline_control_mismatch_count": len(mism2), "baseline_control_examples": mism2[:20],
         "max_abs_score_diff": maxs, "max_abs_mssd_diff": maxm,
         "mask_file_problem_count": len(merror), "mask_file_problems": merror[:20],
         "expected_n": 480, "gt_control_n": len(ctrl), "pred_n": len(pred), "mask_quality_n": len(maskq),
         "rule": "GT control equals Phase II clean_predictor_scores: keys/selected/rank/stage/hit exact; finite score<1e-9 mssd<1e-6; empty fields exact; all mask files sha/area valid"}
    (outdir / "predmask_validation.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k:d[k] for k in ["ok","baseline_control_mismatch_count","max_abs_score_diff","max_abs_mssd_diff","mask_file_problem_count","arm_problems"]}, indent=2)[:4000])
    if not d["ok"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
