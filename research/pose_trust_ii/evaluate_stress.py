#!/usr/bin/env python3
"""Experiment D outcomes: frozen τ* risk–coverage and stress contrasts with paired scene bootstrap."""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_ii"
P1 = ROOT / "research/pose_trust"
sys.path.insert(0, str(P1))
from confidence import FROZEN_TAU  # noqa: E402
from evaluate_risk import acceptance_mask, auroc  # noqa: E402

CONDS = ["clean", "erode2", "dilate2", "right3", "drop30"]
SEED = 20261222
B = 10000


def load():
    rows = list(csv.DictReader((R / "eval/stress_C_scores.csv").open(encoding="utf-8")))
    if len(rows) != 2400: raise AssertionError(len(rows))
    for c in CONDS:
        g = [r for r in rows if r["condition"] == c]
        assert len(g) == 480 and len({r["key"] for r in g}) == 480
        assert {r["key"] for r in g} == {r["key"] for r in rows if r["condition"] == "clean"}
    return rows


def typed_row(r):
    o = 1 if r["rank"] not in ("", "None") else 0
    return {"key": r["key"], "scene": int(r["scene"]), "object": int(r["object"]),
            "output": o, "hit": int(r["hit"]), "score_final": float(r["score"]) if o else None}


def condition_metrics(rows):
    t = [typed_row(r) for r in rows]
    n = len(t); outputs = sum(r["output"] for r in t)
    acc = acceptance_mask(t, FROZEN_TAU)
    y = np.array([r["hit"] for r in t], bool)
    A = int(acc.sum()); C = int((acc & y).sum()); W = A - C
    risk = None if A == 0 else W / A
    cov = A / n
    cov_out = None if outputs == 0 else A / outputs
    s = np.array([(-math.inf if r["output"] == 0 or r["score_final"] is None else r["score_final"]) for r in t])
    auc_all = auroc(y, s)
    m = np.array([r["output"] == 1 for r in t], bool)
    auc_outputs = auroc(y[m], s[m]) if y[m].sum() > 0 and y[m].sum() < m.sum() else None
    outs = sorted([r for r in t if r["output"]], key=lambda r: (-r["score_final"], r["key"]))
    fixed = {}
    for q, K in [(0.25, 120), (0.50, 240), (0.75, 360)]:
        fixed[str(q)] = None if len(outs) < K else float(np.mean([1 - r["hit"] for r in outs[:K]]))
    return {"condition": rows[0]["condition"], "n": n, "outputs": outputs, "accepted": A,
            "accepted_correct": C, "accepted_wrong": W, "coverage_total": cov,
            "coverage_output_conditioned": cov_out, "risk": risk,
            "precision": None if A == 0 else C / A, "auroc_all_480": auc_all,
            "auroc_outputs_only": auc_outputs, "fixed_cov_25": fixed["0.25"],
            "fixed_cov_50": fixed["0.5"], "fixed_cov_75": fixed["0.75"],
            "wrong_accepted_per_480": W}


def bootstrap_all(rows, n_boot=B, seed=SEED):
    """12-scene paired cluster bootstrap, shared draws for all conditions."""
    conds = CONDS
    typed = {c: [typed_row(r) for r in rows if r["condition"] == c] for c in conds}
    base_keys = sorted(r["key"] for r in typed["clean"])
    for c in conds:
        assert sorted(r["key"] for r in typed[c]) == base_keys
    # align each condition by key
    idx_by_key = {k: i for i, k in enumerate(base_keys)}
    scenes = sorted({r["scene"] for r in typed["clean"]})
    scene_row_keys = {s: [k for k in base_keys if typed["clean"][idx_by_key[k]]["scene"] == s] for s in scenes}
    # arrays per condition
    ys = {c: np.array([typed[c][idx_by_key[k]]["hit"] for k in base_keys], bool) for c in conds}
    out = {c: np.array([typed[c][idx_by_key[k]]["output"] for k in base_keys], bool) for c in conds}
    sc = {c: np.array([(-math.inf if typed[c][idx_by_key[k]]["output"] == 0 else typed[c][idx_by_key[k]]["score_final"]) for k in base_keys]) for c in conds}
    acc = {c: np.array([r["output"] == 1 and r["score_final"] >= FROZEN_TAU for r in typed[c]]) for c in conds}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(scenes), size=(n_boot, len(scenes)))
    risk = {c: np.full(n_boot, np.nan) for c in conds}; cov = {c: np.full(n_boot, np.nan) for c in conds}
    au = {c: np.full(n_boot, np.nan) for c in conds}; wrong = {c: np.full(n_boot, np.nan) for c in conds}
    scenes_np = np.array(scenes)
    for b in range(n_boot):
        sel_scenes = scenes_np[draws[b]]
        # build row indices from selected scenes
        sel_idx = np.concatenate([np.array([idx_by_key[k] for k in scene_row_keys[s]], int) for s in sel_scenes])
        nsum = float(len(sel_idx))
        for c in conds:
            A = int(acc[c][sel_idx].sum()); W = int((acc[c][sel_idx] & ~ys[c][sel_idx]).sum())
            cov[c][b] = A / nsum
            # normalize by this draw's request count for the per-480 auxiliary statistic
            wrong[c][b] = 480.0 * W / nsum
            if A > 0: risk[c][b] = W / A
            yb = ys[c][sel_idx]; sb = sc[c][sel_idx]
            if yb.sum() > 0 and yb.sum() < len(yb): au[c][b] = auroc(yb, sb)
    outd = {"seed": seed, "replicates": n_boot, "scenes": scenes, "scenes_n": len(scenes)}
    for c in conds:
        quant = lambda x: list(map(float, np.nanpercentile(x, [2.5, 97.5])))
        outd[c] = {"risk": {"mean": float(np.nanmean(risk[c])), "ci95": quant(risk[c]), "invalid": int(np.isnan(risk[c]).sum())},
                   "coverage": {"mean": float(np.nanmean(cov[c])), "ci95": quant(cov[c])},
                   "auroc": {"mean": float(np.nanmean(au[c])), "ci95": quant(au[c]), "invalid": int(np.isnan(au[c]).sum())},
                   "wrong_per480": {"mean": float(np.nanmean(wrong[c])), "ci95": quant(wrong[c])}}
    for c in conds:
        if c == "clean": continue
        for key, arr, d in [
            ("delta_risk_pp", 100 * (risk[c] - risk["clean"]), "risk"),
            ("delta_coverage", cov[c] - cov["clean"], "coverage"),
            ("delta_auroc", au[c] - au["clean"], "auroc"),
            ("delta_wrong_per480", wrong[c] - wrong["clean"], "wrong"),
        ]:
            v = arr
            outd[c].setdefault("contrasts", {})[key] = {
                "mean": float(np.nanmean(v)), "ci95": list(map(float, np.nanpercentile(v, [2.5, 97.5]))),
                "valid": int(np.isfinite(v).sum()), "invalid": int((~np.isfinite(v)).sum())}
    return outd



def write_bootstrap_tables(bs):
    summary, contrasts = [], []
    for c in CONDS:
        x = bs[c]
        summary.append({
            "condition": c,
            "risk_boot_mean_pct": 100 * x["risk"]["mean"],
            "risk_ci95_lo_pct": 100 * x["risk"]["ci95"][0],
            "risk_ci95_hi_pct": 100 * x["risk"]["ci95"][1],
            "risk_invalid": x["risk"]["invalid"],
            "coverage_boot_mean_pct": 100 * x["coverage"]["mean"],
            "coverage_ci95_lo_pct": 100 * x["coverage"]["ci95"][0],
            "coverage_ci95_hi_pct": 100 * x["coverage"]["ci95"][1],
            "auroc_boot_mean": x["auroc"]["mean"], "auroc_ci95_lo": x["auroc"]["ci95"][0],
            "auroc_ci95_hi": x["auroc"]["ci95"][1], "auroc_invalid": x["auroc"]["invalid"],
            "wrong_per480_boot_mean": x["wrong_per480"]["mean"],
            "wrong_ci95_lo": x["wrong_per480"]["ci95"][0], "wrong_ci95_hi": x["wrong_per480"]["ci95"][1],
        })
        if c == "clean": continue
        k = x["contrasts"]
        contrasts.append({
            "condition": c,
            "delta_risk_pp_boot_mean": k["delta_risk_pp"]["mean"],
            "delta_risk_ci95_lo_pp": k["delta_risk_pp"]["ci95"][0],
            "delta_risk_ci95_hi_pp": k["delta_risk_pp"]["ci95"][1],
            "delta_risk_invalid": k["delta_risk_pp"]["invalid"],
            "delta_coverage_pp_boot_mean": 100 * k["delta_coverage"]["mean"],
            "delta_coverage_ci95_lo_pp": 100 * k["delta_coverage"]["ci95"][0],
            "delta_coverage_ci95_hi_pp": 100 * k["delta_coverage"]["ci95"][1],
            "delta_coverage_invalid": k["delta_coverage"]["invalid"],
            "delta_auroc_boot_mean": k["delta_auroc"]["mean"],
            "delta_auroc_ci95_lo": k["delta_auroc"]["ci95"][0],
            "delta_auroc_ci95_hi": k["delta_auroc"]["ci95"][1],
            "delta_auroc_invalid": k["delta_auroc"]["invalid"],
            "delta_wrong_per480_boot_mean": k["delta_wrong_per480"]["mean"],
            "delta_wrong_ci95_lo": k["delta_wrong_per480"]["ci95"][0],
            "delta_wrong_ci95_hi": k["delta_wrong_per480"]["ci95"][1],
            "delta_wrong_invalid": k["delta_wrong_per480"]["invalid"],
        })
    with (R / "eval/stress_bootstrap_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    with (R / "eval/stress_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(contrasts[0])); w.writeheader(); w.writerows(contrasts)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-bootstrap", action="store_true"); args = ap.parse_args()
    out = R / "eval"
    v = json.loads((out / "stress_validation.json").read_text())
    cv = json.loads((out / "clean_precision_validation.json").read_text())
    if not v["ok"] or not cv["ok"]:
        raise SystemExit("hard validation failed; do not evaluate stress results")
    rows = load()
    summaries = [condition_metrics([r for r in rows if r["condition"] == c]) for c in CONDS]
    with (out / "stress_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    # contrasts: deltas point estimates
    clean = summaries[0]
    contrasts = []
    for s in summaries[1:]:
        contrasts.append({"condition": s["condition"], "delta_risk_pp": None if s["risk"] is None or clean["risk"] is None else 100 * (s["risk"] - clean["risk"]),
                          "delta_coverage_pp": 100 * (s["coverage_total"] - clean["coverage_total"]),
                          "delta_auroc": None if s["auroc_all_480"] is None or clean["auroc_all_480"] is None else s["auroc_all_480"] - clean["auroc_all_480"],
                          "delta_wrong_per480": s["wrong_accepted_per_480"] - clean["wrong_accepted_per_480"]})
    with (out / "stress_contrasts_point.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(contrasts[0])); w.writeheader(); w.writerows(contrasts)
    # per scene
    ps = []
    for c in CONDS:
        g = [typed_row(r) for r in rows if r["condition"] == c]
        for s in sorted({r["scene"] for r in g}):
            h = [r for r in g if r["scene"] == s]; a = acceptance_mask(h, FROZEN_TAU)
            A = int(a.sum()); C = int((a & np.array([r["hit"] for r in h], bool)).sum())
            ps.append({"condition": c, "scene": s, "n": len(h), "accepted": A, "accepted_correct": C,
                       "coverage": A / len(h), "risk": None if A == 0 else 1 - C / A})
    with (out / "stress_by_scene.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ps[0])); w.writeheader(); w.writerows(ps)
    result = {"protocol": "Pose-Trust II v1.1", "tau": FROZEN_TAU, "summaries": summaries,
              "contrasts_point": contrasts, "per_scene": ps}
    if not args.no_bootstrap:
        bs = bootstrap_all(rows); result["bootstrap"] = bs
        write_bootstrap_tables(bs)
    (out / "stress_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"summary": summaries, "contrasts": contrasts}, indent=2))
    if not args.no_bootstrap:
        print("bootstrap written")


if __name__ == "__main__":
    main()
