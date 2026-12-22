#!/usr/bin/env python3
"""Phase III evaluation: predicted-mask C arm vs GT-mask control at frozen tau*.

Key-aligned, paired 12-scene cluster bootstrap with variable draw denominators.
Descriptive; no formal significance or equivalence claim.
"""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_iii"
P1 = ROOT / "research/pose_trust"
sys.path.insert(0, str(P1))
from confidence import FROZEN_TAU  # noqa: E402
from evaluate_risk import acceptance_mask, auroc  # noqa: E402

SEED = 20261222
N_BOOT = 10000
STATES = ["accepted_correct", "accepted_wrong", "rejected"]


def load_typed(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        has = str(r.get("rank", "")).strip() not in ("", "None", "nan")
        out.append({"key": r["key"], "scene": int(r["scene"]), "object": int(r["object"]),
                    "output": int(has), "hit": int(r["hit"]),
                    "score_final": float(r["score"]) if has else None, "raw": r})
    assert len(out) == 480 and len({r["key"] for r in out}) == 480
    return out


def state_vector(rows):
    acc = acceptance_mask(rows, FROZEN_TAU)
    y = np.array([r["hit"] for r in rows], bool)
    out = np.array(["rejected"] * len(rows), dtype=object)
    out[acc & y] = "accepted_correct"
    out[acc & ~y] = "accepted_wrong"
    return out, acc


def arm_metrics(rows):
    n = len(rows)
    outputs = sum(r["output"] for r in rows)
    acc = acceptance_mask(rows, FROZEN_TAU)
    y = np.array([r["hit"] for r in rows], bool)
    A = int(acc.sum()); C = int((acc & y).sum()); W = A - C
    s = np.array([-math.inf if r["output"] == 0 else r["score_final"] for r in rows], dtype=float)
    auc_all = auroc(y, s) if y.any() and (~y).any() else None
    m = np.array([r["output"] == 1 for r in rows], bool)
    auc_o = auroc(y[m], s[m]) if m.any() and y[m].any() and (~y[m]).any() else None
    return {"n": n, "outputs": int(outputs), "hits": int(y.sum()),
            "accepted": A, "accepted_correct": C, "accepted_wrong": W,
            "coverage_total": A / n, "coverage_output_conditioned": None if outputs == 0 else A / outputs,
            "risk": None if A == 0 else W / A, "precision": None if A == 0 else C / A,
            "auroc_all_480": auc_all, "auroc_outputs_only": auc_o,
            "wrong_per_480": 480.0 * W / n, "hits_per_480": 480.0 * y.sum() / n}


def _interval(x):
    v = np.asarray(x, float); v = v[np.isfinite(v)]
    if len(v) == 0: return [None, None]
    return list(map(float, np.percentile(v, [2.5, 97.5])))


def _mean(x):
    v = np.asarray(x, float); v = v[np.isfinite(v)]
    return None if len(v) == 0 else float(v.mean())


def bootstrap_paired(gt_rows, pred_rows, n_boot=N_BOOT, seed=SEED):
    """Pair key-aligned rows, resample 12 scenes with replacement, share draws."""
    # independent key->row maps (do not rely on file order)
    ms = {"gt": {r["key"]: r for r in gt_rows}, "pred": {r["key"]: r for r in pred_rows}}
    base = sorted(ms["gt"])
    n0 = len(base)
    for arm in ("gt", "pred"):
        assert len(ms[arm]) == n0 and set(ms[arm]) == set(base)
    scenes = sorted({ms["gt"][k]["scene"] for k in base})
    assert scenes == sorted({ms["pred"][k]["scene"] for k in base})
    sc_idx = {s: np.array([i for i, k in enumerate(base) if ms["gt"][k]["scene"] == s], int) for s in scenes}
    arrs = {}
    for arm, rows in (("gt", gt_rows), ("pred", pred_rows)):
        # map again independently in base-key order
        mp = {r["key"]: r for r in rows}
        arrs[arm] = {
            "y": np.array([mp[k]["hit"] for k in base], bool),
            "o": np.array([mp[k]["output"] for k in base], bool),
            "s": np.array([-math.inf if mp[k]["output"] == 0 else mp[k]["score_final"] for k in base], float),
        }
        arrs[arm]["acc"] = arrs[arm]["o"] & (arrs[arm]["s"] >= FROZEN_TAU)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(scenes), size=(n_boot, len(scenes)))
    N = np.empty(n_boot); arm_out = {}
    for arm in ("gt", "pred"):
        arm_out[arm] = {k: np.full(n_boot, np.nan) for k in
                        ["risk", "coverage", "coverage_output", "precision", "auroc_all", "auroc_outputs", "wrong_per480", "hits_per480"]}
    for b in range(n_boot):
        sel_scenes = [scenes[j] for j in draws[b]]
        sel = np.concatenate([sc_idx[s] for s in sel_scenes])
        Nb = len(sel); N[b] = Nb
        for arm in ("gt", "pred"):
            a = arrs[arm]; y = a["y"][sel]; acc = a["acc"][sel]; s = a["s"][sel]; o = a["o"][sel]
            A = int(acc.sum()); W = int((acc & ~y).sum()); H = int(y.sum()); O = int(o.sum())
            arm_out[arm]["coverage"][b] = A / Nb
            arm_out[arm]["coverage_output"][b] = A / O if O > 0 else np.nan
            arm_out[arm]["wrong_per480"][b] = 480.0 * W / Nb
            arm_out[arm]["hits_per480"][b] = 480.0 * H / Nb
            if A > 0:
                arm_out[arm]["risk"][b] = W / A
                arm_out[arm]["precision"][b] = (A - W) / A
            if y.any() and (~y).any():
                arm_out[arm]["auroc_all"][b] = auroc(y, s)
            # output-only AUROC uses only output rows (y includes 0 for no-output, now subset)
            if o.any():
                yo, so = y[o], s[o]
                if yo.any() and (~yo).any():
                    arm_out[arm]["auroc_outputs"][b] = auroc(yo, so)
    # contrasts, only from the same draw where both arms valid
    contrasts = {}
    for name, fn in [
        ("delta_risk_pp", lambda a, b: 100.0 * (a["risk"] - b["risk"])),
        ("delta_coverage_pp", lambda a, b: 100.0 * (a["coverage"] - b["coverage"])),
        ("delta_coverage_output_pp", lambda a, b: 100.0 * (a["coverage_output"] - b["coverage_output"])),
        ("delta_precision_pp", lambda a, b: 100.0 * (a["precision"] - b["precision"])),
        ("delta_auroc_all", lambda a, b: a["auroc_all"] - b["auroc_all"]),
        ("delta_auroc_outputs", lambda a, b: a["auroc_outputs"] - b["auroc_outputs"]),
        ("delta_wrong_per480", lambda a, b: a["wrong_per480"] - b["wrong_per480"]),
        ("delta_hits_per480", lambda a, b: a["hits_per480"] - b["hits_per480"]),
    ]:
        x = fn(arm_out["pred"], arm_out["gt"])
        contrasts[name] = x
    return {"draws": draws, "N": N, "arms": arm_out, "contrasts": contrasts, "seed": seed}


def summarize_boot(bs):
    out = {"replicates": len(bs["N"]), "seed": bs.get("seed", SEED),
           "N_min": int(bs["N"].min()), "N_max": int(bs["N"].max()),
           "arms": {}, "contrasts": {}}
    for arm, d in bs["arms"].items():
        out["arms"][arm] = {}
        for name, x in d.items():
            out["arms"][arm][name] = {"mean": _mean(x), "ci95": _interval(x),
                                       "valid": int(np.isfinite(x).sum()),
                                       "invalid": int((~np.isfinite(x)).sum())}
    for name, x in bs["contrasts"].items():
        out["contrasts"][name] = {"mean": _mean(x), "ci95": _interval(x),
                                    "valid": int(np.isfinite(x).sum()),
                                    "invalid": int((~np.isfinite(x)).sum())}
    return out


def quality_summary(q):
    def stats(col):
        x = np.array([float(r[col]) for r in q]); return {"mean": float(x.mean()), "median": float(np.median(x)),
                                                            "min": float(x.min()), "max": float(x.max())}
    out = {c: stats(c) for c in ("mask_iou", "mask_recall", "mask_precision", "area_ratio", "seconds")}
    iou = np.array([float(r["mask_iou"]) for r in q])
    out["iou_bins"] = {"<0.5": int((iou < 0.5).sum()), "0.5-<0.75": int(((iou >= 0.5) & (iou < 0.75)).sum()),
                       "0.75-<0.9": int(((iou >= 0.75) & (iou < 0.9)).sum()), ">=0.9": int((iou >= 0.9).sum())}
    out["mask_empty"] = int(sum(int(r["mask_empty"]) for r in q))
    out["mask_missing"] = int(sum(int(r["mask_missing"]) for r in q))
    out["n"] = len(q)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=str(R / "eval")); args = ap.parse_args()
    out = Path(args.outdir)
    v = json.loads((out / "predmask_validation.json").read_text())
    if not v["ok"]: raise SystemExit("hard validation failed; do not evaluate")
    gt_rows = load_typed(out / "gt_control_scores.csv")
    pred_rows = load_typed(out / "predmask_C_scores.csv")
    # key align, and evaluate only paired same keys
    gm = {r["key"]: r for r in gt_rows}; pm = {r["key"]: r for r in pred_rows}
    if set(gm) != set(pm): raise SystemExit("key set mismatch")
    base = sorted(gm); gt = [gm[k] for k in base]; pred = [pm[k] for k in base]
    m_gt, m_pred = arm_metrics(gt), arm_metrics(pred)
    # paired states and hit transitions
    st_gt, acc_gt = state_vector(gt); st_pred, acc_pred = state_vector(pred)
    trans = {}
    for a in STATES:
        for b in STATES:
            trans[f"{a} -> {b}"] = int(((st_gt == a) & (st_pred == b)).sum())
    yg = np.array([r["hit"] for r in gt], bool); yp = np.array([r["hit"] for r in pred], bool)
    hit2 = {"both_hit": int((yg & yp).sum()), "gt_only": int((yg & ~yp).sum()),
            "pred_only": int((~yg & yp).sum()), "both_miss": int((~yg & ~yp).sum())}
    # contrasts point
    pt = {}
    for name, val in [
        ("delta_risk_pp", None if m_pred["risk"] is None or m_gt["risk"] is None else 100*(m_pred["risk"] - m_gt["risk"])),
        ("delta_coverage_pp", 100*(m_pred["coverage_total"] - m_gt["coverage_total"])),
        ("delta_auroc_all", None if m_pred["auroc_all_480"] is None or m_gt["auroc_all_480"] is None else m_pred["auroc_all_480"] - m_gt["auroc_all_480"]),
        ("delta_auroc_outputs", None if m_pred["auroc_outputs_only"] is None or m_gt["auroc_outputs_only"] is None else m_pred["auroc_outputs_only"] - m_gt["auroc_outputs_only"]),
        ("delta_coverage_output_pp", None if m_pred["coverage_output_conditioned"] is None or m_gt["coverage_output_conditioned"] is None else 100*(m_pred["coverage_output_conditioned"] - m_gt["coverage_output_conditioned"])),
        ("delta_precision_pp", None if m_pred["precision"] is None or m_gt["precision"] is None else 100*(m_pred["precision"] - m_gt["precision"])),
        ("delta_wrong_per480", m_pred["wrong_per_480"] - m_gt["wrong_per_480"]),
        ("delta_hits_per480", m_pred["hits_per_480"] - m_gt["hits_per_480"]),
        ("delta_hits", m_pred["hits"] - m_gt["hits"]),
        ("delta_outputs", m_pred["outputs"] - m_gt["outputs"]),
    ]: pt[name] = val
    bs = bootstrap_paired(gt, pred, n_boot=N_BOOT, seed=SEED)
    bsum = summarize_boot(bs)
    q = list(csv.DictReader((out / "mask_quality.csv").open(encoding="utf-8")))
    qsum = quality_summary(q)
    # CSV summaries
    sfields = ["arm", "n", "outputs", "hits", "accepted", "accepted_correct", "accepted_wrong",
               "coverage_total", "coverage_output_conditioned", "risk", "precision",
               "auroc_all_480", "auroc_outputs_only", "wrong_per_480"]
    with (out / "predmask_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields); w.writeheader()
        w.writerow({"arm": "gt_mask", **{k: m_gt[k] for k in sfields[1:]}})
        w.writerow({"arm": "pred_mask", **{k: m_pred[k] for k in sfields[1:]}})
    with (out / "predmask_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["metric", "point", "boot_mean", "ci95_lo", "ci95_hi", "valid", "invalid"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for name, val in pt.items():
            if name in bsum["contrasts"]:
                b = bsum["contrasts"][name]
                w.writerow({"metric": name, "point": val, "boot_mean": b["mean"],
                            "ci95_lo": b["ci95"][0], "ci95_hi": b["ci95"][1],
                            "valid": b["valid"], "invalid": b["invalid"]})
    with (out / "predmask_point_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "point"]); w.writeheader()
        for name, val in pt.items(): w.writerow({"metric": name, "point": val})
    with (out / "predmask_bootstrap_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["arm", "metric", "mean", "ci95_lo", "ci95_hi", "valid", "invalid"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for arm, d in bsum["arms"].items():
            for name, x in d.items():
                w.writerow({"arm": arm, "metric": name, "mean": x["mean"], "ci95_lo": x["ci95"][0],
                            "ci95_hi": x["ci95"][1], "valid": x["valid"], "invalid": x["invalid"]})
    with (out / "predmask_transitions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["transition", "count"]); w.writeheader()
        for k, v in trans.items(): w.writerow({"transition": k, "count": v})
    with (out / "predmask_hit2x2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["cell", "count"]); [w.writerow([k, v]) for k, v in hit2.items()]
    # per scene
    ps = []
    for arm, rows in [("gt_mask", gt), ("pred_mask", pred)]:
        for s in sorted({r["scene"] for r in rows}):
            r = [x for x in rows if x["scene"] == s]; m = arm_metrics(r)
            ps.append({"arm": arm, "scene": s, "n": len(r), "outputs": m["outputs"], "hits": m["hits"],
                       "accepted": m["accepted"], "accepted_correct": m["accepted_correct"],
                       "accepted_wrong": m["accepted_wrong"], "coverage_total": m["coverage_total"],
                       "risk": m["risk"]})
    with (out / "predmask_by_scene.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ps[0])); w.writeheader(); w.writerows(ps)
    with (out / "mask_quality_summary.csv").open("w", newline="", encoding="utf-8") as f:
        f.write("metric,mean,median,min,max\n")
        for c in ("mask_iou", "mask_recall", "mask_precision", "area_ratio", "seconds"):
            x = qsum[c]; f.write(f"{c},{x['mean']},{x['median']},{x['min']},{x['max']}\n")
    result = {"protocol": "Pose-Trust III v1.1", "tau": FROZEN_TAU,
              "summary": {"gt_mask": m_gt, "pred_mask": m_pred},
              "point_contrasts": pt, "state_transitions": trans, "hit2x2": hit2,
              "mask_quality": qsum, "bootstrap": bsum}
    (out / "predmask_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"gt": m_gt, "pred": m_pred, "point": pt, "states": trans, "hit2": hit2}, indent=2))
    print("bootstrap", json.dumps(bsum["contrasts"], indent=2))


if __name__ == "__main__":
    main()
