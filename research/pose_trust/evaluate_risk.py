#!/usr/bin/env python3
"""Frozen analysis plan: risk–coverage of the final C-arm pose output.

Reads eval/panel_C_scores.csv (written by replay_cache.py), never raw labels for
confidence decisions.  All formulas/frozen choices are in protocol.md §2.

Outputs under research/pose_trust/eval/:
  risk_primary.json, per_scene.csv, per_object.csv, per_panel.csv, visibility.csv,
  risk_signals.csv, calibration_deciles.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from confidence import FROZEN_TAU

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research" / "pose_trust"
EVAL = RESEARCH / "eval"
SEED = 20261222
N_BOOT = 10000
N_MC = 20000
SIGNALS = ["score_final", "initial_best", "initial_margin", "final_margin", "rule_agreement"]


def _num(s):
    return None if s in ("", None) else float(s)


def load_rows():
    rows = []
    with (EVAL / "panel_C_scores.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out = {
                "key": r["key"], "panel": r["panel"], "scene": int(r["scene"]),
                "object": int(r["object"]), "visibility": float(r["visibility"]),
                "valid_fraction": float(r["valid_fraction"]), "diameter": float(r["diameter"]),
                "output": int(r["output"]), "hit": int(r["hit"]), "rank": r["rank"],
                "stage": r["stage"], "mssd": _num(r["mssd"]),
            }
            for s in SIGNALS:
                out[s] = _num(r[s])
            rows.append(out)
    return rows


def acceptance_mask(rows, tau=FROZEN_TAU):
    """The only accept/reject rule: output exists and final score >= tau (ties accepted)."""
    return np.array([bool(r["output"]) and r["score_final"] is not None
                     and float(r["score_final"]) >= tau for r in rows], dtype=bool)


def signal_order(rows, signal):
    """Return raw values, defined mask (output & finite), and protocol ordering."""
    raw = np.array([np.nan if r[signal] is None else float(r[signal]) for r in rows], dtype=float)
    output = np.array([r["output"] for r in rows], dtype=int)
    defined = np.isfinite(raw) & (output == 1)
    idx = np.where(defined)[0]
    order = sorted(idx.tolist(), key=lambda i: (-raw[i], rows[i]["key"]))
    return raw, defined, order


def compute_scene_stats(rows, tau=FROZEN_TAU):
    by = defaultdict(lambda: {"n": 0, "outputs": 0, "correct": 0, "accepted": 0, "accepted_correct": 0})
    accept = acceptance_mask(rows, tau)
    for r, a in zip(rows, accept):
        d = by[r["scene"]]
        d["n"] += 1
        if r["output"]:
            d["outputs"] += 1
            d["correct"] += r["hit"]
            if a:
                d["accepted"] += 1
                d["accepted_correct"] += r["hit"]
    return dict(by)


def _risk(accepted, accepted_correct):
    if accepted == 0:
        return None
    return 1.0 - accepted_correct / accepted


def random_risks(stats):
    """Output-conditioned primary and all-request secondary random baselines."""
    den = sum(v["accepted"] for v in stats.values())
    if den == 0:
        return {"random_out": None, "random_all": None, "expect_correct_out": None,
                "expect_correct_all": None}
    ec_out = sum(v["accepted"] * v["correct"] / v["outputs"]
                 for v in stats.values() if v["outputs"] > 0)
    ec_all = sum(v["accepted"] * v["correct"] / v["n"] for v in stats.values())
    return {"random_out": 1.0 - ec_out / den, "random_all": 1.0 - ec_all / den,
            "expect_correct_out": ec_out, "expect_correct_all": ec_all}


def primary_summary(rows, tau=FROZEN_TAU, scene_stats=None):
    stats = scene_stats or compute_scene_stats(rows, tau)
    n = sum(v["n"] for v in stats.values())
    outputs = sum(v["outputs"] for v in stats.values())
    correct = sum(v["correct"] for v in stats.values())
    accepted = sum(v["accepted"] for v in stats.values())
    accepted_correct = sum(v["accepted_correct"] for v in stats.values())
    risk = _risk(accepted, accepted_correct)
    r = random_risks(stats)
    scene_risks = [(v["accepted"], _risk(v["accepted"], v["accepted_correct"]),
                    None if v["accepted"] == 0 or v["outputs"] == 0
                    else 1.0 - v["correct"] / v["outputs"])
                   for v in stats.values()]
    valid_scene = [(risk_s, rand_s) for a, risk_s, rand_s in scene_risks if risk_s is not None]
    # object-equal risk (after threshold; descriptive only)
    byobj = defaultdict(lambda: {"a": 0, "ac": 0})
    for row in rows:
        if row["output"] and row["score_final"] >= tau:
            byobj[row["object"]]["a"] += 1
            byobj[row["object"]]["ac"] += row["hit"]
    obj = [1 - v["ac"] / v["a"] for v in byobj.values() if v["a"] > 0]
    obj_valid = sum(1 for v in byobj.values() if v["a"] > 0)
    improved = sum(1 for risk_s, rand_s in valid_scene if rand_s - risk_s > 0) if valid_scene else 0
    out = {
        "tau": tau, "n": n, "outputs": outputs, "correct": correct, "accepted": accepted,
        "accepted_correct": accepted_correct, "accepted_wrong": accepted - accepted_correct,
        "coverage_total": accepted / n, "coverage_output_conditioned": accepted / outputs if outputs else None,
        "risk": risk, "precision": None if accepted == 0 else accepted_correct / accepted,
        "counts_per_100_requests": {
            "correct_accepted": 100 * accepted_correct / n,
            "wrong_accepted": 100 * (accepted - accepted_correct) / n,
            "rejected": 100 * (n - accepted) / n,
        },
        "random_out_risk": r["random_out"], "delta_out_pp": None if risk is None else 100 * (r["random_out"] - risk),
        "random_all_risk": r["random_all"], "delta_all_pp": None if risk is None else 100 * (r["random_all"] - risk),
        "scenes_valid": len(valid_scene), "scenes_total": len(stats),
        "scenes_with_positive_output_baseline_delta": improved,
        "scene_equal_risk": float(np.mean([x[0] for x in valid_scene])) if valid_scene else None,
        "scene_equal_random_out": float(np.mean([x[1] for x in valid_scene])) if valid_scene else None,
        "object_equal_risk": float(np.mean(obj)) if obj else None, "object_valid_groups": obj_valid,
        "worst_scene_risk": None,
    }
    valid_s = [(s, _risk(v["accepted"], v["accepted_correct"])) for s, v in stats.items() if v["accepted"] > 0]
    if valid_s:
        s, rsk = max(valid_s, key=lambda x: x[1])
        out["worst_scene_risk"] = {"scene": s, "risk": rsk, "accepted": stats[s]["accepted"],
                                   "coverage": stats[s]["accepted"] / stats[s]["n"]}
    return out, stats


def bootstrap(stats, n_boot=N_BOOT, seed=SEED):
    """17-scene cluster bootstrap for risk, primary ΔR and coverage."""
    sc = sorted(stats)
    n = np.array([stats[s]["n"] for s in sc], float)
    o = np.array([stats[s]["outputs"] for s in sc], float)
    c = np.array([stats[s]["correct"] for s in sc], float)
    a = np.array([stats[s]["accepted"] for s in sc], float)
    ac = np.array([stats[s]["accepted_correct"] for s in sc], float)
    eout = np.divide(a * c, o, out=np.zeros_like(a), where=o > 0)
    eall = a * c / n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sc), size=(n_boot, len(sc)))
    asum, acsum = a[idx].sum(axis=1), ac[idx].sum(axis=1)
    osum = o[idx].sum(axis=1)
    eoutsum = eout[idx].sum(axis=1)
    eallsum = eall[idx].sum(axis=1)
    valid = asum > 0
    risk = np.full(len(asum), np.nan)
    delta_out = np.full(len(asum), np.nan)
    delta_all = np.full(len(asum), np.nan)
    risk[valid] = 1 - acsum[valid] / asum[valid]
    delta_out[valid] = (acsum[valid] - eoutsum[valid]) / asum[valid]
    delta_all[valid] = (acsum[valid] - eallsum[valid]) / asum[valid]
    # coverage is defined (0) even if a bootstrap draw accepts nothing; only risk/ΔR are NA there.
    nsum = np.array([stats[s]["n"] for s in sc], float)[idx].sum(axis=1)
    cov = asum / nsum
    q = lambda x: list(map(float, np.nanpercentile(x, [2.5, 97.5])))
    return {
        "seed": seed, "replicates": n_boot, "valid_draws": int(valid.sum()),
        "invalid_draws": int((~valid).sum()),
        "risk_ci95": q(risk), "risk_mean": float(np.nanmean(risk)),
        "delta_out_pp_ci95": (100 * np.nanpercentile(delta_out, [2.5, 97.5])).tolist(),
        "delta_out_pp_mean": float(100 * np.nanmean(delta_out)),
        "delta_all_pp_ci95": (100 * np.nanpercentile(delta_all, [2.5, 97.5])).tolist(),
        "coverage_ci95": q(cov), "coverage_mean": float(np.nanmean(cov)),
    }


def leave_one_scene_out(stats):
    res = []
    for drop in sorted(stats):
        fs = {k: v for k, v in stats.items() if k != drop}
        rr = random_risks(fs)
        a = sum(v["accepted"] for v in fs.values())
        ac = sum(v["accepted_correct"] for v in fs.values())
        n = sum(v["n"] for v in fs.values())
        risk = _risk(a, ac)
        res.append({"left_out_scene": drop, "n": n, "accepted": a,
                    "coverage": None if n == 0 else a / n,
                    "risk": risk,
                    "delta_out_pp": None if risk is None or rr["random_out"] is None
                    else 100 * (rr["random_out"] - risk)})
    return res


def mc_pvalue(stats, observed_correct, n_mc=N_MC, seed=SEED):
    """One-sided Monte-Carlo p for the primary output-conditioned baseline."""
    rng = np.random.default_rng(seed)
    total_a = sum(v["accepted"] for v in stats.values())
    if total_a == 0:
        return {"p_out": None, "p_all": None}
    p = []
    for scope in ("outputs", "n"):
        draws = np.zeros(n_mc)
        for v in stats.values():
            a = int(v["accepted"])
            if a == 0:
                continue
            pop = int(v[scope])
            good = int(v["correct"] if scope == "outputs" else v["correct"])
            # correct outputs are within the output population too
            if scope == "n":
                good = int(v["correct"])
            draws += rng.hypergeometric(good, pop - good, a, size=n_mc)
        p.append(float((1 + np.sum(draws >= observed_correct)) / (1 + n_mc)))
    return {"p_out": p[0], "p_all": p[1], "replicates": n_mc, "seed": seed}


def write_scene_and_groups(rows, stats, tau):
    EVAL.mkdir(parents=True, exist_ok=True)
    fields = ["scene", "n", "outputs", "correct", "accepted", "accepted_correct",
              "coverage_total", "risk", "random_out_risk", "delta_out_pp",
              "random_all_risk", "delta_all_pp"]
    with (EVAL / "per_scene.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in sorted(stats):
            v = stats[s]
            r = random_risks({s: v})
            risk = _risk(v["accepted"], v["accepted_correct"])
            w.writerow({"scene": s, **{k: v[k] for k in fields[1:6]},
                        "coverage_total": v["accepted"] / v["n"],
                        "risk": "" if risk is None else risk,
                        "random_out_risk": "" if r["random_out"] is None else r["random_out"],
                        "delta_out_pp": "" if risk is None or r["random_out"] is None else 100 * (r["random_out"] - risk),
                        "random_all_risk": "" if r["random_all"] is None else r["random_all"],
                        "delta_all_pp": "" if risk is None or r["random_all"] is None else 100 * (r["random_all"] - risk)})
    # object table and panel table (descriptive)
    for name, group in [("object", "object"), ("panel", "panel")]:
        by = defaultdict(lambda: {"n": 0, "outputs": 0, "correct": 0, "accepted": 0, "accepted_correct": 0})
        for r in rows:
            d = by[r[group]]
            d["n"] += 1
            if r["output"]:
                d["outputs"] += 1
                d["correct"] += r["hit"]
                if r["score_final"] >= tau:
                    d["accepted"] += 1
                    d["accepted_correct"] += r["hit"]
        with (EVAL / f"per_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([name, "n", "outputs", "correct", "accepted", "accepted_correct", "coverage_total", "risk"])
            for key in sorted(by):
                v = by[key]
                risk = _risk(v["accepted"], v["accepted_correct"])
                w.writerow([key, v["n"], v["outputs"], v["correct"], v["accepted"], v["accepted_correct"],
                            v["accepted"] / v["n"], "" if risk is None else risk])
    # visibility strata (GT only for descriptive reporting; never confidence)
    bins = [("low_lt_0.5", 0.0, 0.5), ("mid_0.5_to_lt_0.85", 0.5, 0.85), ("high_ge_0.85", 0.85, 1.01)]
    with (EVAL / "visibility.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "n", "outputs", "correct", "accepted", "accepted_correct", "coverage_total", "risk"])
        for name, lo, hi in bins:
            group = [r for r in rows if lo <= r["visibility"] < hi]
            if not group:
                w.writerow([name, 0, "", "", "", "", "", ""])
                continue
            n = len(group); outputs = sum(r["output"] for r in group); correct = sum(r["hit"] for r in group)
            accepted = [r for r in group if r["output"] and r["score_final"] >= tau]
            ac = sum(r["hit"] for r in accepted)
            w.writerow([name, n, outputs, correct, len(accepted), ac, len(accepted) / n,
                        "" if not accepted else 1 - ac / len(accepted)])


def auroc(y, scores):
    y = np.asarray(y, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    ranks = rankdata(np.asarray(scores, dtype=float), method="average")
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate_signals(rows, tau):
    N = len(rows)
    y = np.array([r["hit"] for r in rows], int)
    output = np.array([r["output"] for r in rows], int)
    out = []
    for signal in SIGNALS:
        raw, defined, order = signal_order(rows, signal)
        # Missing -> -inf for the all-instance AUROC (Y unchanged); ties handled by rankdata.
        for_auc = np.where(np.isfinite(raw), raw, -np.inf)
        auc = auroc(y, for_auc)
        M = len(order)
        if M:
            yo = y[order]
            cum = np.cumsum(1 - yo)
            ks = np.arange(1, M + 1)
            aurc = float(np.mean(cum / ks))
            fixed = {}
            for q in (0.25, 0.5, 0.75):
                k = int(np.floor(q * N))
                fixed[str(q)] = (None if k > M else {"k": k,
                                 "coverage": k / N,
                                 "risk": float(1 - yo[:k].mean())})
        else:
            aurc, fixed = None, {}
        out.append({"signal": signal, "auroc_all_6085": auc,
                    "n_defined_all": int(np.isfinite(raw).sum()),
                    "n_defined_outputs": M, "aurc_defined_outputs": aurc,
                    "fixed_coverage": json.dumps(fixed, ensure_ascii=False)})
    with (EVAL / "risk_signals.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ["signal", "auroc_all_6085", "n_defined_all", "n_defined_outputs",
                "aurc_defined_outputs", "fixed_coverage"]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    return out


def calibration_deciles(rows):
    outs = [r for r in rows if r["output"]]
    outs.sort(key=lambda r: (r["score_final"], r["key"]))
    groups = np.array_split(np.arange(len(outs)), 10)
    out = []
    for d, idx in enumerate(groups, 1):
        vals = [outs[i] for i in idx]
        scores = [v["score_final"] for v in vals]
        out.append({"decile_from_low": d, "n": len(vals), "score_min": min(scores),
                    "score_max": max(scores), "mean_score": float(np.mean(scores)),
                    "success_n": sum(v["hit"] for v in vals),
                    "empirical_success_rate": float(np.mean([v["hit"] for v in vals]))})
    with (EVAL / "calibration_deciles.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=FROZEN_TAU)
    args = ap.parse_args()
    rows = load_rows()
    dev = [r for r in rows if r["panel"] == "dev"]
    evalrows = [r for r in rows if r["panel"] != "dev"]
    if len(evalrows) != 6085 or len(dev) != 100:
        raise AssertionError((len(evalrows), len(dev)))
    dsc = [r["score_final"] for r in dev if r["output"]]
    if abs(float(np.median(dsc)) - args.tau) > 1e-15:
        raise AssertionError(("tau", np.median(dsc), args.tau))
    primary, stats = primary_summary(evalrows, args.tau)
    bs = bootstrap(stats)
    loo = leave_one_scene_out(stats)
    p = mc_pvalue(stats, primary["accepted_correct"])
    signals = evaluate_signals(evalrows, args.tau)
    cal = calibration_deciles(evalrows)
    write_scene_and_groups(evalrows, stats, args.tau)
    result = {"protocol_version": "v1.2", "tau": args.tau,
              "tau_rule": "median of dev C final-only scores over 99 outputs",
              "dev": {"n": len(dev), "outputs": sum(r["output"] for r in dev),
                      "hits": sum(r["hit"] for r in dev), "median": float(np.median(dsc))},
              "primary": primary, "bootstrap": bs, "monte_carlo": p,
              "leave_one_scene_out": loo,
              "signals": signals, "calibration_deciles": cal}
    (EVAL / "risk_primary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"primary": primary, "bootstrap": bs, "mc": p}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
