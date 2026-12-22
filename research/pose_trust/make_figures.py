#!/usr/bin/env python3
"""Create the pre-specified figures from the generated eval tables."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust"
E, F = R / "eval", R / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 160, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": .25, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GRED = "#2e75b6", "#d97706", "#2b8a57", "#c54242"


def load():
    rows = []
    for r in csv.DictReader((E / "panel_C_scores.csv").open()):
        if r["panel"] == "dev":
            continue
        rr = {"key": r["key"], "scene": int(r["scene"]), "hit": int(r["hit"]), "output": int(r["output"]),
              "score_final": None if r["score_final"] == "" else float(r["score_final"]),
              "visibility": float(r["visibility"]), "panel": r["panel"]}
        rows.append(rr)
    prim = json.loads((E / "risk_primary.json").read_text())
    return rows, prim


def risk_curve(rows, score_key="score_final"):
    outs = [r for r in rows if r["output"] and r["score_final"] is not None]
    outs.sort(key=lambda r: (-r["score_final"], r["key"]))
    y = np.array([r["hit"] for r in outs]); cum = np.cumsum(1 - y); k = np.arange(1, len(y) + 1)
    cov = k / len(rows); risk = cum / k
    return cov, risk


def fig_risk_coverage(rows, prim):
    cov, risk = risk_curve(rows)
    p = prim["primary"]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(cov, risk, color=BLUE, lw=2.4, label="Final score ranking (C arm, 6,085 instances)")
    ax.scatter([p["coverage_total"]], [p["risk"]], s=70, color=ORANGE, zorder=5,
               label=f"Frozen τ*: coverage {p['coverage_total']:.1%}, risk {p['risk']:.1%}")
    all_out_risk = 1 - p["correct"] / p["outputs"]
    ax.axhline(all_out_risk, color="gray", ls=":", lw=1.2,
               label=f"Accept all 5,964 outputs (risk {all_out_risk:.1%})")
    ax.set_xlabel("Coverage = accepted / all 6,085")
    ax.set_ylabel("Selective risk (wrong accepted / accepted)")
    ax.set_title("Risk–coverage: final joint score, frozen dev threshold")
    ax.set_xlim(0, p["outputs"] / p["n"] * 1.01); ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(F / "risk_coverage.png"); plt.close(fig)


def fig_per_scene(prim):
    sc = sorted(prim["leave_one_scene_out"], key=lambda x: x["left_out_scene"])
    # recompute per-scene values directly from the JSON would need full counts; use per_scene.csv
    rows = list(csv.DictReader((E / "per_scene.csv").open()))
    rows = [r for r in rows if r["risk"] not in ("", None)]
    rows.sort(key=lambda r: float(r["risk"]))
    labels = [r["scene"] for r in rows]
    risk = np.array([float(r["risk"]) for r in rows]); rr = np.array([float(r["random_out_risk"]) for r in rows])
    cov = np.array([float(r["coverage_total"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(rows))
    axes[0].hlines(y, np.minimum(risk, rr), np.maximum(risk, rr), color="#cbd5e1", lw=2)
    axes[0].scatter(risk, y, color=BLUE, label="observed accepted risk", zorder=3)
    axes[0].scatter(rr, y, color=ORANGE, marker="D", s=28, label="same-scene random over outputs", zorder=3)
    axes[0].set_yticks(y, labels); axes[0].invert_yaxis()
    axes[0].set_xlabel("Risk (lower is better)"); axes[0].set_title("Scene-level risk at frozen τ*")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].barh(y, cov, color=GREEN, alpha=.8); axes[1].set_yticks(y, labels); axes[1].invert_yaxis()
    axes[1].set_xlabel("Coverage (accepted / scene n)"); axes[1].set_title("Coverage by scene")
    fig.tight_layout(); fig.savefig(F / "per_scene.png"); plt.close(fig)


def fig_reliability(prim):
    d = prim["calibration_deciles"]
    x = [r["decile_from_low"] for r in d]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(x, [r["empirical_success_rate"] for r in d], "-o", color=BLUE, lw=2)
    for r in d:
        ax.annotate(str(r["n"]), (r["decile_from_low"], r["empirical_success_rate"]), fontsize=7,
                    xytext=(0, 6), textcoords="offset points", ha="center")
    ax.set_xlabel("Score deciles among outputs (1 = lowest final score)")
    ax.set_ylabel("Empirical strict success rate")
    ax.set_title("Reliability of the uncalibrated joint score (6,085 requests, 5,964 outputs)")
    ax.set_xticks(x); ax.set_ylim(0, 1)
    fig.savefig(F / "reliability.png"); plt.close(fig)


def fig_residual():
    p = E / "residual_158_results.jsonl"
    if not p.exists():
        return
    recs = [json.loads(l) for l in p.open()]
    cats = {"both correct": 0, "score only": 0, "votes only": 0, "both wrong": 0}
    for r in recs:
        a = r["arms"]["score"]["hit"]; b = r["arms"]["votes"]["hit"]
        if a and b: cats["both correct"] += 1
        elif a: cats["score only"] += 1
        elif b: cats["votes only"] += 1
        else: cats["both wrong"] += 1
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.bar(list(cats), list(cats.values()), color=[GREEN, BLUE, ORANGE, GRED])
    for i, v in enumerate(cats.values()):
        ax.text(i, v + 1.5, str(v), ha="center")
    ax.set_ylabel("Number of residual instances (n=158)")
    ax.set_title("158 residual check: paired correctness of score vs votes Top-5")
    fig.savefig(F / "residual_paired.png"); plt.close(fig)


def fig_signals(rows):
    sigs = ["score_final", "initial_best", "initial_margin", "final_margin", "rule_agreement"]
    allr = [r for r in rows if r["output"]]
    # reload raw for fields
    full = {r["key"]: r for r in csv.DictReader((E / "panel_C_scores.csv").open())}
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    colors = [BLUE, ORANGE, GREEN, "#7b4bb7", GRED]
    for s, c in zip(sigs, colors):
        vals = []
        for r in allr:
            v = full[r["key"]].get(s, "")
            if v == "": v = None
            vals.append(np.nan if v is None else float(v))
        vals = np.array(vals, float)
        defined = np.isfinite(vals)
        idx = np.where(defined)[0]
        # sort actual keys: (-confidence, key ascending) -- protocol tie rule
        idx = sorted(idx.tolist(), key=lambda i: (-vals[i], allr[i]["key"]))
        keylist = [allr[i]["key"] for i in idx]
        y = np.array([full[k]["hit"] == "1" for k in keylist], int)
        if not len(y): continue
        cov = np.arange(1, len(y) + 1) / len(rows); rr = np.cumsum(1 - y) / np.arange(1, len(y) + 1)
        ax.plot(cov, rr, lw=1.8, color=c, label=s)
    ax.set_xlim(0, 0.981); ax.set_ylim(0, 1)
    ax.set_xlabel("Coverage (defined output confidence; all 6,085 denominator)")
    ax.set_ylabel("Selective risk")
    ax.set_title("Secondary confidence signals (descriptive ranking curves)")
    ax.legend(fontsize=8); fig.savefig(F / "signals_risk_coverage.png"); plt.close(fig)


def main():
    rows, prim = load()
    fig_risk_coverage(rows, prim); fig_per_scene(prim); fig_reliability(prim); fig_residual(); fig_signals(rows)
    print("figures written to", F)


if __name__ == "__main__":
    main()
