#!/usr/bin/env python3
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_ii"
E, F = R / "eval", R / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 160, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": .25, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, RED = "#2e75b6", "#d97706", "#2b8a57", "#c54242"
CONDS = ["clean", "erode2", "dilate2", "right3", "drop30"]
COL = dict(zip(CONDS, [BLUE, ORANGE, "#8b5cf6", GREEN, RED]))


def fig_calibration():
    rows = list(csv.DictReader((E / "calibration_summary.csv").open()))
    alpha = np.array([float(r["alpha"]) for r in rows])
    risk = np.array([float(r["pooled_risk"]) if r["pooled_risk"] else np.nan for r in rows])
    cov = np.array([float(r["pooled_coverage"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(alpha * 100, risk * 100, "-o", color=BLUE, lw=2)
    axes[0].plot([5, 20], [5, 20], "--", color="gray", label="target = realized")
    axes[0].set_xlabel("target α (%)"); axes[0].set_ylabel("pooled held-out risk (%)")
    axes[0].set_title("Cross-fitted empirical risk targeting (6,085)"); axes[0].legend()
    axes[1].plot(alpha * 100, cov * 100, "-s", color=GREEN, lw=2)
    axes[1].set_xlabel("target α (%)"); axes[1].set_ylabel("coverage (%)")
    axes[1].set_title("Coverage cost at each target")
    fig.tight_layout(); fig.savefig(F / "calibration.png"); plt.close(fig)


def by_cond_rows():
    rows = list(csv.DictReader((E / "stress_C_scores.csv").open()))
    return rows


def fig_stress_curve():
    rows = by_cond_rows()
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for c in CONDS:
        v = [r for r in rows if r["condition"] == c and r["rank"] not in ("", "None")]
        v.sort(key=lambda r: (-float(r["score"]), r["key"]))
        y = np.array([int(r["hit"]) for r in v]); cum = np.cumsum(1 - y); k = np.arange(1, len(y) + 1)
        ax.plot(k / 480, cum / k, color=COL[c], lw=1.8, label=c)
    ax.set_xlim(0, 480 / 480); ax.set_ylim(0, 1)
    ax.set_xlabel("Coverage (accepted / 480; frozen τ* not applied to curve)")
    ax.set_ylabel("Selective risk"); ax.set_title("C-arm risk–coverage under mask/depth stress (480 test)")
    ax.legend(fontsize=8); fig.savefig(F / "stress_risk_coverage.png"); plt.close(fig)


def fig_stress_per_scene():
    rows = list(csv.DictReader((E / "stress_by_scene.csv").open()))
    scenes = sorted({int(r["scene"]) for r in rows})
    mat = np.full((len(CONDS), len(scenes)), np.nan)
    for r in rows:
        if r["condition"] in CONDS and r["risk"]:
            mat[CONDS.index(r["condition"]), scenes.index(int(r["scene"]))] = 100 * float(r["risk"])
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=max(40, np.nanmax(mat)))
    ax.set_yticks(range(len(CONDS)), CONDS); ax.set_xticks(range(len(scenes)), scenes)
    ax.set_xlabel("scene"); ax.set_title("Stress per-scene selective risk at frozen τ* (%)")
    fig.colorbar(im, ax=ax, shrink=.8); fig.tight_layout(); fig.savefig(F / "stress_per_scene.png"); plt.close(fig)


def main():
    fig_calibration(); fig_stress_curve(); fig_stress_per_scene()


if __name__ == "__main__":
    main()
