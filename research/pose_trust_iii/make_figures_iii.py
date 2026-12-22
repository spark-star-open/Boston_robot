#!/usr/bin/env python3
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_iii"; E, F = R / "eval", R / "figures"
import sys
sys.path.insert(0, str(ROOT / "research/pose_trust"))
from confidence import FROZEN_TAU
plt.rcParams.update({"figure.dpi": 160, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": .25,
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def curves():
    rows = list(csv.DictReader((E / "predmask_C_scores.csv").open()))
    b = list(csv.DictReader((E / "gt_control_scores.csv").open()))
    def vals(rs):
        v = [(float(r["score"]), int(r["hit"]), r["key"]) for r in rs if r["rank"] not in ("", "None")]
        v.sort(key=lambda x: (-x[0], x[2]))
        y = np.array([x[1] for x in v]); k = np.arange(1, len(y)+1)
        return k / 480, np.cumsum(1 - y) / k
    return vals(b), vals(rows)


def fig_curve():
    (cg, rg), (cp, rp) = curves()
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(cg, rg, color="#2e75b6", lw=2.2, label="GT mask (Phase I C arm)")
    ax.plot(cp, rp, color="#d97706", lw=2.2, label="MobileSAM predicted mask (oracle box)")
    ax.set_xlabel("Coverage = accepted / 480"); ax.set_ylabel("Selective risk")
    ax.set_xlim(0, cg.max()*1.05); ax.set_ylim(0, 1)
    ax.set_title("Risk–coverage: oracle-box-prompted MobileSAM masks vs GT masks (480)")
    ax.legend(fontsize=8); fig.savefig(F / "predmask_risk_coverage.png"); plt.close(fig)


def fig_iou():
    q = list(csv.DictReader((E / "mask_quality.csv").open()))
    iou = np.array([float(r["mask_iou"]) for r in q])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.hist(iou, bins=np.linspace(0, 1, 21), color="#2e75b6", edgecolor="white")
    ax.axvline(float(np.mean(iou)), color="#d97706", ls="--", label=f"mean {np.mean(iou):.3f}")
    ax.axvline(float(np.median(iou)), color="#2b8a57", ls=":", label=f"median {np.median(iou):.3f}")
    ax.set_xlabel("Mask IoU vs GT visible mask"); ax.set_ylabel("Instances (n=480)")
    ax.set_title("Mask quality of oracle-box-prompted MobileSAM (480 test)")
    ax.legend(); fig.savefig(F / "mask_iou.png"); plt.close(fig)


if __name__ == "__main__":
    fig_curve(); fig_iou()
