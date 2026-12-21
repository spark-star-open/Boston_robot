"""Generate publication-style figures directly from frozen analysis tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {
    "blue": "#2563EB", "green": "#15803D", "red": "#DC2626",
    "gray": "#6B7280", "lightgray": "#D1D5DB", "amber": "#D97706",
    "navy": "#1E3A8A", "bg": "#F8FAFC",
}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11.5,
        "axes.titleweight": "bold", "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": .22,
        "grid.linewidth": .6, "legend.frameon": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "savefig.dpi": 210,
    })


def save(fig, path: Path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def fig_transition(w: pd.DataFrame, summary: dict, out: Path):
    h = summary["plain_vs_ppf"]
    fig, axes = plt.subplots(
        1, 2, figsize=(10.0, 4.05), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained"
    )
    ax = axes[0]
    both, rec, lost, wrong = h["both_correct"], h["recovered_wrong_to_right"], h["lost_right_to_wrong"], h["both_wrong"]
    names = ["PPF only", "PPF + plain ICP"]
    correct = [both + lost, both + rec]
    yy = [1, 0]
    bars = ax.barh(yy, correct, color=[COL["gray"], COL["blue"]], height=.42)
    for bar, c in zip(bars, correct):
        ax.text(c + len(w) * .015, bar.get_y() + bar.get_height() / 2, f"{c} / {len(w)}   ({100*c/len(w):.2f}%)",
                ha="left", va="center", fontweight="bold", fontsize=10, color="#111827")
    ax.set_yticks(yy, names)
    ax.set_xlim(0, len(w) * 1.02)
    ax.set_xlabel("Real T-LESS instances")
    ax.set_title("A. Paired success on real instances", pad=10)
    ax.text(.0, -.34, "Bars show correct poses only (MSSD/d < 0.10); the remaining instances are incorrect.",
            transform=ax.transAxes, fontsize=8.2, color="#374151")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    values = [both + lost, rec, -lost, both + rec]
    labels = ["Start\ncorrect", "Recovered\n(+)", "Lost\n(−)", "End\ncorrect"]
    colors = [COL["blue"], COL["green"], COL["red"], COL["blue"]]
    bars = ax.bar(range(4), values, color=colors, width=.68)
    for b, val in zip(bars, values):
        if val >= 0:
            ax.text(b.get_x() + b.get_width() / 2, val + max(correct) * .018, f"+{val}" if b in bars[1:2] else f"{val}",
                    ha="center", va="bottom", fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, .012 * max(correct), f"−{-val}", color=COL["red"],
                    ha="center", va="bottom", fontweight="bold")
    ax.axhline(0, color="#111827", lw=.8)
    ax.set_xticks(range(4), labels, fontsize=8.5)
    ax.set_ylabel("Instances")
    ax.set_ylim(0, max(correct) * 1.23)
    ax.set_title("B. Gains and losses", pad=10)
    ci = h["net_risk_diff_pp_ci95"]
    ax.text(.5, .93, f"Net: {h['net_risk_diff_pp']:+.2f} pp  |  95% scene-bootstrap CI [{ci[0]:+.2f}, {ci[1]:+.2f}]",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=.3", fc="#EFF6FF", ec="#BFDBFE", lw=.6))
    fig.suptitle("Ordinary ICP raises recall: what kind of improvement is it?", x=.5, y=1.055, fontsize=13, fontweight="bold")
    save(fig, out / "fig1_paired_success.png")


def fig_error_scatter(w: pd.DataFrame, out: Path):
    eps = 1e-5
    x = w.mssd_norm_ppf.clip(lower=eps).to_numpy()
    y = w.mssd_norm_plain.clip(lower=eps).to_numpy()
    cat = np.where(w.correct_mssd_ppf & w.correct_mssd_plain, "both_correct",
          np.where(~w.correct_mssd_ppf & w.correct_mssd_plain, "recovered",
          np.where(w.correct_mssd_ppf & ~w.correct_mssd_plain, "lost", "both_wrong")))
    cols = {"both_correct": COL["blue"], "recovered": COL["green"], "lost": COL["red"], "both_wrong": "#9CA3AF"}
    labs = {"both_correct": "Both correct", "recovered": "Recovered", "lost": "Lost", "both_wrong": "Both wrong"}
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for key in ["both_wrong", "both_correct", "recovered", "lost"]:
        m = cat == key
        ax.scatter(x[m], y[m], s=24 if key in ("recovered", "lost") else 17, c=cols[key],
                   alpha=.82 if key in ("recovered", "lost") else .55,
                   edgecolors="white" if key in ("recovered", "lost") else "none", linewidths=.35,
                   label=f"{labs[key]}  (n={int(m.sum())})", zorder=3 if key in ("recovered", "lost") else 2)
    lim = [min(x.min(), y.min()) * .8, max(x.max(), y.max()) * 1.25]
    ax.plot(lim, lim, color="#111827", lw=1.0, ls="--", label="No change (y = x)")
    ax.axvline(.1, color=COL["amber"], lw=1.0, ls=":")
    ax.axhline(.1, color=COL["amber"], lw=1.0, ls=":")
    ax.text(.105, lim[1] / 1.6, "success threshold\n0.10 × diameter", color="#92400E", fontsize=8)
    ax.text(.62, .13, "Lower = correct\nfor ICP", transform=ax.transAxes, color=COL["green"], fontsize=8.5, ha="right")
    ax.text(.13, .9, "Higher = correct\nfor PPF only", transform=ax.transAxes, color=COL["red"], fontsize=8.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("MSSD / object diameter — PPF only")
    ax.set_ylabel("MSSD / object diameter — after plain ICP")
    ax.set_title("Per-instance truth error moves in both directions")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.4)
    save(fig, out / "fig2_error_scatter.png")


def fig_residual_truth(w: pd.DataFrame, summary: dict, out: Path):
    h = summary["plain_residual_vs_truth"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.45), layout="constrained")
    ax = axes[0]
    eps = 1e-4
    increased = w.mssd_norm_plain > w.mssd_norm_ppf
    ax.scatter(w.rmsf_mm.clip(lower=eps)[~increased], w.mssd_norm_plain.clip(lower=eps)[~increased],
               s=16, c=COL["blue"], alpha=.55, label="True error did not increase")
    ax.scatter(w.rmsf_mm.clip(lower=eps)[increased], w.mssd_norm_plain.clip(lower=eps)[increased],
               s=17, c=COL["red"], alpha=.6, label="True error increased")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(.1, color=COL["amber"], ls=":", lw=1.0)
    ax.set_xlabel("Final ICP alignment RMS (mm, log scale)")
    ax.set_ylabel("Final true MSSD / diameter (log scale)")
    ax.set_title("A. Final residual vs final true error", pad=10)
    ax.text(.04, .95, f"Spearman ρ = {h['spearman_rms_vs_mssd_after_plain']['rho']:.3f}\nAUROC(final RMS) = {h['auroc_final_rms_for_plain_correct']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=.35", fc="#F8FAFC", ec="#CBD5E1", lw=.6))
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1]
    dx = w.rms_drop_mm.to_numpy()
    dy = (w.mssd_norm_plain - w.mssd_norm_ppf).to_numpy()
    above = dy > 0
    ax.axhspan(0, max(dy.max() * 1.12, .01), color="#FEE2E2", alpha=.55, zorder=0)
    ax.scatter(dx[~above], dy[~above], s=16, c=COL["blue"], alpha=.55, label="Alignment improves, truth same/better")
    ax.scatter(dx[above], dy[above], s=19, c=COL["red"], alpha=.68, edgecolors="white", linewidths=.25,
               label="Alignment improves, truth WORSE")
    ax.axhline(0, color="#111827", lw=.9)
    ax.axvline(0, color="#111827", lw=.9)
    ax.set_xlabel("Reduction in ICP alignment RMS (mm)")
    ax.set_ylabel("Change in true MSSD / diameter")
    ax.set_title("B. Self-fit improves; truth may worsen", pad=10)
    ax.text(.03, .95, f"Residual down: {h['n_rms_down']} / {len(w)}\nResidual down AND true error up: {h['n_decoupled_rms_down_true_up']} / {len(w)}",
            transform=ax.transAxes, va="top", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=.35", fc="#FFFFFF", ec="#FCA5A5", lw=.6))
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Optimizing the alignment objective is not the same as moving toward truth", y=1.055, fontsize=13, fontweight="bold")
    save(fig, out / "fig3_residual_vs_truth.png")


def fig_basin(summary: dict, out: Path):
    rows = [r for r in summary["basin_strata"] if r["coarse_wrong_n"] > 0]
    labels = {"near_0.10-0.25": "Near\n0.10–0.25 d", "mid_0.25-0.50": "Mid\n0.25–0.50 d", "far_>0.50": "Far\n> 0.50 d"}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    x = np.arange(len(rows))
    rates = [r["recovery_rate_pct_within_coarse_wrong"] for r in rows]
    bars = ax.bar(x, rates, width=.58, color=[COL["green"], "#22C55E", "#86EFAC"][:len(rows)])
    for b, r, rate in zip(bars, rows, rates):
        ax.text(b.get_x() + b.get_width()/2, rate + max(rates + [1]) * .035,
                f"{r['recovered_n']} / {r['coarse_wrong_n']}\n({rate:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x, [labels.get(r["coarse_stratum"], r["coarse_stratum"]) for r in rows])
    ax.set_ylabel("Recovered after ICP (% of coarse-wrong instances)")
    ax.set_ylim(0, max(rates + [5]) * 1.35)
    ax.set_title("Recovery is concentrated near the success basin")
    ax.set_xlabel("Ground-truth MSSD of the coarse pose (descriptive stratification)")
    save(fig, out / "fig4_basin_recovery.png")


def fig_tolerance(ana: Path, out: Path):
    t = pd.read_csv(ana / "tolerance_curve.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    styles = {"ppf": (COL["gray"], "--", "o"), "plain": (COL["amber"], "-", "s"), "trimmed": (COL["blue"], "-", "^")}
    for v in ["ppf", "plain", "trimmed"]:
        c, ls, marker = styles[v]
        ax.plot(t.mssd_norm_threshold, t[f"{v}_recall_pct"], color=c, ls=ls, marker=marker, ms=4.5, lw=1.8, label=v)
    ax.axvline(.1, color="#111827", ls=":", lw=1.0)
    ax.text(.102, ax.get_ylim()[1] * .90, "primary\nthreshold", fontsize=8)
    ax.set_xlabel("MSSD / diameter tolerance (a pose is correct below this value)")
    ax.set_ylabel("Recall on 600 real instances (%)")
    ax.set_title("Success–tolerance curves")
    ax.legend(title="Pose", loc="lower right")
    save(fig, out / "fig5_tolerance_curves.png")


def fig_gate(ana: Path, summary: dict, out: Path):
    g = pd.read_csv(ana / "gate_risk_coverage.csv").sort_values("coverage")
    s = summary["exploratory_gate"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    if not len(g):
        plt.close(fig)
        return
    ax.plot(g.coverage * 100, g.selective_accuracy * 100, color=COL["navy"], lw=2.0)
    ax.axhline(s["always_ppf_accuracy_pct"], color=COL["gray"], ls="--", lw=1.1, label=f"Always PPF only: {s['always_ppf_accuracy_pct']:.1f}%")
    ax.axhline(s["always_plain_accuracy_pct"], color=COL["amber"], ls="--", lw=1.1, label=f"Always plain ICP: {s['always_plain_accuracy_pct']:.1f}%")
    ax.set_xlabel("Coverage: accepted fraction of instances (%)")
    ax.set_ylabel("Accuracy among accepted instances (%)")
    ax.set_title("Exploratory leave-one-scene-out confidence gate")
    ax.text(.03, .06, f"OOF AUROC(plain correct) = {s['auroc_plain_oof']:.3f}\nAbstention only; no coarse fallback claimed",
            transform=ax.transAxes, fontsize=8.6,
            bbox=dict(boxstyle="round,pad=.35", fc="#F8FAFC", ec="#CBD5E1", lw=.6))
    ax.legend(loc="lower left", bbox_to_anchor=(0, .23), fontsize=8)
    save(fig, out / "fig6_exploratory_gate.png")


def fig_examples(run: Path, w: pd.DataFrame, ana: Path, out: Path):
    tr = pd.read_csv(run / "tables/trajectories.csv")
    tr = tr[tr.variant == "plain"].copy()
    # Diameter is needed only to draw the success line; get it from the
    # per-case analysis table's normalized MSSD at the final plain pose.
    # d = mssd_mm / mssd_norm is constant and available from endpoints.
    ep = pd.read_csv(run / "tables/endpoints.csv")
    d = (ep[ep.variant == "plain"].set_index("case_id").mssd_mm /
         ep[ep.variant == "plain"].set_index("case_id").mssd_norm).to_dict()
    rec = w[~w.correct_mssd_ppf & w.correct_mssd_plain].copy()
    # With the strict MSSD criterion the coarse top-1 baseline is correct in
    # only a handful of cases, so the illustrative worsening is chosen by the
    # continuous true-error increase (not by a threshold crossing).
    worsened = w[w.mssd_norm_plain > w.mssd_norm_ppf].copy()
    harmed = worsened.assign(delta=worsened.mssd_norm_plain-worsened.mssd_norm_ppf).sort_values("delta", ascending=False).iloc[0]
    recovered = rec.assign(delta=rec.mssd_norm_ppf-rec.mssd_norm_plain).sort_values("delta", ascending=False).iloc[0]
    chosen = [("True error worsened", harmed, COL["red"]), ("Recovered across threshold", recovered, COL["green"])]
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 6.3), sharex="col")
    for j, (title, row, color) in enumerate(chosen):
        cid = row.name if row.name in tr.case_id.unique() else row["case_id"]
        q = tr[tr.case_id == cid].sort_values("step")
        ax = axes[0, j]
        ax.plot(q.step, q.rms_mm, color=COL["gray"], lw=1.9, marker="o", ms=3.2)
        ax.set_title(f"{title}\n{cid}", fontsize=9.7, color=color)
        ax.set_ylabel("ICP alignment RMS (mm)" if j == 0 else "")
        ax.text(.98, .95, f"PPF MSSD/d: {row.mssd_norm_ppf:.3f}\nfinal MSSD/d: {row.mssd_norm_plain:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
                bbox=dict(boxstyle="round,pad=.28", fc="white", ec="#CBD5E1", lw=.5))
        ax = axes[1, j]
        qq = q.dropna(subset=["mssd_fast_mm"])
        ax.plot(qq.step, qq.mssd_fast_mm / d[cid], color=color, lw=1.9, marker="o", ms=4.5)
        ax.axhline(.1, color=COL["amber"], ls=":", lw=1.0)
        ax.text(.5, .105, "success threshold 0.10", color="#92400E", fontsize=7.7, ha="center", va="bottom")
        ax.set_xlabel("Plain ICP iteration")
        ax.set_ylabel("True MSSD / diameter" if j == 0 else "")
    fig.suptitle("Illustrative trajectories: self-fit falls while truth error can rise", y=1.0, fontsize=13, fontweight="bold")
    fig.text(.5, -.02, "True-error points use 512 model points and coarser symmetry discretisation for trajectory monitoring; headline numbers use the full models_eval. Extremes chosen only for illustration.", ha="center", fontsize=8)
    fig.tight_layout()
    save(fig, out / "fig7_example_trajectories.png")


def fig_metric_dependence(summary: dict, out: Path):
    """Secondary, explicitly exploratory view: strict MSSD vs average ADD-S."""
    labels = ["MSSD/d < 0.10\n(strict primary)", "ADD-S/d < 0.10\n(average, exploratory)"]
    variants = ["ppf", "plain", "trimmed"]
    names = {"ppf": "PPF only", "plain": "PPF + plain ICP", "trimmed": "PPF + trimmed ICP"}
    colors = {"ppf": COL["gray"], "plain": COL["amber"], "trimmed": COL["blue"]}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.05), layout="constrained")
    # Left: percentage below each tolerance, three variants.
    x = np.arange(2)
    width = .24
    for j, v in enumerate(variants):
        vals = [
            summary["plain_vs_ppf"]["left_accuracy_pct"] if v == "ppf" else
            summary["plain_vs_ppf"]["right_accuracy_pct"] if v == "plain" else
            summary["trimmed_vs_ppf"]["right_accuracy_pct"],
            summary["secondary_adds_plain_vs_ppf"]["left_accuracy_pct"] if v == "ppf" else
            summary["secondary_adds_plain_vs_ppf"]["right_accuracy_pct"] if v == "plain" else
            summary["secondary_adds_trimmed_vs_ppf"]["right_accuracy_pct"],
        ]
        bars = axes[0].bar(x + (j - 1) * width, vals, width, color=colors[v], label=names[v])
        for b, val in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width()/2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, labels, fontsize=8.6)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Instances below tolerance (%)")
    axes[0].set_title("A. Same poses, two definitions of success")
    axes[0].legend(loc="upper left", fontsize=7.9)
    # Right: paired recoveries and losses under the secondary average metric.
    h = summary["secondary_adds_plain_vs_ppf"]
    t = summary["secondary_adds_trimmed_vs_ppf"]
    xs = np.arange(2)
    rec = [h["recovered_wrong_to_right"], t["recovered_wrong_to_right"]]
    lost = [-h["lost_right_to_wrong"], -t["lost_right_to_wrong"]]
    axes[1].bar(xs - .18, rec, .34, color=COL["green"], label="Recovered (wrong→right)")
    axes[1].bar(xs + .18, lost, .34, color=COL["red"], label="Lost (right→wrong)")
    for i in range(2):
        axes[1].text(xs[i]-.18, rec[i]+1.5, f"+{rec[i]}", ha="center", va="bottom", fontweight="bold")
        axes[1].text(xs[i]+.18, lost[i]-1.5, f"−{-lost[i]}", ha="center", va="top", color=COL["red"], fontweight="bold")
    axes[1].axhline(0, color="#111827", lw=.8)
    axes[1].set_xticks(xs, ["Plain ICP\nvs PPF only", "Trimmed ICP\nvs PPF only"], fontsize=8.8)
    axes[1].set_ylabel("Paired instance transitions")
    axes[1].set_title("B. Under ADD-S, both refiners recover and lose")
    axes[1].set_ylim(-max(h["lost_right_to_wrong"], t["lost_right_to_wrong"]) * 1.45 - 3,
                     max(rec) * 1.28 + 5)
    axes[1].legend(loc="upper right", fontsize=7.9)
    fig.suptitle("What counts as a correct pose changes which refinement looks best", y=1.055, fontsize=12.5, fontweight="bold")
    save(fig, out / "fig8_metric_dependence.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, ana, out = Path(args.run), Path(args.analysis), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    summary = json.loads((ana / "summary.json").read_text(encoding="utf-8"))
    w = pd.read_csv(ana / "per_case_analysis.csv", index_col="case_id")
    fig_transition(w, summary, out)
    fig_error_scatter(w, out)
    fig_residual_truth(w, summary, out)
    fig_basin(summary, out)
    fig_tolerance(ana, out)
    fig_gate(ana, summary, out)
    fig_examples(run, w, ana, out)
    fig_metric_dependence(summary, out)
    print("figures written", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
