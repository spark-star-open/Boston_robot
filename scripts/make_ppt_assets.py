"""Generate high-DPI charts and 3D hero visual for the PPTX report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pose_3d.tless_io import (  # noqa: E402
    depth_mask_to_pointcloud,
    load_ply_ascii,
    load_scene_annotations,
    voxel_downsample,
)

NAVY = "#1A3B70"
TEAL = "#008B8B"
BLUE = "#3B75C4"
ORANGE = "#E07A2B"
RED = "#C94A4A"
GRAY = "#9AA5B4"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0


def make_hero_3d(out_dir: Path) -> Path:
    """Create a dark-background 3D point cloud alignment hero figure for Slide 1."""
    tless_dir = ROOT / "tless"
    cam, gt, _ = load_scene_annotations(tless_dir, 5)
    fkey = "7"
    sdir = tless_dir / "test_primesense" / "000005"
    depth_raw = cv2.imread(str(sdir / "depth" / f"{int(fkey):06d}.png"), cv2.IMREAD_UNCHANGED)
    cam_K = np.array(cam[fkey]["cam_K"], dtype=np.float64).reshape(3, 3)
    depth_scale = float(cam[fkey]["depth_scale"])

    # Back-project whole scene depth (downsampled)
    full_mask = (depth_raw > 0).astype(np.uint8) * 255
    s_pts, _ = depth_mask_to_pointcloud(depth_raw, full_mask, cam_K, depth_scale, z_min=400, z_max=1100)
    s_pts, _ = voxel_downsample(s_pts, None, 6.0)

    fig = plt.figure(figsize=(6.4, 6.0), dpi=240, facecolor="#0B1324")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0B1324")

    # Scene cloud in cool cyan-gray
    ax.scatter(s_pts[:, 0], s_pts[:, 1], s_pts[:, 2], s=1.2, c="#475569", alpha=0.45)

    colors = ["#22D3EE", "#F59E0B", "#EC4899", "#34D399", "#A78BFA"]
    for idx, g in enumerate(gt[fkey]):
        obj_id = int(g["obj_id"])
        R = np.array(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        t = np.array(g["cam_t_m2c"], dtype=np.float64)
        pts_m, _ = load_ply_ascii(tless_dir / "models_cad" / f"obj_{obj_id:06d}.ply")
        pts_m, _ = voxel_downsample(pts_m, None, 5.0)
        p_cam = pts_m @ R.T + t[None, :]
        ax.scatter(p_cam[:, 0], p_cam[:, 1], p_cam[:, 2], s=3.5, c=colors[idx % len(colors)], alpha=0.92)
        # Draw 6D pose triad
        axis_len = 38.0
        for ax_i, c_ax in enumerate(["#FF4D4D", "#4ADE80", "#60A5FA"]):
            end = t + R[:, ax_i] * axis_len
            ax.plot([t[0], end[0]], [t[1], end[1]], [t[2], end[2]], color=c_ax, linewidth=2.2)

    ax.view_init(elev=-68, azim=-90)
    ax.set_axis_off()
    ax.set_box_aspect([1.2, 1.0, 0.8])
    fig.text(0.04, 0.04, "T-LESS 6D POSE REGISTRATION  |  PPF + Imp2D3D", color="#94A3B8", fontsize=10, fontweight="bold")
    out = out_dir / "hero_3d.png"
    plt.tight_layout(pad=0.1)
    plt.savefig(out, facecolor="#0B1324", dpi=240)
    plt.close(fig)
    return out


def make_base_icp_delta_chart(records: list[dict], out_dir: Path) -> Path:
    """Diverging bar chart: BaseICP ADD(-S) change vs PPF Top-1 across 30 instances."""
    deltas = [r["ppf_base_icp"]["add_mm"] - r["ppf_top1"]["add_mm"] for r in records]
    labels = [f"s{r['scene']}o{r['obj_id']}" for r in records]
    order = np.argsort(deltas)[::-1]  # worst degradation first
    deltas_s = [deltas[i] for i in order]
    labels_s = [labels[i] for i in order]
    colors = [RED if d > 0.8 else (TEAL if d < -0.8 else GRAY) for d in deltas_s]

    degraded = sum(1 for r in records if r["ppf_base_icp"]["add_mm"] > r["ppf_top1"]["add_mm"] + 1.0)
    improved = sum(1 for r in records if r["ppf_base_icp"]["add_mm"] < r["ppf_top1"]["add_mm"] - 1.0)
    unchanged = len(records) - degraded - improved

    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=260)
    y = np.arange(len(deltas_s))
    ax.barh(y, deltas_s, color=colors, height=0.82, edgecolor="none")
    ax.axvline(0, color=NAVY, linewidth=1.3)
    step_lbl = max(1, len(labels_s) // 16)
    ax.set_yticks(y[::step_lbl])
    ax.set_yticklabels(labels_s[::step_lbl], fontsize=8.0, color="#334155")
    ax.invert_yaxis()
    ax.set_xlabel("ADD(-S) Change: BaseICP − PPF Top-1 (mm)   [Left = Improved, Right = Degraded]", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title(f"Baseline ICP Fails to Improve {degraded + unchanged} / {len(records)} Instances ({degraded} Degraded, {unchanged} Stuck)", fontsize=11.0, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend patches
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor=RED, label=f"Degraded ({degraded})"),
            Patch(facecolor=GRAY, label=f"Unchanged ({unchanged})"),
            Patch(facecolor=TEAL, label=f"Improved ({improved})"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=9.5,
    )
    out = out_dir / "chart_base_delta.png"
    plt.tight_layout()
    plt.savefig(out, dpi=260)
    plt.close(fig)
    return out


def make_ablation_chart(summary: dict, out_dir: Path) -> Path:
    """Grouped bar chart comparing all 5 methods on MeanADD, MedADD, MeanTrans, Recall."""
    methods = ["ppf_top1", "ppf_base_icp", "ppf_imp_icp_top1", "ppf_imp_icp_topk", "ppf_imp_icp_2d3d"]
    names = ["PPF\nTop-1", "BaseICP\n(Pt2Pt)", "ImpICP\n(Top-1)", "Imp3D\n(Top-8)", "Imp2D3D\n(Proposed)"]

    mean_add = [summary[m]["mean_add_mm"] for m in methods]
    med_add = [summary[m]["median_add_mm"] for m in methods]
    mean_tr = [summary[m]["mean_trans_mm"] for m in methods]
    rec10 = [summary[m]["recall_0.1d_pct"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.3), dpi=260, gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(names))
    w = 0.25
    b1 = ax1.bar(x - w, mean_add, w, label="Mean ADD(-S)", color=NAVY)
    b2 = ax1.bar(x, med_add, w, label="Median ADD(-S)", color=BLUE)
    b3 = ax1.bar(x + w, mean_tr, w, label="Mean Trans", color=ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Error (mm) — Lower is Better", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("A. Registration Error (mm)", fontsize=11, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 18.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5, loc="upper right")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color="#1E293B")

    bar_colors = [GRAY, ORANGE, BLUE, "#2B6CB0", TEAL]
    br = ax2.bar(x, rec10, 0.55, color=bar_colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.0, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Recall @ 0.1d (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("B. Success Rate (0.1d)", fontsize=11, fontweight="bold", color=NAVY)
    ax2.set_ylim(60, 102)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar in br:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)

    out = out_dir / "chart_ablation.png"
    plt.tight_layout()
    plt.savefig(out, dpi=260)
    plt.close(fig)
    return out


def make_2d3d_fix_chart(records: list[dict], out_dir: Path) -> Path:
    """Chart showing Imp3D vs Imp2D3D on hard cases + Occluded vs High-Vis recall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.1), dpi=260, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Hard cases where 2D+3D fixed 3D-only regressions
    targets = [(1, 1, 25, "s1 obj25"), (1, 1, 29, "s1 obj29"), (3, 163, 18, "s3 obj18"),
               (5, 7, 9, "s5 obj09"), (6, 321, 11, "s6 obj11"), (8, 333, 20, "s8 obj20")]
    lbls, v_3d, v_2d3d = [], [], []
    for s, f, o, lbl in targets:
        match = [r for r in records if r["scene"] == s and r["frame"] == f and r["obj_id"] == o]
        if match:
            lbls.append(lbl)
            v_3d.append(match[0]["ppf_imp_icp_topk"]["add_mm"])
            v_2d3d.append(match[0]["ppf_imp_icp_2d3d"]["add_mm"])

    x = np.arange(len(lbls))
    w = 0.35
    b1 = ax1.bar(x - w / 2, v_3d, w, label="Imp3D (3D-only)", color=ORANGE)
    b2 = ax1.bar(x + w / 2, v_2d3d, w, label="Imp2D3D (Proposed)", color=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=9, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("ADD(-S) Error (mm)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("A. 2D Silhouette + Depth Fixes 3D-Only Regressions", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 16.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    # Panel B: Stratified Recall (High-Vis vs Occluded) dynamically from records
    hi = [r for r in records if r["visib_fract"] >= 0.85]
    occ = [r for r in records if r["visib_fract"] < 0.85]
    def rec_pct(sub, key):
        return 100.0 * sum(1 for r in sub if r[key]["add_mm"] < 0.10 * r["diameter"]) / max(len(sub), 1)
    cats = [f"High Visibility\n(vis >= 0.85, n={len(hi)})", f"Occluded\n(vis < 0.85, n={len(occ)})"]
    ppf_r = [rec_pct(hi, "ppf_top1"), rec_pct(occ, "ppf_top1")]
    base_r = [rec_pct(hi, "ppf_base_icp"), rec_pct(occ, "ppf_base_icp")]
    imp_r = [rec_pct(hi, "ppf_imp_icp_2d3d"), rec_pct(occ, "ppf_imp_icp_2d3d")]
    x2 = np.arange(len(cats))
    w2 = 0.24
    c1 = ax2.bar(x2 - w2, ppf_r, w2, label="PPF", color=GRAY)
    c2 = ax2.bar(x2, base_r, w2, label="BaseICP", color=ORANGE)
    c3 = ax2.bar(x2 + w2, imp_r, w2, label="Imp2D3D", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Recall @ 0.1d (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("B. Stratified Recall by Visibility", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 125)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.5, loc="upper left", ncol=3, frameon=True)
    for bars in [c1, c2, c3]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    out = out_dir / "chart_2d3d_stratified.png"
    plt.tight_layout()
    plt.savefig(out, dpi=260)
    plt.close(fig)
    return out


def make_visible_culling_fig(out_dir: Path) -> Path:
    """Visualize Full CAD Model (backside pull) vs Visible-Surface Culling on T-LESS obj05."""
    tless_dir = ROOT / "tless"
    cam, gt, _ = load_scene_annotations(tless_dir, 2)
    g = [x for x in gt["3"] if int(x["obj_id"]) == 5][0]
    R = np.array(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
    t = np.array(g["cam_t_m2c"], dtype=np.float64)
    pts_m, norms_m = load_ply_ascii(tless_dir / "models_cad" / "obj_000005.ply")
    pts_m, norms_m = voxel_downsample(pts_m, norms_m, 3.5)

    p_cam = pts_m @ R.T + t[None, :]
    n_cam = norms_m @ R.T
    to_cam = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-12)
    vis = np.sum(n_cam * to_cam, axis=1) > 0.05

    fig = plt.figure(figsize=(8.0, 3.8), dpi=240)
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(p_cam[vis, 0], p_cam[vis, 1], p_cam[vis, 2], s=5, c=TEAL, alpha=0.85, label="Front (Visible)")
    ax1.scatter(p_cam[~vis, 0], p_cam[~vis, 1], p_cam[~vis, 2], s=5, c=RED, alpha=0.45, label="Backside (Occluded)")
    ax1.view_init(elev=-20, azim=-60)
    ax1.set_axis_off()
    ax1.set_title("A. Baseline: Full Model (~100% pts)\nBackside points pull pose off-center", fontsize=10, fontweight="bold", color=NAVY)
    ax1.legend(loc="lower center", fontsize=8, ncol=2)

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(p_cam[vis, 0], p_cam[vis, 1], p_cam[vis, 2], s=6, c=TEAL, alpha=0.92, label="Kept Visible Surface")
    ax2.view_init(elev=-20, azim=-60)
    ax2.set_axis_off()
    ax2.set_title(f"B. Ours: Visible-Surface Culling ({vis.mean()*100:.0f}% pts)\nMatches single-view RGB-D geometry", fontsize=10, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower center", fontsize=8)

    out = out_dir / "fig_visible_culling.png"
    plt.tight_layout()
    plt.savefig(out, dpi=240)
    plt.close(fig)
    return out


def make_tukey_schedule_fig(out_dir: Path) -> Path:
    """Plot Tukey biweight IRLS curve vs L2 and 3-stage coarse-to-fine schedule."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6), dpi=240)

    r = np.linspace(0, 2.0, 300)
    w_l2 = np.ones_like(r)
    w_huber = np.where(r <= 1.0, 1.0, 1.0 / r)
    w_tukey = np.where(r < 1.0, (1.0 - r ** 2) ** 2, 0.0)

    ax1.plot(r, w_l2, "--", color=GRAY, linewidth=2.0, label="Baseline L2 (weight = 1)")
    ax1.plot(r, w_huber, "-.", color=BLUE, linewidth=2.0, label="Huber")
    ax1.plot(r, w_tukey, "-", color=TEAL, linewidth=2.8, label="Tukey Biweight (Ours)")
    ax1.axvline(1.0, color=RED, linestyle=":", linewidth=1.4)
    ax1.text(1.04, 0.55, "Outliers\nzeroed out", color=RED, fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Normalized Residual |r| / k", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_ylabel("IRLS Weight", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("A. Robust Kernel Rejects Flying Pixels", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8, loc="upper right")

    stages = ["Stage 1\nCoarse", "Stage 2\nMedium", "Stage 3\nFine"]
    corr_d = [18.0, 8.0, 3.5]
    tukey_d = [12.0, 5.0, 2.5]
    x = np.arange(len(stages))
    w = 0.32
    ax2.bar(x - w / 2, corr_d, w, color=NAVY, label="Max Corr. (% diameter)")
    ax2.bar(x + w / 2, tukey_d, w, color=TEAL, label="Tukey k (% diameter)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=9, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Threshold (% of Diameter)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("B. 3-Stage Coarse-to-Fine Schedule", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8, loc="upper right")
    for i, (c, t) in enumerate(zip(corr_d, tukey_d)):
        ax2.text(i - w / 2, c + 0.5, f"{c:.0f}%", ha="center", fontsize=8, fontweight="bold", color=NAVY)
        ax2.text(i + w / 2, t + 0.5, f"{t:.1f}%", ha="center", fontsize=8, fontweight="bold", color=TEAL)

    out = out_dir / "fig_tukey_schedule.png"
    plt.tight_layout()
    plt.savefig(out, dpi=240)
    plt.close(fig)
    return out


def main() -> int:
    out_dir = ROOT / "results" / "ppt_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "results" / "tless_ppf_icp_eval.json").read_text(encoding="utf-8"))
    make_hero_3d(out_dir)
    make_base_icp_delta_chart(data["records"], out_dir)
    make_ablation_chart(data["summary"], out_dir)
    make_2d3d_fix_chart(data["records"], out_dir)
    make_visible_culling_fig(out_dir)
    make_tukey_schedule_fig(out_dir)
    print("Generated all PPT assets in", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
