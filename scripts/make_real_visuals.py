"""Render real T-LESS photographs and actual case-study overlays for README.

Every panel starts from the original RGB photograph in the official BOP'19 test
archive.  Overlays project the official CAD/eval model under the saved poses
from the formal primary run.  No image is generated or inpainted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppf_icp.geometry import split_homogeneous  # noqa: E402
from ppf_icp.io_tless import Instance, TlessDataset, load_eval_points  # noqa: E402

BG = "#0B1220"
PANEL = "#111827"
TEXT = "#F8FAFC"
MUTED = "#CBD5E1"
GOOD = "#86EFAC"
BAD = "#FCA5A5"
COL = {"GT": "#22C55E", "PPF": "#F59E0B", "普通ICP": "#38BDF8", "截尾ICP": "#E879F9"}
CASE_COL = {"ppf": "PPF", "plain": "普通ICP", "trimmed": "截尾ICP"}


def setup_fonts():
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False


def rgb_path(case):
    return ROOT / "data/tless/test_primesense" / f"{int(case.scene_id):06d}" / "rgb" / f"{int(case.im_id):06d}.png"


def read_rgb(case) -> np.ndarray:
    bgr = cv2.imread(str(rgb_path(case)))
    if bgr is None:
        raise FileNotFoundError(rgb_path(case))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_record(run: Path, case_id: str) -> dict:
    for line in (run / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["instance"]["case_id"] == case_id:
                return r
    raise KeyError(case_id)


def instance_from_record(r: dict) -> Instance:
    d = r["instance"]
    return Instance(int(d["scene_id"]), int(d["im_id"]), int(d["gt_id"]), int(d["obj_id"]), float(d["visib_fract"]))


def project_pose(pts: np.ndarray, T: np.ndarray, K: np.ndarray):
    R, t = split_homogeneous(T)
    cam = pts @ R.T + t
    z = cam[:, 2]
    ok = z > 1.0
    xy = np.column_stack((K[0, 0] * cam[ok, 0] / z[ok] + K[0, 2], K[1, 1] * cam[ok, 1] / z[ok] + K[1, 2]))
    return xy


def draw_mask_contours(ax, mask, *, color="#FDE047", lw=1.2, alpha=1.0):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        cc = c.reshape(-1, 2)
        ax.plot(cc[:, 0], cc[:, 1], color=color, lw=lw, alpha=alpha)


def suptitle(fig, title, subtitle):
    fig.suptitle(title, color=TEXT, fontsize=20, weight="bold", y=0.995)
    fig.text(0.5, 0.895, subtitle, color=MUTED, fontsize=11, ha="center")


def render_case(run: Path, case_id: str, out: Path, headline: str, answer: str):
    r = load_record(run, case_id)
    inst = instance_from_record(r)
    ds = TlessDataset(ROOT / "data/tless")
    rgb = read_rgb(inst)
    mask, _ = ds.mask_and_depth(inst)
    K = np.asarray(ds.cameras(inst.scene_id)[inst.im_id]["cam_K"], dtype=float).reshape(3, 3)
    pts = load_eval_points(ds, inst.obj_id)
    poses = {"GT": ds.gt_pose(inst), "PPF": np.asarray(r["poses"]["ppf"]),
             "普通ICP": np.asarray(r["poses"]["plain"]), "截尾ICP": np.asarray(r["poses"]["trimmed"])}
    metric = {a["variant"]: a for a in r["endpoint_metrics"]}
    fig = plt.figure(figsize=(20.6, 5.35))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(1, 4, left=.012, right=.988, top=.755, bottom=.205, wspace=.025)
    panels = [
        ("① 真实 RGB 照片 + 目标轮廓", None),
        ("② 真值 GT  +  PPF 粗位姿", "PPF"),
        ("③ 真值 GT  +  普通 ICP", "普通ICP"),
        ("④ 真值 GT  +  截尾 ICP", "截尾ICP"),
    ]
    for j, (title, pred) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ax.set_facecolor(BG)
        ax.imshow(rgb, aspect="equal")
        ax.set_xlim(0, rgb.shape[1] - 1); ax.set_ylim(rgb.shape[0] - 1, 0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, color=TEXT, fontsize=15.5, pad=11, weight="bold")
        # Highlight the instance mask faintly in the clean-photo panel.
        if pred is None:
            overlay = rgb.astype(float).copy()
            overlay[mask] = overlay[mask] * .68 + np.array([253, 224, 71]) * .32
            ax.imshow(overlay.astype(np.uint8), aspect="equal")
            ax.set_xlim(0, rgb.shape[1] - 1); ax.set_ylim(rgb.shape[0] - 1, 0)
        draw_mask_contours(ax, mask, lw=1.25)
        if pred:
            for kk in ("GT", pred):
                xy = project_pose(pts, poses[kk], K)
                inside = (xy[:, 0] >= 0) & (xy[:, 0] < rgb.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < rgb.shape[0])
                xy = xy[inside]
                if kk == "GT":
                    ax.scatter(xy[:, 0], xy[:, 1], s=1.05, c="none", edgecolors="#4ADE80",
                               linewidths=.30, alpha=.95, zorder=4)
                else:
                    ax.scatter(xy[:, 0], xy[:, 1], s=1.55, c=COL[pred], alpha=.52,
                               linewidths=0, zorder=5)
            key = {"PPF": "ppf", "普通ICP": "plain", "截尾ICP": "trimmed"}[pred]
            m = metric[key]
            ok = m["mssd_norm"] < .10
            label = f"{'通过' if ok else '未通过'}   MSSD/d = {m['mssd_norm']:.3f}   ({m['mssd_mm']:.1f} mm)"
            ax.text(.5, -.036, label, transform=ax.transAxes, ha="center", va="top",
                    color=GOOD if ok else BAD, fontsize=11.5, weight="bold")
    suptitle(fig, headline, f"真实案例 {case_id}   ·   场景 S{inst.scene_id:02d} / 帧 I{inst.im_id:06d} / 物体 O{inst.obj_id:02d}   ·   标注可见性 {inst.visib_fract:.1%}")
    fig.text(.5, .105, answer, color=TEXT, fontsize=11.4, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=.45", facecolor="#172554", edgecolor="#60A5FA", linewidth=.8))
    fig.text(.5, .027, "黄色轮廓 = 官方可见实例掩膜   ·   绿色空心点 = 真值姿态 CAD 投影   ·   彩色实心点 = 对应方法估计姿态   ·   四幅图使用同一张真实照片与同一完整 CAD 点云", color=MUTED, fontsize=9.6, ha="center")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_gallery(primary_cases: pd.DataFrame, ds: TlessDataset, out: Path):
    choice = [
        (3, 179, 8), (7, 81, 17), (11, 106, 8),
        (14, 181, 23), (17, 200, 7), (20, 234, 2),
    ]
    fig = plt.figure(figsize=(20.8, 12.25))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 3, left=.018, right=.982, top=.885, bottom=.09, hspace=.17, wspace=.035)
    sources = []
    for idx, (sid, iid, oid) in enumerate(choice):
        hit = primary_cases[(primary_cases.scene_id == sid) & (primary_cases.im_id == iid) & (primary_cases.obj_id == oid)]
        if len(hit) != 1:
            raise RuntimeError(f"selected gallery case not uniquely in primary sample: {(sid, iid, oid)}")
        row = hit.iloc[0]
        inst = Instance(sid, iid, int(row.gt_id), oid, float(row.visib_fract))
        rgb = read_rgb(inst)
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        ax.set_facecolor(BG); ax.imshow(rgb, aspect="equal"); ax.set_xlim(0, rgb.shape[1] - 1); ax.set_ylim(rgb.shape[0] - 1, 0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        gts = ds.scene(sid)[iid]
        for gi, g in enumerate(gts):
            m, _ = ds.mask_and_depth(Instance(sid, iid, gi, int(g["obj_id"]), 0.0))
            if gi == inst.gt_id:
                draw_mask_contours(ax, m, color="#FDE047", lw=1.8)
            else:
                draw_mask_contours(ax, m, color="#67E8F9", lw=.75, alpha=.70)
        ax.set_title(f"真实照片 {idx+1:02d}   S{sid:02d} / I{iid:06d} / O{oid:02d}", color=TEXT, fontsize=14, weight="bold", pad=9)
        ax.text(.0, -.035, f"主实验样本  ·  目标可见性 {inst.visib_fract:.1%}", transform=ax.transAxes, color=MUTED, fontsize=9.6, va="top")
        sources.append({"scene_id": sid, "im_id": iid, "highlighted_obj_id": oid, "gt_id": int(row.gt_id), "rgb": str(rgb_path(inst).relative_to(ROOT)).replace("\\", "/"), "rgb_sha256": hashlib.sha256(rgb_path(inst).read_bytes()).hexdigest()})
    fig.suptitle("实验用的真实 T-LESS 测试照片", color=TEXT, fontsize=22, weight="bold", y=.975)
    fig.text(.5, .937, "六张真实 Primesense RGB 图像，全部取自正式主实验 600 个实例所在帧；无生成、无增广、无重绘", color=MUTED, fontsize=12, ha="center")
    fig.text(.5, .028, "黄色轮廓：本图突出显示的主样本实例   ·   青色轮廓：同帧其他官方可见实例   ·   背景、传感器噪声与遮挡都是原始采集状态", color=MUTED, fontsize=10, ha="center")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"type": "real_rgb_gallery", "selection_note": "6 curated real frames, all belonging to the frozen primary sample; chosen for visual variety only, not for outcome-based claims.", "frames": sources}


def render_inputs(run: Path, case_id: str, ds: TlessDataset, out: Path):
    r = load_record(run, case_id)
    inst = instance_from_record(r)
    rgb = read_rgb(inst)
    mask, depth_raw = ds.mask_and_depth(inst)
    cam = ds.cameras(inst.scene_id)[inst.im_id]
    K = np.asarray(cam["cam_K"], dtype=float).reshape(3, 3)
    z = depth_raw.astype(float) * float(cam["depth_scale"])
    xyz, K, info = ds.backproject(inst, mask=mask, depth_raw=depth_raw)
    fig = plt.figure(figsize=(20.6, 5.55))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(1, 4, left=.015, right=.985, top=.77, bottom=.09, wspace=.06)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("① 真实 RGB 图像", color=TEXT, fontsize=15.5, pad=10, weight="bold"); draw_mask_contours(ax, mask, lw=1.25)
    for sp in ax.spines.values(): sp.set_visible(False)

    ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(BG)
    zz = np.where(depth_raw > 0, z, np.nan)
    vmin, vmax = np.nanpercentile(zz, [2, 98])
    im = ax.imshow(zz, cmap="turbo", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("② 真实深度读数（mm）", color=TEXT, fontsize=15.5, pad=10, weight="bold")
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.044, pad=.02); cb.ax.tick_params(colors=TEXT, labelsize=8); cb.outline.set_edgecolor(MUTED)
    cb.set_label("depth / mm", color=TEXT, fontsize=9)

    ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor(BG)
    dark = (rgb.astype(float) * .32).astype(np.uint8)
    blend = dark.astype(float).copy(); blend[mask] = blend[mask] * .28 + np.array([253, 224, 71]) * .72
    ax.imshow(blend.astype(np.uint8)); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("③ 官方可见实例掩膜", color=TEXT, fontsize=15.5, pad=10, weight="bold"); draw_mask_contours(ax, mask, lw=1.0)
    for sp in ax.spines.values(): sp.set_visible(False)

    ax = fig.add_subplot(gs[0, 3], projection="3d"); ax.set_facecolor(BG)
    p = xyz.copy(); p -= p.mean(axis=0)
    order = np.argsort(xyz[:, 2])
    ax.scatter(p[order, 0], p[order, 1], p[order, 2], c=xyz[order, 2], cmap="turbo", s=1.2, alpha=.8, linewidths=0)
    lim = np.ptp(p, axis=0).max() * .56
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=24, azim=-64); ax.set_box_aspect([1, 1, 1]); ax.set_axis_off()
    ax.set_title("④ 由真实深度反投影的观测点云", color=TEXT, fontsize=15.5, pad=10, weight="bold")
    ax.text2D(.5, -.05, f"{len(xyz):,} 个有效像素  ·  颜色 = 深度", transform=ax.transAxes, color=MUTED, ha="center", fontsize=9.4)

    suptitle(fig, "算法实际看到的输入：真实 RGB-D 与官方掩膜", f"真实实例 {case_id}   ·   物体 O{inst.obj_id:02d}   ·   可见性 {inst.visib_fract:.1%}   ·   正深度覆盖率 {info['depth_valid_fraction']:.1%}")
    fig.text(.5, .022, "全部来自 T-LESS 官方 Primesense 真实测试采集；深度未修补，点云仅使用可见掩膜内的有效原始像素。", color=MUTED, fontsize=9.8, ha="center")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"type": "real_rgbd_inputs", "case_id": case_id, "rgb": str(rgb_path(inst).relative_to(ROOT)).replace("\\", "/"), "depth_valid_pixels": int(info["valid_depth_px"]), "mask_pixels": int(info["mask_px"]), "depth_valid_fraction": float(info["depth_valid_fraction"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="artifacts/runs/primary_v1.1")
    ap.add_argument("--out", default="figures/real")
    args = ap.parse_args()
    setup_fonts()
    run, out = ROOT / args.run, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ds = TlessDataset(ROOT / "data/tless")
    primary = pd.read_csv(ROOT / "artifacts/selection/primary_cases.csv")
    sources = []
    sources.append(render_gallery(primary, ds, out / "real_data_gallery.png"))
    sources.append(render_inputs(run, "s000016_i000161_g000007_o000017", ds, out / "real_rgbd_inputs.png"))
    render_case(
        run, "s000004_i000078_g000002_o000026", out / "real_case_recovered.png",
        "真实案例 A｜普通 ICP 把错误的 PPF 粗位姿拉回真值",
        "PPF：62.1 mm（0.571d，未通过） → 普通 ICP：5.8 mm（0.053d，通过）；RMS 22.98 → 10.00 mm。该例截尾 ICP 为 24.3 mm（0.223d），未通过——截尾并非总更好。",
    )
    render_case(
        run, "s000001_i000455_g000002_o000029", out / "real_case_failure_trimmed_fix.png",
        "真实案例 B｜普通 ICP 失败，截尾 ICP 救回同一个粗位姿",
        "PPF：22.5 mm → 普通 ICP：76.3 mm（更近表面但真值更远）；截尾 ICP：7.4 mm 通过。普通 ICP 的全点 RMS 130.61 → 126.94 mm，仍下降，却不代表更接近真实姿态。",
    )
    render_case(
        run, "s000007_i000378_g000000_o000001", out / "real_case_failure_unfixed.png",
        "真实案例 C｜并非每个失败都能被截尾修复",
        "PPF：8.1 mm（0.127d） → 普通 ICP：64.3 mm（1.012d）；截尾 ICP：6.66 mm（0.105d），只比 6.35 mm 阈值多 0.31 mm，仍按预注册规则算未通过。",
    )
    sources += [
        {"type": "real_case_recovered", "case_id": "s000004_i000078_g000002_o000026", "selection_note": "Primary-run recovered case with the largest normalized MSSD improvement; used to explain a successful rescue."},
        {"type": "real_case_failure_trimmed_fix", "case_id": "s000001_i000455_g000002_o000029", "selection_note": "Primary-run case where plain ICP worsens the nearest PPF-near pose and trimmed ICP recovers below threshold; chosen for clear failure/fix mechanism."},
        {"type": "real_case_failure_unfixed", "case_id": "s000007_i000378_g000000_o000001", "selection_note": "Primary-run near-threshold coarse pose damaged by plain ICP; trimmed improves strongly but remains 0.31 mm over threshold. Chosen to show the remaining limitation."},
    ]
    (out / "VISUAL_SOURCES.json").write_text(json.dumps({"note": "All photos are original real T-LESS images. Curated examples are for illustration, not prevalence estimates; aggregate statistics use all 600 primary cases.", "sources": sources}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("real-data visuals written to", out)


if __name__ == "__main__":
    main()
