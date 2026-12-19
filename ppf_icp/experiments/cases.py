"""Replay two historical T-LESS cases without retraining or changing the saved poses.

Run in ppf_icp/ with PYTHONPATH=src. Requires matplotlib, plotly and a CJK font.
The archived screen uses the entire CAD mesh and a stride-4 GT-masked scene.
All MSSD and fitness values below come from that archive. The verification
scores are computed afresh, with no access to GT poses at scoring time.
"""

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from plotly.offline import get_plotlyjs

from ppf_icp.dataset import BOPDataset
from ppf_icp.geometry import depth_to_points, transform_points
from ppf_icp.verification import Verifier, project_depth

ARCHIVE = Path("results/obj2_cad_icp_screen/scene1_coarser_ppf.json")
FEATURES = ("geometry", "iou", "depth_consistency", "coverage")
DARK, MUTED, TEAL, ORANGE = "#122b42", "#435d72", "#007873", "#bb4819"
OBS, CAD = "#00ebe1", "#ff9843"
RESIDUAL = LinearSegmentedColormap.from_list("depth", ["#1957a4", "#f9f9f6", "#c94029"])
CASES = {
    1: [("2-icp", "候选 2  /  ICP"), ("3-icp", "候选 3  /  ICP")],
    418: [("1-ppf", "候选 1  /  PPF"), ("1-icp", "候选 1  /  ICP")],
}


def replay(dataset, history, frame, model, weights):
    image_id, index = frame["image_id"], frame["mask_index"]
    source = dataset.root / "test_primesense/000001"
    mask = cv2.imread(str(source / f"mask_visib/{image_id:06d}_{index:06d}.png"), 0)
    rgb = cv2.imread(str(source / f"rgb/{image_id:06d}.png"))
    raw = dataset.load_frame(1, image_id)
    if mask is None or rgb is None or mask.shape != raw.depth.shape:
        raise ValueError(f"Missing or inconsistent image data in frame {image_id}")
    mask = mask > 0
    depth = raw.depth.astype(float) * raw.depth_scale
    points = depth_to_points(np.where(mask, depth, 0), raw.K, stride=history["stride"])
    truth = np.array(frame["ground_truth_pose_model_to_camera_mm"])
    if (
        len(points) != frame["scene_point_count"]
        or raw.ground_truth[index].obj_id != 2
        or not np.allclose(truth, raw.ground_truth[index].pose)
    ):
        raise ValueError(f"Data do not match the archived run at frame {image_id}")
    verifier = Verifier(model, points, depth, mask, raw.K, history["model_diameter_mm"])
    entries = {}
    for candidate in frame["candidates"]:
        for step in ("ppf", "icp"):
            rank = candidate["ppf_rank"]
            pose = np.array(candidate[f"{step}_pose_model_to_camera_mm"])
            entries[f"{rank}-{step}"] = (
                pose,
                candidate[f"{step}_fit"]["fitness"],
                candidate[f"{step}_truth_error"]["mssd_mm"],
            )
    entries["gt"] = (truth, frame["ground_truth_fit"]["fitness"], 0.0)
    poses, rows = {}, {}
    for key, (pose, fitness, error) in entries.items():
        features = np.array(verifier.features(pose))
        if not np.all((features >= 0) & (features <= 1)):
            raise ValueError(f"Invalid normalized score for {key}")
        poses[key] = pose
        rows[key] = dict(
            scene=1,
            frame=image_id,
            object_id=2,
            pose=key,
            fitness=fitness,
            mssd_mm=error,
            **dict(zip(FEATURES, features)),
            score=float(weights @ features),
        )
    refined = [key for key in rows if key.endswith("-icp")]
    summary = {
        "archived_selection": f"{frame['cli_selected_ppf_rank']}-icp",
        "joint_after_only": max(refined, key=lambda key: rows[key]["score"]),
        "joint_with_rollback": max(
            (k for k in rows if k != "gt"), key=lambda k: rows[k]["score"]
        ),
        "scene_points": len(points),
        "visibility": frame["visibility_fraction"],
    }
    return {
        "image_id": image_id,
        "mask": mask,
        "depth": depth,
        "K": raw.K,
        "scene": points,
        "threshold": history["model_diameter_mm"] / 10,
        "rgb": rgb[:, :, ::-1],
        "poses": poses,
        "rows": rows,
        "summary": summary,
    }


def all_frames(dataset, history, model, weights, out):
    """Post-hoc exploratory replay, including no-candidate frames in recall."""
    threshold = history["model_diameter_mm"] / 10
    frames, scored = [], []
    for fr in history["frames"]:
        info = {"image_id": fr["image_id"], "status": fr["status"]}
        frames.append(info)
        if not fr["candidates"]:
            continue
        case = replay(dataset, history, fr, model, weights)
        rows = case["rows"]
        scored.extend(rows.values())
        refined = [k for k in rows if k.endswith("-icp")]
        raw = [k for k in rows if k.endswith("-ppf")]
        choices = {
            k: case["summary"][k]
            for k in ("archived_selection", "joint_after_only", "joint_with_rollback")
        }
        choices.update(ppf_top1="1-ppf", icp_top1="1-icp")
        for step, keys in (("ppf", raw), ("icp", refined), ("both", raw + refined)):
            choices["oracle_" + step] = min(keys, key=lambda key: rows[key]["mssd_mm"])
        info["choices"] = choices
        info["mssd_mm"] = {
            method: rows[key]["mssd_mm"] for method, key in choices.items()
        }
        info["selected_fitness_gt_exceeded"] = (
            rows[choices["archived_selection"]]["fitness"] > rows["gt"]["fitness"]
        )
    valid = [f for f in frames if "choices" in f]
    errors = {
        k: np.array([f["mssd_mm"][k] for f in valid]) for k in valid[0]["choices"]
    }
    was_ppf = np.array(
        [f["choices"]["joint_with_rollback"].endswith("-ppf") for f in valid]
    )
    delta = errors["joint_with_rollback"] - errors["joint_after_only"]
    summary = {
        "scope": "Post-hoc historical sample, scene 1, obj 2, GT masks. No fitting on this sample.",
        "source": str(ARCHIVE),
        "weights": dict(zip(FEATURES, weights)),
        "n_total": len(frames),
        "n_scored": len(valid),
        "n_no_icp_inliers_included": sum(
            f["status"] == "no_icp_inliers" for f in valid
        ),
        "n_selected_fitness_beats_gt": sum(
            f["selected_fitness_gt_exceeded"] for f in valid
        ),
        "mssd_threshold_mm_strict": threshold,
        "n_rollback": int(was_ppf.sum()),
        "rollback_vs_joint_after_only": {
            "better": int((was_ppf & (delta < -1e-6)).sum()),
            "worse": int((was_ppf & (delta > 1e-6)).sum()),
            "unchanged": int((was_ppf & (np.abs(delta) <= 1e-6)).sum()),
        },
        "methods": {
            method: {
                "median_mssd_mm_scored": float(np.median(values)),
                "mean_mssd_mm_scored": float(values.mean()),
                "n_pass": int((values < threshold).sum()),
                "recall_total": float((values < threshold).sum() / len(frames)),
                "mean_regret_vs_oracle_both_mm_scored": float(
                    (values - errors["oracle_both"]).mean()
                ),
            }
            for method, values in errors.items()
        },
    }
    print(json.dumps(summary, indent=2))
    (out / "historical_replay.json").write_text(
        json.dumps({"summary": summary, "frames": frames}, indent=2, allow_nan=False)
        + "\n"
    )
    write_csv(out / "historical_scores.csv", scored)
    return summary


def historical_table(summary):
    rows = []
    for method, label in (
        ("archived_selection", "原方法按 Fitness 选择"),
        ("joint_after_only", "联合评分，只比较 ICP 后"),
        ("joint_with_rollback", "联合评分并允许回退"),
        ("oracle_both", "使用真实位姿挑选，仅供参考"),
    ):
        scores = summary["methods"][method]
        rows.append(
            f"<tr><td>{label}</td><td>{scores['n_pass']} / {summary['n_total']}</td>"
            f"<td>{scores['median_mssd_mm_scored']:.2f}</td>"
            f"<td>{scores['mean_mssd_mm_scored']:.2f}</td></tr>"
        )
    n = summary["rollback_vs_joint_after_only"]
    return (
        f"<h2>先看全部 {summary['n_total']} 帧</h2>"
        f"<p>达标阈值为 MSSD 小于 {summary['mssd_threshold_mm_strict']:.5f} mm，即物体直径的 10%。"
        f"没有候选的帧按未达标处理。误差分布仅统计有候选的 {summary['n_scored']} 帧。</p>"
        "<section><table><thead><tr><th>方法</th><th>达标数</th><th>中位数 (mm)</th>"
        "<th>均值 (mm)</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></section>"
        f"<p>相较只在 ICP 结果中选择，联合评分有 {summary['n_rollback']} 次改选初始位姿。"
        f"其中 {n['better']} 次误差减小，{n['worse']} 次增大，{n['unchanged']} 次持平。"
        "下方两帧是为排查问题选取的案例，不能代表独立测试集的表现。</p>"
    )


def write_csv(path, values):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def cloud_plot(ax, scene, candidate, limits):
    # Oblique orthographic projection, same camera and scale for all three poses.
    for pts, color, size, alpha in [
        (candidate, ORANGE, 1.4, 0.34),
        (scene, TEAL, 9, 0.99),
    ]:
        ax.scatter(*pts.T, c=color, s=size, alpha=alpha, linewidths=0)
    ax.set(xlim=limits[0], ylim=limits[1, ::-1], aspect="equal")
    x, y = limits[:, 0] + [0.04, 0.91] * np.ptp(limits, axis=1)
    ax.plot([x, x + 20], [y, y], color=DARK, lw=1.6)
    ax.text(x + 23, y, "20 mm", color=MUTED, fontsize=10, va="center")
    ax.axis("off")


def panel(case, model, weights, out):
    i, rows = case["image_id"], case["rows"]
    selected = CASES[i] + [("gt", "参考  /  真实位姿")]
    mask, depth, scene = case["mask"], case["depth"], case["scene"]
    predictions = {
        k: project_depth(model, case["poses"][k], case["K"], depth.shape)
        for k, _ in selected
    }
    yy, xx = np.where(
        np.logical_or.reduce([mask] + [p > 0 for p in predictions.values()])
    )
    x0, y0 = int((xx.min() + xx.max()) / 2), int((yy.min() + yy.max()) / 2)
    h = int(max(np.ptp(yy) / 2, np.ptp(xx) / 2.4)) + 10
    w = round(h * 1.2)
    crop = np.s_[y0 - h : y0 + h, x0 - w : x0 + w]
    view = np.array([[0.6, 0, 0.8], [-0.24, np.sqrt(0.91), 0.18]]).T
    scene_xy = scene @ view
    subsample = np.random.default_rng(2026).choice(model, size=4000, replace=False)
    clouds = {
        k: transform_points(subsample, case["poses"][k]) @ view for k, _ in selected
    }
    xy = np.vstack([scene_xy, *clouds.values()])
    limits = np.c_[xy.min(axis=0) - 5, xy.max(axis=0) + 5]
    limits[1, 1] += 11
    fig = Figure(figsize=(17, 10.6), facecolor="white")

    def write(x, y, s, size: float = 13, color=DARK, **kwargs):
        fig.text(x, y, s, fontsize=size, va="center", color=color, **kwargs)

    def rule(y):
        fig.add_artist(
            Line2D(
                [0.03, 0.97], [y, y], transform=fig.transFigure, color="#ccdae1", lw=0.8
            )
        )

    write(
        0.03,
        0.965,
        f"T-LESS    /    场景 01    /    物体 02    /    第 {i} 帧",
        13,
        TEAL,
    )
    write(
        0.97,
        0.965,
        f"可见率 {case['summary']['visibility']:.1%}     掩码内采样点 {len(scene)}",
        12,
        MUTED,
        ha="right",
    )
    left, right = (rows[k] for k, _ in selected[:2])
    headline = "Fitness 选中了候选 2，候选 3 的位姿误差却更小"
    if i == 418:
        headline = f"ICP 让候选 1 的位姿误差从 {left['mssd_mm']:.2f} mm 升至 {right['mssd_mm']:.2f} mm"
    write(0.03, 0.913, headline, 26, weight="bold")
    for x, title, legend in [
        (0.118, "位姿与误差", "MSSD 越小越好"),
        (0.30, "二维轮廓", "青色为掩码，橙色为模型"),
        (0.49, "深度残差", "预测深度减观测深度"),
        (0.695, "三维点云", "绿色为观测，橙色为模型"),
        (0.895, "联合评分", "分数越高越好"),
    ]:
        write(x, 0.848, title, 15, ha="center", weight="bold")
        write(x, 0.821, legend, 11.5, MUTED, ha="center")
    cutoff = 15
    for j, (key, label) in enumerate(selected):
        cy = 0.685 - 0.22 * j
        rule(cy + 0.11)
        row, pred = rows[key], predictions[key]
        write(0.035, cy + 0.061, label, 15, weight="bold")
        write(
            0.035,
            cy + 0.007,
            f"{row['mssd_mm']:.2f} mm",
            21,
            TEAL if row["mssd_mm"] < case["threshold"] else ORANGE,
        )
        write(0.035, cy - 0.046, f"Fitness  {row['fitness']:.2%}", 13, MUTED)
        rgb = fig.add_axes((0.215, cy - 0.096, 0.17, 0.192))
        rgb.imshow(case["rgb"][crop])
        for binary, color, ls in [(mask, OBS, "-"), (pred > 0, CAD, "--")]:
            rgb.contour(
                binary[crop], [0.5], colors=[color], linestyles=ls, linewidths=1.85
            )
        rgb.axis("off")
        heat = fig.add_axes((0.405, cy - 0.096, 0.17, 0.192))
        valid = (mask & (pred > 0) & (depth > 0))[crop]
        residuals = np.ma.masked_where(~valid, (pred - depth)[crop])
        heat.imshow(np.zeros((*valid.shape, 3)) + [0.925, 0.945, 0.955])
        im = heat.imshow(residuals, cmap=RESIDUAL, vmin=-cutoff, vmax=cutoff)
        heat.contour(mask[crop], [0.5], colors=[MUTED], linewidths=0.65)
        heat.axis("off")
        cloud_plot(
            fig.add_axes((0.59, cy - 0.1, 0.21, 0.20)), scene_xy, clouds[key], limits
        )
        write(0.817, cy + 0.069, f"{row['score']:.3f}", 20, weight="bold")
        bars = fig.add_axes((0.868, cy - 0.091, 0.066, 0.128))
        values = [row[f] for f in FEATURES]
        bars.barh(range(4), np.ones(4), color="#e7eef2", height=0.39)
        bars.barh(range(4), values, color=TEAL, height=0.39)
        for n, (metric, val) in enumerate(
            zip(["几何", "轮廓", "深度", "覆盖"], values)
        ):
            bars.text(
                -0.12, n, metric, color=MUTED, va="center", ha="right", fontsize=11
            )
            bars.text(1.09, n, f"{val:.2f}", color=DARK, va="center", fontsize=11)
        bars.set(xlim=(0, 1), ylim=(3.5, -0.5))
        bars.axis("off")

    rule(0.135)
    bar = fig.add_axes((0.034, 0.086, 0.195, 0.016))
    fig.colorbar(
        im, cax=bar, orientation="horizontal", ticks=[-15, 0, 15], extend="both"
    )
    bar.tick_params(colors=DARK, labelsize=10, length=3)
    bar.set_xlabel("深度残差 (mm)", color=MUTED, fontsize=11)
    write(
        0.267,
        0.097,
        "残差只显示掩码内模型与观测均有深度的区域。灰色无可比深度，蓝色偏近，红色偏远。",
        12,
        MUTED,
    )
    desc = "、".join(f"{v:.1%}" for v in weights)
    write(
        0.267,
        0.057,
        f"四项权重依次为 {desc}。绿色误差低于直径的 10%。真实位姿仅用于评估。",
        12,
        MUTED,
    )
    fig.savefig(out, dpi=145)


def interactive(case, model):
    image_id = case["image_id"]
    pose_ids = list(case["poses"])
    sample = np.random.default_rng(2026).choice(model, size=3500, replace=False)
    points = [case["scene"]] + [
        transform_points(sample, case["poses"][k]) for k in pose_ids
    ]
    traces, buttons = [], []
    for index, cloud in enumerate(points):
        name = pose_ids[index - 1] if index else "观测"
        x, y, z = cloud.T.round(2).tolist()
        traces.append(
            {
                "type": "scatter3d",
                "mode": "markers",
                "x": x,
                "y": y,
                "z": z,
                "name": name,
                "marker": {
                    "size": 1.65 if index else 3.5,
                    "color": ORANGE if index else TEAL,
                    "opacity": 0.38 if index else 1,
                },
                "hoverinfo": "skip",
                "visible": index in (0, 1 + pose_ids.index(CASES[image_id][0][0])),
            }
        )
        if index:
            visible = [idx in (0, index) for idx in range(len(points))]
            buttons.append(
                {"label": name, "method": "restyle", "args": [{"visible": visible}]}
            )
    layout = {
        "scene": dict(
            aspectmode="data",
            uirevision="comparison",
            **{
                f"{axis}axis": {
                    "title": {"text": f"{axis.upper()} (mm)"},
                    "autorange": True,
                }
                for axis in "xyz"
            },
        ),
        "margin": {"l": 0, "r": 0, "b": 0, "t": 68},
        "legend": {"orientation": "h", "x": 0.72, "y": 1.10},
        "updatemenus": [
            {
                "buttons": buttons,
                "active": pose_ids.index(CASES[image_id][0][0]),
                "x": 0,
                "y": 1.1,
                "xanchor": "left",
                "yanchor": "middle",
            }
        ],
    }
    return (
        f'<div class="cloud" id="f{image_id}"></div><script>'
        f'Plotly.newPlot("f{image_id}",{json.dumps(traces)},{json.dumps(layout)},'
        "{responsive:true,displaylogo:false});</script>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tless"))
    parser.add_argument("--out", type=Path, default=Path("results/reliability/cases"))
    parser.add_argument("--weights", nargs=4, type=float, default=[0.25] * 4)
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Also replay all archived observations and report pooled diagnostic metrics.",
    )
    args = parser.parse_args()
    weights = np.asarray(args.weights, float)
    if not np.isfinite(weights).all() or min(weights) < 0 or not weights.sum() > 0:
        parser.error("Weights must be finite and non-negative, with nonzero total.")
    weights /= weights.sum()
    available = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next(
        (
            name
            for name in [
                "PingFang SC",
                "Heiti SC",
                "Heiti TC",
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "Arial Unicode MS",
            ]
            if name in available
        ),
        None,
    )
    if not chinese:
        parser.error("Install a CJK font before generating figures.")
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", chinese]
    dataset = BOPDataset(args.data, "cad")
    model = dataset.load_model(2)
    history = json.loads(ARCHIVE.read_text())
    records = {fr["image_id"]: fr for fr in history["frames"]}
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = {
        "source": str(ARCHIVE),
        "weights": dict(zip(FEATURES, weights)),
        "gt_visible_mask": True,
        "scene_stride": history["stride"],
        "frames": {},
    }
    page = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ICP 候选可靠性</title>
<style>body{font:16px/1.6 system-ui;color:#122b42;max-width:1200px;margin:auto;padding:2vw}
img{width:100%} .cloud{height:480px} table{border-collapse:collapse;width:100%;
font-variant-numeric:tabular-nums} td,th{padding:6px;text-align:right;border-bottom:1px solid #ccdae1}
th{color:#007873} section{overflow:auto} h2{margin-top:50px} p{color:#435d72}</style>
<script>"""
        + get_plotlyjs()
        + """</script><body><h1>ICP 何时值得信任？</h1>
<p>复查场景 1 中物体 2 的两个历史案例。10 个位姿来自 5 个候选在 ICP 前后的配对结果。
可见掩码使用数据集标注。打分不读取真实位姿。历史 Fitness 和 MSSD 沿用归档值，联合评分重新计算。</p>"""
    ]
    all_rows = []
    for i in CASES:
        case = replay(dataset, history, records[i], model, weights)
        summary, rows = case["summary"], case["rows"]
        metadata["frames"][str(i)] = summary
        print(i, summary)
        png = args.out / f"frame_{i:06d}.png"
        panel(case, model, weights, png)
        src = base64.b64encode(png.read_bytes()).decode()
        page.append(
            f'<img alt="第 {i} 帧的三种位姿比较" src="data:image/png;base64,{src}">'
        )
        page.append(f"<h2>第 {i} 帧的全部候选</h2>")
        page.append(
            "<p>从下拉框切换位姿，拖动点云旋转视角，滚轮缩放。绿色为观测，橙色为 CAD 模型采样点。"
            "编号表示 PPF 投票名次，ppf 为初始位姿，icp 为精配准结果，gt 为真实位姿。</p>"
        )
        page.append(interactive(case, model))
        page.append(
            "<section><table><thead><tr><th>位姿</th><th>Fitness</th><th>MSSD (mm)</th>"
            "<th>几何</th><th>轮廓</th><th>深度</th><th>覆盖</th><th>联合评分</th></tr></thead><tbody>"
        )
        for key, row in rows.items():
            all_rows.append(row)
            page.append(
                f"<tr><td>{key}</td><td>{row['fitness']:.2%}</td><td>{row['mssd_mm']:.2f}</td>"
                + "".join(f"<td>{row[k]:.3f}</td>" for k in (*FEATURES, "score"))
                + "</tr>"
            )
        page.append("</tbody></table></section><p>")
        for label, field in [
            ("原方法", "archived_selection"),
            ("只比较 ICP 后", "joint_after_only"),
            ("允许回退", "joint_with_rollback"),
        ]:
            key = summary[field]
            page.append(f"{label}选中 {key}，MSSD 为 {rows[key]['mssd_mm']:.2f} mm。")
        page.append("</p><hr>")
    if args.all_frames:
        page.insert(
            1, historical_table(all_frames(dataset, history, model, weights, args.out))
        )
    (args.out / "index.html").write_text(
        "".join(page) + "</body></html>", encoding="utf-8"
    )
    (args.out / "decisions.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    write_csv(args.out / "scores.csv", all_rows)


if __name__ == "__main__":
    main()
