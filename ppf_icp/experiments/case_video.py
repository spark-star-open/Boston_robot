"""Generate a silent 22-second H.264 demo from the unmodified historical poses.

Run cases.py --all-frames first with its default equal weights. The first
two chapters compare the original choices with score-based verification
and rollback. The final chapter puts both examples in their full sample.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from cases import ARCHIVE, DARK, MUTED, ORANGE, TEAL, replay
from PIL import Image, ImageDraw, ImageFont

from ppf_icp.dataset import BOPDataset
from ppf_icp.geometry import transform_points
from ppf_icp.verification import project_depth

SIZE, FPS = (1600, 900), 24
SCENES = {
    1: ("候选 2 的 Fitness 更高，候选 3 的深度更吻合", "联合评分选中候选 3"),
    418: ("候选 1 经 ICP 优化后偏离了观测点云", "回退到候选 1 的初始位姿"),
}


def page(font, tag, headline):
    screen = Image.new("RGB", SIZE, "white")
    canvas = ImageDraw.Draw(screen)

    def label(x, y, s, size, color=DARK, anchor="lm"):
        canvas.text(
            (x, y),
            s,
            font=ImageFont.truetype(
                str(font), size, index=1 if "STHeiti" in font.name else 0
            ),
            fill=color,
            anchor=anchor,
        )

    label(58, 55, f"T-LESS    /    场景 01    /    物体 02    /    {tag}", 29, TEAL)
    label(1540, 55, "历史样本回放     ·     真值可见掩码", 25, MUTED, "rm")
    label(58, 132, headline, 51)
    canvas.line((58, 194, 1542, 194), fill="#c1d1dc", width=2)
    return screen, label


def overlay(image, mask, pred, crop):
    size = (344, 344)
    image = cv2.resize(image[crop], size, interpolation=cv2.INTER_CUBIC)
    for binary, color in [(mask, (0, 250, 232)), (pred > 0, (255, 150, 50))]:
        arr = cv2.resize(
            binary[crop].astype("uint8"), size, interpolation=cv2.INTER_NEAREST
        )
        contours, _ = cv2.findContours(arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, thickness=3, lineType=cv2.LINE_AA)
    return Image.fromarray(image)


def chapter(case, model, font):
    idx, summary = case["image_id"], case["summary"]
    keys = [summary["archived_selection"], summary["joint_with_rollback"]]
    expected = ["2-icp", "3-icp"] if idx == 1 else ["1-icp", "1-ppf"]
    if keys != expected:
        raise ValueError("Replay no longer matches the reported findings")
    headline, right = SCENES[idx]
    screen, label = page(font, f"第 {idx} 帧", headline)
    mask = case["mask"]
    preds = [
        project_depth(model, case["poses"][k], case["K"], mask.shape) for k in keys
    ]
    yy, xx = np.where(mask | (preds[0] > 0) | (preds[1] > 0))
    cx, cy = (xx.min() + xx.max()) // 2, (yy.min() + yy.max()) // 2
    h = int(max(np.ptp(xx), np.ptp(yy)) / 2) + 11
    crop = np.s_[cy - h : cy + h, cx - h : cx + h]
    for j, (key, pred) in enumerate(zip(keys, preds)):
        x = [58, 835][j]
        row = case["rows"][key]
        title = f"原方法选中候选 {key[0]} 的 ICP 结果" if j == 0 else right
        label(x, 242, title, 34)
        screen.paste(overlay(case["rgb"], mask, pred, crop), (x, 292))
        for dx, name, metric in [
            (0, "MSSD 误差", f"{row['mssd_mm']:.2f} mm"),
            (295, "Fitness", f"{row['fitness']:.2%}"),
            (530, "联合评分", f"{row['score']:.3f}"),
        ]:
            label(x + dx, 689, name, 27, MUTED)
            label(x + dx, 746, metric, 42, [ORANGE, TEAL][j] if dx == 0 else DARK)
    label(
        58,
        841,
        "青色为实测轮廓和点云，橙色为 CAD 模型。两侧同步旋转视角，位姿保持不变。",
        27,
        MUTED,
    )
    samples = np.random.default_rng(2026).choice(model, size=3600, replace=False)
    clouds = [transform_points(samples, case["poses"][key]) for key in keys]
    scene = case["scene"]
    combined = np.vstack([*clouds, scene])
    center = (combined.max(axis=0) + combined.min(axis=0)) / 2
    scale = 162 / np.max(np.linalg.norm(combined - center, axis=1))
    base = cv2.cvtColor(np.array(screen), cv2.COLOR_RGB2BGR)
    for f in range(FPS * 8):
        # Orthographic side views, one revolution. Center and scale stay fixed.
        theta = np.pi / 3 + f / (FPS * 8) * 2 * np.pi
        cs, sn = np.cos(theta), np.sin(theta)
        rotation = np.array([[cs, 0, sn], [-sn * 0.3, np.sqrt(0.91), cs * 0.3]]).T
        pixels = base.copy()
        for x, cloud in zip([590, 1367], clouds):
            for points, color, radius in [
                (cloud, (118, 168, 227), 1),
                (scene, (111, 116, 0), 3),
            ]:
                coords = (
                    ((points - center) @ rotation * scale + [x, 462])
                    .round()
                    .astype(np.int32)
                )
                for coord in coords:
                    cv2.circle(pixels, coord, radius, color, -1, cv2.LINE_AA)
        yield pixels


def overview(summary, font):
    if summary["n_total"] != 50 or summary["n_scored"] != 49:
        raise ValueError("Expected the same historical 50 frames")
    screen, label = page(
        font, "全部 50 帧", "联合评分加回退使达标数从 0 升至 2，误差中位数也升高"
    )
    label(
        58, 250, "MSSD 小于物体直径的 10% 才算达标。本例阈值约为 6.62 mm。", 32, MUTED
    )
    label(58, 358, "候选选择方法", 28, MUTED)
    label(760, 358, "达标帧数（共 50 帧）", 28, MUTED)
    label(1150, 358, "误差中位数（49 帧）", 28, MUTED)
    for j, (method, title) in enumerate(
        [
            ("archived_selection", "原方法按 Fitness 选择"),
            ("joint_after_only", "只对 ICP 后的位姿联合评分"),
            ("joint_with_rollback", "联合评分并允许回退"),
            ("oracle_both", "用真值挑选最佳候选，仅供参考"),
        ]
    ):
        data = summary["methods"][method]
        y = 438 + j * 86
        color = (DARK, DARK, TEAL, MUTED)[j]
        label(58, y, title, 36, color)
        label(760, y, f"{data['n_pass']} / 50", 36, color)
        label(1150, y, f"{data['median_mssd_mm_scored']:.2f} mm", 36, color)
    label(
        58,
        809,
        "没有生成候选的 1 帧计入未达标。误差中位数仅统计有候选的 49 帧。",
        26,
        MUTED,
    )
    label(
        58,
        854,
        "几何、轮廓、深度、覆盖各占 25%。本次回放用于诊断，泛化能力另需独立验证。",
        26,
        MUTED,
    )
    return cv2.cvtColor(np.array(screen), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tless"))
    parser.add_argument(
        "--folder", type=Path, default=Path("results/reliability/cases")
    )
    parser.add_argument(
        "--font", type=Path, default=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    )
    args = parser.parse_args()
    history = json.loads(ARCHIVE.read_text())
    summary = json.loads((args.folder / "historical_replay.json").read_text())[
        "summary"
    ]
    if set(summary["weights"].values()) != {0.25}:
        raise ValueError("Run cases.py --all-frames with equal weights first.")
    dataset = BOPDataset(args.data, "cad")
    model = dataset.load_model(2)
    target = args.folder / "icp_replay.mp4"
    temporary = target.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter.fourcc("a", "v", "c", "1"), FPS, SIZE
    )
    if not writer.isOpened():
        raise RuntimeError("The selected OpenCV backend cannot write H.264")
    try:
        for idx in SCENES:
            record = next(fr for fr in history["frames"] if fr["image_id"] == idx)
            case = replay(dataset, history, record, model, np.full(4, 0.25))
            for image in chapter(case, model, args.font):
                writer.write(image)
        final = overview(summary, args.font)
        for _ in range(FPS * 6):
            writer.write(final)
    finally:
        writer.release()
    check = cv2.VideoCapture(str(temporary))
    count = 0
    while check.grab():
        count += 1
    check.release()
    if count != FPS * 22:
        raise RuntimeError(f"Expected {FPS * 22} frames, got {count}.")
    temporary.replace(target)
    print(target)


if __name__ == "__main__":
    main()
