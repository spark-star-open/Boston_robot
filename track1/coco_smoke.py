"""Check category scoring on the four annotated COCO8-Seg validation images."""

import argparse
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from .cli import main as run_track1
from .evaluation import evaluate, read_report
from .outputs import save_outputs


def _class_names():
    from ultralytics.utils import ROOT, YAML

    return YAML.load(ROOT / "cfg/datasets/coco8-seg.yaml")["names"]


def _export_truth(image_path, label_path, output_dir, names):
    image = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {image_path}")
    height, width = image.shape[:2]
    size = np.array([width, height])
    objects = []
    masks = []
    for line_nr, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        class_id, *coordinates = line.split()
        if len(coordinates) < 6 or len(coordinates) % 2:
            raise ValueError(
                f"{label_path}:{line_nr} requires at least three x/y pairs"
            )
        try:
            category = names[int(class_id)]
        except (ValueError, KeyError) as error:
            raise ValueError(
                f"{label_path}:{line_nr} has an unknown class ID"
            ) from error
        normalized = np.array(coordinates, dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(normalized).all() or np.any(
            (normalized < 0) | (normalized > 1)
        ):
            raise ValueError(f"{label_path}:{line_nr} has coordinates outside [0, 1]")
        polygon = np.clip(np.rint(normalized * size), 0, size - 1).astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv.fillPoly(mask, [polygon], 255)
        mask_path = output_dir / f"truth-{line_nr:03d}.png"
        masks.append((mask_path, mask))
        objects.append(
            {
                "id": line_nr,
                "mask_path": mask_path.name,
                "category": category,
            }
        )
    manifest = output_dir / "truth.json"
    save_outputs(
        masks,
        manifest,
        {
            "image": {
                "path": os.path.relpath(image_path, output_dir),
                "width": width,
                "height": height,
            },
            "objects": objects,
        },
    )
    return manifest


def run(dataset, out, model):
    images = sorted((dataset / "images/val").glob("*.jpg"))
    if not images:
        raise ValueError(f"no COCO8-Seg JPEGs found in {dataset / 'images/val'}")
    names = _class_names()
    reports = {}
    for image in images:
        scene = out / image.stem
        scene.mkdir(parents=True, exist_ok=True)
        truth = _export_truth(
            image, dataset / "labels/val" / f"{image.stem}.txt", scene, names
        )
        pred = scene / "predictions.json"
        run_track1(
            [
                str(image),
                "--mode",
                "yolo",
                "--model",
                model,
                "--device",
                "cpu",
                "--min-area",
                "1",
                "--output",
                str(scene / "overlay.png"),
                "--json-output",
                str(pred),
                "--instances-dir",
                str(scene / "instances"),
            ]
        )
        expected_shape, expected = read_report(truth, derive_pose=True)
        actual_shape, actual = read_report(pred)
        if expected_shape != actual_shape:
            raise ValueError(
                f"{image}: prediction and annotation use different image shapes"
            )
        reports[image.stem] = evaluate(expected, actual)
        save_outputs([], scene / "metrics.json", reports[image.stem])
    save_outputs([], out / "metrics.json", reports)
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, help="extracted COCO8-Seg dataset directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/track1_v2/coco/scoring")
    )
    parser.add_argument("--model", default="yolo11n-seg.pt")
    args = parser.parse_args(argv)
    try:
        reports = run(args.dataset, args.output_dir, args.model)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    for name, report in reports.items():
        print(
            f"{name}: geometry matches {report['true_positives']}, "
            f"correct classes {report['classification']['correct']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
