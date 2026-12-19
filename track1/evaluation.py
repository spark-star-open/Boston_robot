"""Evaluate instance masks, image-plane poses and category labels for one image."""

import argparse
import json
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import cv2 as cv
import numpy as np


@dataclass
class EvaluationInstance:
    object_id: int | str
    mask: np.ndarray
    center: tuple[float, float] | None = None
    angle_deg: float | None = None
    category: str | None = None
    label: str | None = None


def _pairwise_iou(ground_truth, predictions):
    scores = np.zeros((len(ground_truth), len(predictions)), dtype=np.float64)
    truth_masks = [obj.mask.astype(bool, copy=False) for obj in ground_truth]
    prediction_masks = [obj.mask.astype(bool, copy=False) for obj in predictions]
    truth_areas = [np.count_nonzero(mask) for mask in truth_masks]
    prediction_areas = [np.count_nonzero(mask) for mask in prediction_masks]
    for i, truth in enumerate(truth_masks):
        for j, prediction in enumerate(prediction_masks):
            intersection = np.count_nonzero(truth & prediction)
            union = truth_areas[i] + prediction_areas[j] - intersection
            if union:
                scores[i, j] = intersection / union
    return scores


def _match_instances(scores, threshold):
    """Find a maximum-cardinality matching, visiting each row's best IoUs first."""
    candidates = [
        sorted(np.flatnonzero(row >= threshold), key=lambda index: -row[index])
        for row in scores
    ]
    truth_to_prediction = {}
    prediction_to_truth = {}
    for start in range(len(candidates)):
        pending = deque([start])
        visited_truth = {start}
        parent = {}
        while pending:
            truth = pending.popleft()
            for prediction in candidates[truth]:
                if prediction in parent:
                    continue
                parent[prediction] = truth
                current_owner = prediction_to_truth.get(prediction)
                if current_owner is None:
                    # Flip the matched edges on this path to assign one more pair.
                    while prediction is not None:
                        truth = parent[prediction]
                        previous = truth_to_prediction.get(truth)
                        truth_to_prediction[truth] = prediction
                        prediction_to_truth[prediction] = truth
                        prediction = previous
                    pending.clear()
                    break
                if current_owner not in visited_truth:
                    visited_truth.add(current_owner)
                    pending.append(current_owner)
    return sorted(truth_to_prediction.items())


def _angle_error(first, second):
    distance = abs(first % 180 - second % 180)
    return min(distance, 180 - distance)


def _classification_status(category: str | None, label: str | None) -> str:
    if category is None or not category.strip():
        return "unlabeled_ground_truth"
    if label is None or not label.strip():
        return "missing_prediction_label"
    return (
        "correct"
        if category.strip().casefold() == label.strip().casefold()
        else "wrong"
    )


def evaluate(ground_truth, predictions, *, iou_threshold=0.5):
    """Match masks by IoU, then assess pose and category on those geometric pairs."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    shapes = {obj.mask.shape for obj in (*ground_truth, *predictions)}
    if len(shapes) > 1 or any(len(shape) != 2 for shape in shapes):
        raise ValueError("all masks must have the same two-dimensional image shape")
    scores = _pairwise_iou(ground_truth, predictions)
    pairs = _match_instances(scores, iou_threshold)
    matches = []
    center_errors = []
    angle_errors = []
    classification_counts: Counter[str] = Counter()
    for truth_index, prediction_index in pairs:
        truth, prediction = ground_truth[truth_index], predictions[prediction_index]
        center_error = None
        angle_error = None
        if truth.center is not None and prediction.center is not None:
            center_error = math.dist(truth.center, prediction.center)
            center_errors.append(center_error)
        if truth.angle_deg is not None and prediction.angle_deg is not None:
            angle_error = _angle_error(truth.angle_deg, prediction.angle_deg)
            angle_errors.append(angle_error)
        classification_status = _classification_status(truth.category, prediction.label)
        classification_counts[classification_status] += 1
        matches.append(
            {
                "ground_truth_id": truth.object_id,
                "prediction_id": prediction.object_id,
                "iou": float(scores[truth_index, prediction_index]),
                "center_error_px": center_error,
                "angle_error_deg": angle_error,
                "expected_category": truth.category,
                "predicted_category": prediction.label,
                "classification_status": classification_status,
            }
        )

    tp = len(matches)
    fp, fn = len(predictions) - tp, len(ground_truth) - tp
    matched_truth = {i for i, _ in pairs}
    matched_predictions = {j for _, j in pairs}
    correct = classification_counts["correct"]
    wrong = classification_counts["wrong"]
    classified_matches = correct + wrong
    return {
        "iou_threshold": iou_threshold,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / len(predictions) if predictions else None,
        "recall": tp / len(ground_truth) if ground_truth else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else None,
        "mean_iou": mean(float(scores[i, j]) for i, j in pairs) if pairs else None,
        "mean_center_error_px": mean(center_errors) if center_errors else None,
        "mean_angle_error_deg": mean(angle_errors) if angle_errors else None,
        "center_sample_count": len(center_errors),
        "angle_sample_count": len(angle_errors),
        "matches": matches,
        "classification": {
            "correct": correct,
            "wrong": wrong,
            "missing_prediction_label": classification_counts[
                "missing_prediction_label"
            ],
            "unlabeled_ground_truth": classification_counts["unlabeled_ground_truth"],
            "classified_matches": classified_matches,
            "conditional_accuracy": correct / classified_matches
            if classified_matches
            else None,
        },
        "unmatched_ground_truth": [
            {
                "ground_truth_id": truth.object_id,
                "expected_category": truth.category,
                "geometry_status": "missed_detection",
            }
            for i, truth in enumerate(ground_truth)
            if i not in matched_truth
        ],
        "unmatched_predictions": [
            {
                "prediction_id": prediction.object_id,
                "predicted_category": prediction.label,
                "geometry_status": "unmatched_prediction",
            }
            for j, prediction in enumerate(predictions)
            if j not in matched_predictions
        ],
    }


def _read_mask(report_path, value, shape):
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise ValueError(
            "mask_path must be a nonempty relative path; export predictions with --instances-dir"
        )
    path = report_path.parent / value
    raw = path.read_bytes()
    mask = (
        cv.imdecode(np.frombuffer(raw, dtype=np.uint8), cv.IMREAD_UNCHANGED)
        if raw
        else None
    )
    if mask is None:
        raise ValueError(f"cannot decode mask: {path}")
    if mask.shape != shape:
        raise ValueError(
            f"mask must have image shape {shape}, got {mask.shape}: {path}"
        )
    peak = mask.max()
    if mask.dtype.kind != "u" or peak == 0 or np.any((mask != 0) & (mask != peak)):
        raise ValueError(f"mask must be binary and have foreground pixels: {path}")
    return mask != 0


def _finite_number(value, name):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{name} must be a finite number")


def _read_pose(obj, mask, derive_pose):
    if "pose" not in obj and derive_pose:
        from .pose import estimate_pose

        pose = estimate_pose(mask.astype(np.uint8) * 255)
        return (pose.center, pose.angle_deg) if pose is not None else (None, None)
    pose = obj.get("pose")
    if pose is None:
        return None, None
    if not isinstance(pose, dict):
        raise TypeError("pose must be an object or null")
    center, angle = pose.get("center"), pose.get("angle_deg")
    if center is not None:
        if not isinstance(center, list) or len(center) != 2:
            raise ValueError("pose.center must contain x and y")
        x, y = (_finite_number(value, "pose.center") for value in center)
        height, width = mask.shape
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("pose.center must be within the image")
        center = (x, y)
    if angle is not None:
        angle = _finite_number(angle, "pose.angle_deg")
    return center, angle


def _read_optional_text(value, field):
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string or null")
    return value.strip() or None


def read_report(path, *, derive_pose=False):
    """Read image dimensions and instance masks from a Track 1 JSON manifest."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot parse JSON report {path}: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("image"), dict):
        raise TypeError(f"report must declare image dimensions: {path}")
    image = data["image"]
    shape = (image.get("height"), image.get("width"))
    if any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError(
            f"image.width and image.height must be positive integers: {path}"
        )
    if not isinstance(data.get("objects"), list):
        raise TypeError(f"objects must be an array: {path}")
    objects = []
    seen_ids = set()
    for index, obj in enumerate(data["objects"], start=1):
        try:
            if not isinstance(obj, dict):
                raise TypeError("entry must be an object")
            object_id = obj.get("id", index)
            if type(object_id) not in (int, str) or object_id in seen_ids:
                raise ValueError("id must be a unique integer or string")
            mask = _read_mask(path, obj.get("mask_path"), shape)
            center, angle = _read_pose(obj, mask, derive_pose)
            category = _read_optional_text(obj.get("category"), "category")
            label = _read_optional_text(obj.get("label"), "label")
        except (OSError, TypeError, ValueError, cv.error) as error:
            raise ValueError(f"{path}, object {index}: {error}") from error
        objects.append(
            EvaluationInstance(object_id, mask, center, angle, category, label)
        )
        seen_ids.add(object_id)
    return shape, objects


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ground_truth", type=Path, help="JSON manifest for manually annotated masks"
    )
    parser.add_argument(
        "predictions",
        type=Path,
        help="JSON exported with --json-output and --instances-dir",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="minimum IoU for a match (default: 0.5)",
    )
    args = parser.parse_args(argv)
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1]")

    try:
        truth_shape, truth = read_report(args.ground_truth, derive_pose=True)
        prediction_shape, predictions = read_report(args.predictions)
        if truth_shape != prediction_shape:
            raise ValueError(
                f"image dimensions differ: ground truth {truth_shape}, predictions {prediction_shape}"
            )
        result = evaluate(truth, predictions, iou_threshold=args.iou_threshold)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
