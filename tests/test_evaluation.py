import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from track1.evaluation import EvaluationInstance, evaluate, read_report


class EvaluateTests(unittest.TestCase):
    def test_counts_center_error_and_wraparound(self):
        first = np.zeros((12, 12), dtype=np.uint8)
        first[1:4, 1:7] = 255
        second = np.zeros_like(first)
        second[6:8, 1:6] = 255
        third = np.zeros_like(first)
        third[9:11, 7:10] = 255
        truth = [
            EvaluationInstance("one", first, (1, 2), 178),
            EvaluationInstance("two", second),
        ]
        predictions = [
            EvaluationInstance(1, first, (4, 6), 2),
            EvaluationInstance(2, third),
        ]

        result = evaluate(truth, predictions)

        self.assertEqual(
            (
                result["true_positives"],
                result["false_positives"],
                result["false_negatives"],
            ),
            (1, 1, 1),
        )
        self.assertEqual(
            (result["precision"], result["recall"], result["f1"]), (0.5, 0.5, 0.5)
        )
        self.assertEqual(result["mean_iou"], 1.0)
        self.assertEqual(result["mean_center_error_px"], 5.0)
        self.assertEqual(result["mean_angle_error_deg"], 4.0)
        self.assertEqual(result["matches"][0]["ground_truth_id"], "one")
        self.assertEqual(
            result["matches"][0]["classification_status"], "unlabeled_ground_truth"
        )
        self.assertIsNone(result["classification"]["conditional_accuracy"])

    def test_category_outcomes_do_not_change_geometry_counts(self):
        masks = [np.eye(6, dtype=bool)[i : i + 1] for i in range(6)]
        truth = [
            EvaluationInstance("bus", masks[0], category="Bus"),
            EvaluationInstance("gummy", masks[1], category="gummy candy"),
            EvaluationInstance("pen", masks[2], category="pen"),
            EvaluationInstance("unknown", masks[3], label="black"),
            EvaluationInstance("missed", masks[4], category="cup"),
        ]
        predictions = [
            EvaluationInstance(1, masks[0], label=" bus "),
            EvaluationInstance(2, masks[1], label="frisbee"),
            EvaluationInstance(3, masks[2]),
            EvaluationInstance(4, masks[3], label="dog"),
            EvaluationInstance(5, masks[5], label="cup"),
        ]

        result = evaluate(truth, predictions)

        self.assertEqual(result["true_positives"], 4)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["mean_iou"], 1.0)
        self.assertEqual(
            [match["classification_status"] for match in result["matches"]],
            ["correct", "wrong", "missing_prediction_label", "unlabeled_ground_truth"],
        )
        wrong = result["matches"][1]
        self.assertEqual(wrong["expected_category"], "gummy candy")
        self.assertEqual(wrong["predicted_category"], "frisbee")
        self.assertEqual(
            result["classification"],
            {
                "correct": 1,
                "wrong": 1,
                "missing_prediction_label": 1,
                "unlabeled_ground_truth": 1,
                "classified_matches": 2,
                "conditional_accuracy": 0.5,
            },
        )
        self.assertEqual(
            result["unmatched_ground_truth"],
            [
                {
                    "ground_truth_id": "missed",
                    "expected_category": "cup",
                    "geometry_status": "missed_detection",
                }
            ],
        )
        self.assertEqual(
            result["unmatched_predictions"],
            [
                {
                    "prediction_id": 5,
                    "predicted_category": "cup",
                    "geometry_status": "unmatched_prediction",
                }
            ],
        )

    def test_missing_prediction_label_cannot_be_scored_for_category_accuracy(self):
        mask = np.ones((3, 4), dtype=np.uint8)
        result = evaluate(
            [EvaluationInstance(1, mask, category="bus")],
            [EvaluationInstance(1, mask, label="  ")],
        )
        self.assertEqual(result["classification"]["missing_prediction_label"], 1)
        self.assertEqual(result["classification"]["classified_matches"], 0)
        self.assertIsNone(result["classification"]["conditional_accuracy"])

    def test_reassigns_an_overlapping_pair_to_avoid_extra_false_negatives(self):
        first = np.zeros((1, 13), dtype=bool)
        first[:, :8] = True
        second = ~first
        small = first.copy()
        small[:, 4:] = False
        truth = [EvaluationInstance(1, first), EvaluationInstance(2, second)]
        predictions = [
            EvaluationInstance("a", first | second),
            EvaluationInstance("b", small),
        ]

        result = evaluate(truth, predictions, iou_threshold=0.35)

        self.assertEqual(result["true_positives"], 2)
        self.assertEqual(
            [match["prediction_id"] for match in result["matches"]], ["b", "a"]
        )
        self.assertIsNone(result["mean_angle_error_deg"])
        self.assertEqual(result["angle_sample_count"], 0)

    def test_missing_angles_are_excluded_from_the_mean(self):
        masks = [np.eye(5, dtype=bool), np.fliplr(np.eye(5, dtype=bool))]
        truth = [
            EvaluationInstance(1, masks[0], angle_deg=5),
            EvaluationInstance(2, masks[1], angle_deg=80),
        ]
        predictions = [
            EvaluationInstance(1, masks[0], angle_deg=-5),
            EvaluationInstance(2, masks[1]),
        ]

        result = evaluate(truth, predictions, iou_threshold=1)

        self.assertEqual(result["angle_sample_count"], 1)
        self.assertEqual(result["mean_angle_error_deg"], 10)
        self.assertIsNone(result["matches"][1]["angle_error_deg"])

    def test_no_predictions_and_no_truth_have_defined_counts(self):
        truth = [EvaluationInstance(1, np.ones((4, 3), dtype=np.uint8))]
        missed = evaluate(truth, [])
        self.assertEqual(missed["false_negatives"], 1)
        self.assertIsNone(missed["precision"])
        self.assertEqual(missed["recall"], 0.0)
        self.assertEqual(missed["f1"], 0.0)
        empty = evaluate([], [])
        self.assertIsNone(empty["mean_iou"])
        self.assertIsNone(empty["f1"])
        self.assertEqual(empty["matches"], [])

    def test_incompatible_masks_and_nonpositive_iou_fail(self):
        truth = [EvaluationInstance(1, np.ones((4, 3), dtype=np.uint8))]
        predictions = [EvaluationInstance(1, np.ones((3, 4), dtype=np.uint8))]
        with self.assertRaisesRegex(ValueError, "same two-dimensional image shape"):
            evaluate(truth, predictions)
        for threshold in (0, -0.1, 1.01, float("nan")):
            with (
                self.subTest(threshold=threshold),
                self.assertRaisesRegex(ValueError, "IoU threshold"),
            ):
                evaluate(truth, [], iou_threshold=threshold)


class EvaluationManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.mask = np.zeros((7, 10), dtype=np.uint8)
        self.mask[1:3, 2:8] = 255

    def _save(self, folder, objects, shape=None, mask=None):
        directory = self.root / folder
        directory.mkdir(exist_ok=True)
        report = directory / "report.json"
        height, width = shape if shape is not None else self.mask.shape
        payload = {"image": {"width": width, "height": height}, "objects": objects}
        report.write_text(json.dumps(payload), encoding="utf-8")
        path = directory / "实例.png"
        pixels = self.mask if mask is None else mask
        success, encoded = cv.imencode(".png", pixels)
        self.assertTrue(success)
        path.write_bytes(encoded.tobytes())
        return report

    def _run(self, truth, predictions):
        return subprocess.run(
            [sys.executable, "-m", "track1.evaluation", str(truth), str(predictions)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )

    def test_cli_matches_mask_paths_relative_to_separate_manifests(self):
        truth = self._save(
            "真值", [{"mask_path": "实例.png", "category": "cup", "label": "green"}]
        )
        predictions = self._save(
            "预测",
            [
                {
                    "mask_path": "实例.png",
                    "pose": {"center": [4.5, 1.5], "angle_deg": 179},
                    "label": "Cup",
                }
            ],
        )

        completed = self._run(truth, predictions)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["mean_center_error_px"], 0.0)
        self.assertEqual(result["mean_angle_error_deg"], 1.0)
        self.assertEqual(result["classification"]["conditional_accuracy"], 1.0)

    def test_rejects_non_text_category_or_label(self):
        for field in ("category", "label"):
            with self.subTest(field=field):
                report = self._save(field, [{"mask_path": "实例.png", field: 5}])
                with self.assertRaisesRegex(
                    ValueError, rf"object 1: {field} must be a string or null"
                ):
                    read_report(report)

    def test_explicit_null_ground_truth_pose_is_respected(self):
        report = self._save("truth", [{"mask_path": "实例.png", "pose": None}])
        _, objects = read_report(report, derive_pose=True)
        self.assertIsNone(objects[0].angle_deg)
        self.assertIsNone(objects[0].center)

    def test_cli_rejects_inconsistent_dimensions_even_for_empty_reports(self):
        truth = self._save("truth", [])
        predictions = self._save("prediction", [], shape=(10, 7))

        completed = self._run(truth, predictions)

        self.assertEqual(completed.returncode, 1)
        self.assertIn("image dimensions differ", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)

    def test_read_rejects_wrong_shape_grayscale_and_missing_mask_path(self):
        with self.assertRaisesRegex(ValueError, "mask must have image shape"):
            report = self._save(
                "wrong_shape", [{"mask_path": "实例.png"}], shape=(10, 7)
            )
            read_report(report)
        multi_value_mask = self.mask.copy()
        multi_value_mask[0, 0] = 120
        with self.assertRaisesRegex(ValueError, "mask must be binary"):
            report = self._save(
                "grayscale", [{"mask_path": "实例.png"}], mask=multi_value_mask
            )
            read_report(report)
        with self.assertRaisesRegex(ValueError, "--instances-dir"):
            report = self._save("missing", [{"mask_path": None}])
            read_report(report)


if __name__ == "__main__":
    unittest.main()
