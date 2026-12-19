import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "桌面.png"
        self.overlay = self.root / "output" / "overlay.png"
        self.report = self.root / "metadata" / "set.json"
        self.instances = self.root / "masks"
        image = np.full((100, 150, 3), 255, np.uint8)
        cv.rectangle(image, (8, 12), (64, 27), (0, 0, 0), -1)
        cv.circle(image, (105, 60), 12, (0, 0, 255), -1)
        cv.circle(image, (105, 60), 3, (255, 255, 255), -1)
        self.source.write_bytes(cv.imencode(".png", image)[1].tobytes())

    def invoke(self, *args, legacy=False):
        command = (
            [sys.executable, str(ROOT / "pose_estimation.py")]
            if legacy
            else [sys.executable, "-m", "track1"]
        )
        return subprocess.run(
            [
                *command,
                str(self.source),
                "--output",
                str(self.overlay),
                *map(str, args),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_report_pose_masks_and_union_agree(self):
        union_path = self.root / "union.png"
        result = self.invoke(
            "--min-area",
            10,
            "--json-output",
            self.report,
            "--instances-dir",
            self.instances,
            "--mask-output",
            union_path,
            "--kernel-size",
            1,
            "--finger-thickness",
            1,
            legacy=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(
            (report["image"]["width"], report["image"]["height"]), (150, 100)
        )
        rectangle, ring = report["objects"]
        self.assertEqual(rectangle["pose"]["center"], [36.0, 19.5])
        self.assertEqual(rectangle["pose"]["angle_deg"], 0.0)
        self.assertIsNotNone(rectangle["grasp"])
        self.assertTrue(rectangle["grasp_check"]["feasible"])
        self.assertEqual(len(rectangle["grasp_check"]["contacts"]), 2)
        self.assertEqual(ring["pose"]["center"], [105.0, 60.0])
        self.assertIsNone(ring["pose"]["angle_deg"])
        self.assertIsNone(ring["grasp"])
        self.assertEqual(ring["grasp_check"]["reasons"], ["axis_unavailable"])
        masks = []
        for obj in (rectangle, ring):
            path = self.report.parent / obj["mask_path"]
            self.assertEqual(path.resolve().parent, self.instances)
            mask = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            assert mask is not None
            self.assertEqual(np.count_nonzero(mask), obj["area_px"])
            masks.append(mask)
        self.assertEqual(masks[1][60, 105], 0)
        np.testing.assert_array_equal(
            cv.imread(str(union_path), 0), np.maximum(masks[0], masks[1])
        )

    def test_out_of_bounds_grasp_is_rejected_without_dropping_pose(self):
        result = self.invoke("--min-area", 10, "--json-output", self.report)
        self.assertEqual(result.returncode, 0, result.stderr)
        rectangle = json.loads(self.report.read_text(encoding="utf-8"))["objects"][0]
        self.assertEqual(rectangle["pose"]["angle_deg"], 0)
        self.assertIsNone(rectangle["grasp"])
        self.assertFalse(rectangle["grasp_check"]["feasible"])
        self.assertIn("finger_out_of_bounds", rectangle["grasp_check"]["reasons"])

    def test_multiple_hsv_bands_can_select_two_colors(self):
        result = self.invoke(
            "--mode",
            "hsv",
            "--min-area",
            10,
            "--json-output",
            self.report,
            "--hsv-band",
            170,
            200,
            200,
            8,
            255,
            255,
            "--hsv-band",
            0,
            0,
            0,
            179,
            255,
            10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Found 2 object(s)", result.stdout)

    def test_empty_results_still_write_valid_artifacts(self):
        union_path = self.root / "empty.png"
        result = self.invoke(
            "--min-area",
            99_999,
            "--json-output",
            self.report,
            "--mask-output",
            union_path,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Found 0 object(s)", result.stdout)
        self.assertEqual(json.loads(self.report.read_text())["objects"], [])
        mask = cv.imread(str(union_path), cv.IMREAD_GRAYSCALE)
        assert mask is not None
        self.assertFalse(mask.any())

    def test_alias_rejected_without_touching_input(self):
        original = self.source.read_bytes()
        result = self.invoke("--mask-output", self.source)
        self.assertEqual(result.returncode, 1)
        self.assertIn("distinct paths", result.stderr)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse(self.overlay.exists())

    def test_encoding_failure_leaves_previous_overlay_unchanged(self):
        self.overlay.parent.mkdir()
        self.overlay.write_bytes(b"previous output")
        result = self.invoke(
            "--mask-output", self.root / "bad.no_encoder", "--json-output", self.report
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot encode image", result.stderr)
        self.assertEqual(self.overlay.read_bytes(), b"previous output")
        self.assertEqual(list(self.overlay.parent.iterdir()), [self.overlay])
        self.assertFalse(self.report.exists())

    def test_reject_invalid_numeric_options(self):
        for option, value in (
            ("--min-area", "nan"),
            ("--padding", "inf"),
            ("--finger-thickness", "0"),
            ("--kernel-size", "2"),
        ):
            with self.subTest(option=option):
                result = self.invoke(option, value)
                self.assertEqual(result.returncode, 2)
                self.assertIn(option, result.stderr)


if __name__ == "__main__":
    unittest.main()
