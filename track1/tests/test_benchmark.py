import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import cv2 as cv
import numpy as np

from track1.benchmark import main, read_scenes


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "scenes.json"

    def write_manifest(self, *entries):
        self.manifest.write_text(
            json.dumps({"scenes": list(entries)}), encoding="utf-8"
        )

    def scene(self, name, group, split):
        return {
            "id": name,
            "group": group,
            "split": split,
            "condition": "controlled",
            "image": f"{name}.png",
            "ground_truth": f"{name}_truth.json",
        }

    def test_detects_group_leakage(self):
        (self.root / "a.png").write_bytes(b"first image")
        (self.root / "b.png").write_bytes(b"second image")
        self.write_manifest(
            self.scene("a", "paired", "tune"), self.scene("b", "Paired", "test")
        )
        with self.assertRaisesRegex(ValueError, "group spans"):
            read_scenes(self.manifest)

    def test_detects_identical_content_with_different_names(self):
        for filename in ("a.png", "b.png"):
            (self.root / filename).write_bytes(b"copied image")
        self.write_manifest(
            self.scene("a", "group_a", "tune"), self.scene("b", "group_b", "test")
        )
        with self.assertRaisesRegex(ValueError, "identical image"):
            read_scenes(self.manifest)

    def test_benchmark_only_scores_selected_split_and_records_fixed_profile(self):
        image = np.full((96, 112), 255, dtype=np.uint8)
        image[35:55, 29:84] = 20
        self.assertTrue(cv.imwrite(str(self.root / "a.png"), np.flip(image, axis=0)))
        self.assertTrue(cv.imwrite(str(self.root / "b.png"), image))
        self.assertTrue(
            cv.imwrite(
                str(self.root / "mask.png"), (image == 20).astype(np.uint8) * 255
            )
        )
        truth = {
            "image": {"height": 96, "width": 112},
            "objects": [{"mask_path": "mask.png"}],
        }
        (self.root / "b_truth.json").write_text(json.dumps(truth), encoding="utf-8")
        self.write_manifest(
            self.scene("a", "group_a", "tune"), self.scene("b", "group_b", "test")
        )
        profile_path = self.root / "profiles.json"
        profile_path.write_text(
            json.dumps({"profiles": {"dark": {"mode": "dark", "kernel_size": 1}}}),
            encoding="utf-8",
        )
        out = self.root / "out"
        digest = hashlib.sha256(profile_path.read_bytes()).hexdigest()
        args = [
            str(self.manifest),
            "--profiles",
            str(profile_path),
            "--split",
            "test",
            "--output-dir",
            str(out),
            "--expect-profiles-sha256",
            digest,
        ]
        with redirect_stdout(StringIO()):
            code = main(args)
        self.assertEqual(code, 0)
        self.assertFalse((out / "tune").exists())
        summary = json.loads(
            (out / "test" / "summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["split"], "test")
        self.assertEqual(summary["profiles_sha256"], digest)
        self.assertEqual(summary["scenes"][0]["scene"], "b")
        total = summary["totals_by_profile"]["dark"]
        self.assertEqual(total["true_positives"], 1)
        self.assertEqual(total["mean_iou"], 1)
        with profile_path.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_error:
            main(args)
        self.assertEqual(exit_error.exception.code, 1)
        self.assertIn("frozen tuning configuration", errors.getvalue())
