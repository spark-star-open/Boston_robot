import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path

import cv2 as cv
import numpy as np

from track1.benchmark import main as benchmark
from track1.benchmark_fixtures import generate
from track1.evaluation import read_report


class BenchmarkFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = generate(self.root)
        records = json.loads(self.manifest.read_text(encoding="utf-8"))["scenes"]
        self.scenes = {record["id"]: record for record in records}

    def _image(self, scene_id):
        image = cv.imread(str(self.root / self.scenes[scene_id]["image"]))
        assert image is not None
        return image

    def _truth(self, scene_id):
        return read_report(self.root / self.scenes[scene_id]["ground_truth"])[1]

    def test_bundled_profiles_and_photos_work_outside_repo_root(self):
        with chdir(self.root), redirect_stdout(StringIO()):
            result = benchmark(
                [str(self.manifest), "--split", "tune", "--output-dir", "run"]
            )
        self.assertEqual(result, 0)
        summary = json.loads(
            (self.root / "run/tune/summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            {row["scene"] for row in summary["scenes"]}, {"legacy_light", "legacy_dark"}
        )
        self.assertIn("gray_split", summary["totals_by_profile"])

    def test_holdout_groups_and_images_are_disjoint(self):
        tuning = [scene for scene in self.scenes.values() if scene["split"] == "tune"]
        testing = [scene for scene in self.scenes.values() if scene["split"] == "test"]
        self.assertEqual(len(tuning), 2)
        self.assertEqual(len(testing), 7)
        self.assertTrue(all(scene["source"] == "photograph" for scene in tuning))
        self.assertTrue(all(scene["source"] == "synthetic" for scene in testing))
        self.assertFalse(
            {scene["group"] for scene in tuning} & {scene["group"] for scene in testing}
        )
        self.assertFalse(
            {(self.root / scene["image"]).resolve() for scene in tuning}
            & {(self.root / scene["image"]).resolve() for scene in testing}
        )

    def test_fixed_exposure_pair_preserves_reference_pixels(self):
        bright, dim = "lighting_bright", "lighting_dim"
        self.assertEqual(self.scenes[bright]["group"], self.scenes[dim]["group"])
        bright_pixels, dim_pixels = self._image(bright), self._image(dim)
        self.assertTrue((dim_pixels < bright_pixels).all())
        for bright_object, dim_object in zip(
            self._truth(bright), self._truth(dim), strict=True
        ):
            np.testing.assert_array_equal(bright_object.mask, dim_object.mask)
            self.assertEqual(bright_object.center, dim_object.center)
            self.assertEqual(bright_object.angle_deg, dim_object.angle_deg)

    def test_small_targets_and_visible_occlusion_are_grounded_in_masks(self):
        areas = [np.count_nonzero(obj.mask) for obj in self._truth("small_objects")]
        self.assertEqual(sum(100 <= pixels < 900 for pixels in areas), 3)
        underneath, covering = self._truth("occlusion")
        self.assertEqual(underneath.angle_deg, 10)
        fragments, _ = cv.connectedComponents(
            underneath.mask.astype(np.uint8), connectivity=8
        )
        self.assertEqual(fragments, 3)
        self.assertFalse(np.logical_and(underneath.mask, covering.mask).any())

    def test_regeneration_is_deterministic(self):
        image_path = self.root / self.scenes["small_objects"]["image"]
        previous = (self.manifest.read_bytes(), image_path.read_bytes())
        generate(self.root)
        self.assertEqual(
            (self.manifest.read_bytes(), image_path.read_bytes()), previous
        )


if __name__ == "__main__":
    unittest.main()
