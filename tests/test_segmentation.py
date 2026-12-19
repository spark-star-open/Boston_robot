import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from track1.segmentation import (
    InstanceMask,
    refine_instances,
    segment_classical,
    segment_yolo,
    threshold_mask,
)


class ClassicalSegmentationTests(unittest.TestCase):
    def test_dark_threshold_includes_boundary_and_light_excludes_it(self):
        image = np.repeat(np.array([[[127], [128], [129]]], dtype=np.uint8), 3, axis=2)
        np.testing.assert_array_equal(
            threshold_mask(image, "dark", kernel_size=1), [[255, 255, 0]]
        )
        np.testing.assert_array_equal(
            threshold_mask(image, "light", kernel_size=1), [[0, 0, 255]]
        )

    def test_nested_component_and_hole_stay_independent(self):
        image = np.full((13, 15, 3), 255, dtype=np.uint8)
        image[1:12, 2:13] = 0
        image[2:11, 3:12] = 255
        image[5:7, 6:8] = 0
        outer, inner = segment_classical(image, "dark", kernel_size=1, min_area=4)
        self.assertEqual(np.count_nonzero(outer.mask), 40)
        self.assertEqual(np.count_nonzero(inner.mask), 4)
        self.assertEqual(outer.mask[5, 6], 0)
        self.assertEqual(
            len(segment_classical(image, "dark", kernel_size=1, min_area=5)), 1
        )

    def test_opening_removes_noise_and_tied_components_have_stable_order(self):
        image = np.full((20, 20, 3), 255, dtype=np.uint8)
        image[2:6, 12:16] = 0
        image[10:14, 3:7] = 0
        image[17, 8] = 0
        top, bottom = segment_classical(image, "dark", min_area=1)
        self.assertEqual(top.mask[3, 13], 255)
        self.assertEqual(bottom.mask[11, 4], 255)
        self.assertEqual(top.mask[17, 8] | bottom.mask[17, 8], 0)

    def test_wrapping_hue_and_multi_band_union_keep_sv_limits(self):
        hsv = np.array(
            [
                [
                    [178, 230, 220],
                    [2, 230, 220],
                    [60, 230, 220],
                    [178, 20, 220],
                    [2, 230, 60],
                ]
            ],
            dtype=np.uint8,
        )
        image = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)
        red = ((170, 150, 150), (10, 255, 255))
        green = ((40, 100, 100), (80, 255, 255))
        wrapped = threshold_mask(
            image, "hsv", hsv_lower=red[0], hsv_upper=red[1], kernel_size=1
        )
        together = threshold_mask(image, "hsv", hsv_bands=[red, green], kernel_size=1)
        np.testing.assert_array_equal(wrapped, [[255, 255, 0, 0, 0]])
        np.testing.assert_array_equal(together, [[255, 255, 255, 0, 0]])

    def test_same_color_touching_disks_split_in_grayscale_and_hsv(self):
        left = np.zeros((96, 130), dtype=np.uint8)
        right = np.zeros_like(left)
        cv.circle(left, (30, 45), 20, 255, -1)
        cv.circle(right, (71, 45), 20, 255, -1)
        union = cv.bitwise_or(left, right)
        image = np.full((96, 130, 3), 245, dtype=np.uint8)
        image[union != 0] = (0, 90, 0)

        for mode in ("dark", "hsv"):
            with self.subTest(mode=mode):
                options = {
                    "kernel_size": 1,
                    "min_area": 25,
                    "hsv_lower": (50, 100, 20),
                    "hsv_upper": (75, 255, 255),
                }
                (merged,) = segment_classical(image, mode, **options)
                np.testing.assert_array_equal(merged.mask, union)
                pieces = segment_classical(image, mode, split_touching=True, **options)
                self.assertEqual(len(pieces), 2)
                np.testing.assert_array_equal(pieces[0].mask, left)
                np.testing.assert_array_equal(pieces[1].mask, right)

    def test_small_targets_respect_area_and_failed_split_keeps_full_mask(self):
        image = np.full((96, 130, 3), 245, dtype=np.uint8)
        cv.circle(image, (33, 45), 23, (0, 90, 0), -1)
        cv.line(image, (54, 45), (62, 45), (0, 90, 0), 2)
        cv.circle(image, (64, 45), 7, (0, 90, 0), -1)
        cv.rectangle(image, (95, 68), (100, 73), (0, 90, 0), -1)

        large, small, detached = segment_classical(
            image, "dark", kernel_size=1, min_area=25, split_touching=True
        )
        self.assertEqual(large.mask[45, 33], 255)
        self.assertEqual(small.mask[45, 64], 255)
        self.assertEqual(np.count_nonzero(detached.mask), 36)
        np.testing.assert_array_equal(
            np.bitwise_or(large.mask, small.mask) | detached.mask,
            threshold_mask(image, "dark", kernel_size=1),
        )
        self.assertFalse((large.mask & small.mask).any())

        (baseline,) = segment_classical(image, "dark", kernel_size=1, min_area=200)
        (fallback,) = segment_classical(
            image, "dark", kernel_size=1, min_area=200, split_touching=True
        )
        np.testing.assert_array_equal(fallback.mask, baseline.mask)

    def test_plain_elongated_shape_and_ring_are_not_split(self):
        image = np.full((160, 130, 3), 245, dtype=np.uint8)
        cv.ellipse(image, (62, 48), (41, 13), 31, 0, 360, (0, 0, 0), -1)
        cv.circle(image, (65, 114), 31, (0, 0, 0), -1)
        cv.circle(image, (65, 114), 25, (245, 245, 245), -1)
        baseline = segment_classical(image, "dark", kernel_size=1, min_area=25)
        split = segment_classical(
            image, "dark", kernel_size=1, min_area=25, split_touching=True
        )
        self.assertEqual(len(split), 2)
        for original, result in zip(baseline, split):
            np.testing.assert_array_equal(result.mask, original.mask)


class YOLOSegmentationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((10, 14, 3), dtype=np.uint8)
        self.masks = np.zeros((3, 10, 14), dtype=bool)
        self.masks[0, 0, 0] = True
        self.masks[1, 1:7, 2:9] = True
        self.masks[2, 3:9, 5:10] = True
        self.boxes = SimpleNamespace(
            conf=np.array([0.9, 0.8, 0.7]), cls=np.array([0, 1, 2])
        )

    def _model(self, masks, boxes):
        prediction = SimpleNamespace(
            masks=masks, boxes=boxes, names={0: "cup", 1: "bottle", 2: "banana"}
        )

        class Model:
            def predict(self, image, **kwargs):
                self.image = image
                self.kwargs = kwargs
                return [prediction]

        return Model()

    def test_overlapping_instances_keep_their_own_masks_labels_and_scores(self):
        model = self._model(SimpleNamespace(data=self.masks), self.boxes)
        first, second = segment_yolo(
            self.image, model, min_area=10, classes=[1, 2], device="cpu"
        )
        self.assertIs(model.image, self.image)
        self.assertTrue(model.kwargs["retina_masks"])
        self.assertEqual(model.kwargs["classes"], [1, 2])
        self.assertEqual(model.kwargs["device"], "cpu")
        self.assertEqual(
            (first.class_id, first.label, first.confidence), (1, "bottle", 0.8)
        )
        self.assertEqual(
            (second.class_id, second.label, second.confidence), (2, "banana", 0.7)
        )
        np.testing.assert_array_equal(first.mask, self.masks[1].astype(np.uint8) * 255)
        np.testing.assert_array_equal(second.mask, self.masks[2].astype(np.uint8) * 255)

    def test_wrong_geometry_and_unpaired_metadata_report_errors(self):
        with self.assertRaisesRegex(ValueError, "must have shape"):
            segment_yolo(
                self.image,
                self._model(SimpleNamespace(data=self.masks[:, :, :8]), self.boxes),
            )
        with self.assertRaisesRegex(ValueError, "mask count"):
            segment_yolo(
                self.image,
                self._model(SimpleNamespace(data=self.masks[:2]), self.boxes),
            )
        with self.assertRaisesRegex(ValueError, "boxes without instance masks"):
            segment_yolo(self.image, self._model(None, self.boxes))

    def test_nonnumeric_and_nonfinite_mask_values_report_errors(self):
        invalid = np.full(self.masks.shape, "foreground")
        with self.assertRaisesRegex(ValueError, "real numeric values"):
            segment_yolo(
                self.image, self._model(SimpleNamespace(data=invalid), self.boxes)
            )
        probabilities = self.masks.astype(float)
        probabilities[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite mask values"):
            segment_yolo(
                self.image, self._model(SimpleNamespace(data=probabilities), self.boxes)
            )

    def test_no_detection_is_a_valid_empty_result(self):
        empty_boxes = SimpleNamespace(conf=np.array([]), cls=np.array([]))
        self.assertEqual(segment_yolo(self.image, self._model(None, empty_boxes)), [])


class RefinementTests(unittest.TestCase):
    def test_removes_pixels_only_within_original_instance_and_keeps_metadata(self):
        mask = np.zeros((12, 15), dtype=np.uint8)
        mask[2:10, 2:12] = 255
        allowed = np.full_like(mask, 255)
        allowed[:, 10:12] = 0
        (result,) = refine_instances(
            [InstanceMask(mask, "bottle", 0.8, 1)], allowed, min_area=1
        )
        expected = mask.copy()
        expected[:, 10:12] = 0
        np.testing.assert_array_equal(result.mask, expected)
        self.assertEqual(
            (result.label, result.confidence, result.class_id), ("bottle", 0.8, 1)
        )

    def test_rejects_overremoval_split_or_shape_mismatch(self):
        instance = InstanceMask(np.full((8, 12), 255, dtype=np.uint8))
        split = instance.mask.copy()
        split[:, 5:7] = 0
        self.assertIs(refine_instances([instance], split, min_area=1)[0], instance)
        too_small = instance.mask.copy()
        too_small[:, 6:] = 0
        self.assertIs(refine_instances([instance], too_small, min_area=1)[0], instance)
        with self.assertRaisesRegex(ValueError, "shapes must match"):
            refine_instances([instance], too_small[:, :4], min_area=1)


if __name__ == "__main__":
    unittest.main()
