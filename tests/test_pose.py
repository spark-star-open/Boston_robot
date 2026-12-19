"""Regression checks for image coordinates, PCA ambiguity and jaw placement."""

import math
import sys
import unittest

import cv2 as cv
import numpy as np

from track1.pose import compute_grasp, draw_pose, estimate_pose


class PoseTests(unittest.TestCase):
    def test_orientations_are_clockwise_axes_modulo_180(self):
        for angle in (0, 22, 89, 90, 137, 178, 219, 340):
            with self.subTest(angle=angle):
                mask = np.zeros((211, 262), dtype=np.uint8)
                cv.ellipse(mask, (140, 100), (67, 15), angle, 0, 360, 255, -1)
                pose = estimate_pose(mask)
                assert pose is not None and pose.angle_deg is not None
                assert pose.long_axis is not None and pose.short_axis is not None
                np.testing.assert_allclose(pose.center, (140, 100), atol=0.1)
                self.assertGreaterEqual(pose.angle_deg, 0)
                self.assertLess(pose.angle_deg, 180)
                error = abs((pose.angle_deg - angle + 90) % 180 - 90)
                self.assertLess(error, 0.5)
                self.assertAlmostEqual(np.dot(pose.long_axis, pose.short_axis), 0)

    def test_near_square_has_center_but_no_reliable_angle(self):
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[11:31, 18:39] = 255
        pose = estimate_pose(mask)
        assert pose is not None and pose.anisotropy is not None
        self.assertEqual(pose.center, (28, 20.5))
        self.assertTrue(1 < pose.anisotropy < 1.2)
        self.assertIsNone(pose.angle_deg)
        self.assertIsNone(pose.long_axis)
        self.assertIsNone(pose.short_axis)
        self.assertIsNone(compute_grasp(pose))
        relaxed_pose = estimate_pose(mask, min_anisotropy=1)
        assert relaxed_pose is not None
        self.assertEqual(relaxed_pose.angle_deg, 0)

    def test_exact_circle_is_ambiguous_even_at_unit_threshold(self):
        mask = np.zeros((101, 121), dtype=np.uint8)
        cv.circle(mask, (54, 49), 30, 255, -1)
        pose = estimate_pose(mask, min_anisotropy=1)
        assert pose is not None
        self.assertEqual(pose.center, (54, 49))
        self.assertEqual(pose.anisotropy, 1)
        self.assertIsNone(pose.angle_deg)

    def test_fewer_than_two_pixels_are_underdetermined_and_line_has_an_axis(self):
        mask = np.zeros((25, 30), dtype=np.uint8)
        self.assertIsNone(estimate_pose(mask))
        mask[4, 12] = 255
        self.assertIsNone(estimate_pose(mask))
        mask[8, 16] = 255
        pose = estimate_pose(mask)
        assert pose is not None and pose.angle_deg is not None
        assert pose.short_min is not None and pose.short_max is not None
        self.assertEqual(pose.center, (14, 6))
        self.assertAlmostEqual(pose.angle_deg, 45)
        self.assertIsNone(pose.anisotropy)
        self.assertAlmostEqual(pose.short_max - pose.short_min, 0)

    def test_grasp_brackets_pixels_with_requested_clearance(self):
        mask = np.zeros((130, 170), dtype=np.uint8)
        cv.ellipse(mask, (91, 56), (41, 12), 147, 0, 360, 255, -1)
        pose = estimate_pose(mask)
        assert pose is not None and pose.angle_deg is not None
        assert pose.short_min is not None and pose.short_max is not None
        assert pose.short_axis is not None and pose.long_axis is not None
        grasp = compute_grasp(pose, padding=6.5, finger_length=27.5)
        assert grasp is not None
        self.assertAlmostEqual(grasp.closing_angle_deg, (pose.angle_deg + 90) % 180)
        self.assertAlmostEqual(grasp.opening_px, pose.short_max - pose.short_min + 13)
        for jaw, expected_offset in zip(
            grasp.fingers, (pose.short_min - 6.5, pose.short_max + 6.5)
        ):
            start, end = map(np.array, jaw)
            np.testing.assert_allclose(end - start, np.array(pose.long_axis) * 27.5)
            self.assertAlmostEqual(
                np.dot((start + end) / 2 - pose.center, pose.short_axis),
                expected_offset,
            )

    def test_draw_pose_omits_red_jaws_for_a_round_mask(self):
        mask = np.zeros((140, 180), dtype=np.uint8)
        cv.circle(mask, (75, 66), 20, 255, -1)
        image = np.zeros((*mask.shape, 3), dtype=np.uint8)
        pose = estimate_pose(mask)
        assert pose is not None
        draw_pose(image, mask, pose, compute_grasp(pose), label="1")
        self.assertTrue(np.any(image))
        self.assertFalse(np.any((image[:, :, 2] == 255) & (image[:, :, 1] == 0)))

    def test_nonfinite_or_invalid_sizes_are_rejected(self):
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[9:19, 12:35] = 255
        with self.assertRaisesRegex(ValueError, "min_anisotropy"):
            estimate_pose(mask, min_anisotropy=float("nan"))
        pose = estimate_pose(mask)
        assert pose is not None
        with self.assertRaisesRegex(ValueError, "padding"):
            compute_grasp(pose, padding=-1)
        with self.assertRaisesRegex(ValueError, "finger_length"):
            compute_grasp(pose, finger_length=float("inf"))

    def test_wrap_across_a_horizontal_axis(self):
        expected_offsets = (-1, 0, 1)
        for y_offset in expected_offsets:
            with self.subTest(y_offset=y_offset):
                mask = np.zeros((9, 2053), dtype=np.uint8)
                mask[4, 2] = mask[4 + y_offset, 2050] = 255
                pose = estimate_pose(mask)
                assert pose is not None and pose.angle_deg is not None
                expected = math.degrees(math.atan2(y_offset, 2048)) % 180
                self.assertAlmostEqual(pose.angle_deg, expected)

    def test_grasp_geometry_rejects_only_the_overflowing_padding(self):
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[9:19, 12:35] = 255
        pose = estimate_pose(mask)
        assert pose is not None
        grasp = compute_grasp(pose, padding=sys.float_info.max / 2)
        assert grasp is not None
        self.assertEqual(grasp.opening_px, sys.float_info.max)
        with self.assertRaisesRegex(ValueError, "floating-point range"):
            compute_grasp(pose, padding=sys.float_info.max)


if __name__ == "__main__":
    unittest.main()
