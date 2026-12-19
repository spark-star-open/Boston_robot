import unittest

import cv2 as cv
import numpy as np

from track1.grasp_check import check_grasp
from track1.pipeline import analyze_instances, render_results
from track1.pose import compute_grasp, estimate_pose
from track1.segmentation import InstanceMask


class GraspCheckTests(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros((100, 100), dtype=np.uint8)
        self.target[40:60, 25:75] = 255

    def check(self, target, *, padding=6.0, neighbor_mask=None, finger_thickness=3.0):
        pose = estimate_pose(target)
        assert pose is not None
        return check_grasp(
            target,
            pose,
            compute_grasp(pose, padding=padding),
            neighbor_mask=neighbor_mask,
            finger_thickness=finger_thickness,
        )

    def test_axis_parallel_rectangle_has_two_exterior_pixel_cell_contacts(self):
        result = self.check(self.target)
        self.assertTrue(result.feasible)
        self.assertEqual(result.reasons, ())
        self.assertEqual(result.contacts, ((49.5, 39.5), (49.5, 59.5)))
        self.assertEqual(result.finger_thickness_px, 3.0)

    def test_rotation_preserves_feasibility_per_image_plane(self):
        target = np.zeros((150, 150), dtype=np.uint8)
        points = cv.boxPoints(((75.0, 75.0), (82.0, 24.0), 45.0))
        cv.fillConvexPoly(target, np.rint(points).astype(np.int32), 255)
        result = self.check(target)
        self.assertTrue(result.feasible)
        assert result.contacts is not None
        np.testing.assert_allclose(
            np.mean(result.contacts, axis=0), (75.0, 75.0), atol=0.5
        )

    def test_gap_with_no_centerline_contacts_rejects_disconnected_target(self):
        target = np.zeros_like(self.target)
        target[46:55, 20:37] = 255
        target[46:55, 64:81] = 255
        result = self.check(target)
        self.assertFalse(result.feasible)
        self.assertEqual(result.reasons, ("missing_opposing_contacts",))
        self.assertIsNone(result.contacts)

    def test_off_center_lip_blocks_access_to_centerline_contact(self):
        target = self.target.copy()
        target[25:40, 54:56] = 255
        result = self.check(target)
        self.assertFalse(result.feasible)
        self.assertEqual(result.reasons, ("target_blocks_contact",))
        self.assertIsNotNone(result.contacts)

    def test_finger_body_can_cross_border_when_inner_face_is_in_bounds(self):
        target = np.zeros_like(self.target)
        target[6:16, 25:75] = 255
        too_thick = self.check(target, padding=4)
        self.assertFalse(too_thick.feasible)
        self.assertEqual(too_thick.reasons, ("finger_out_of_bounds",))
        self.assertTrue(self.check(target, padding=4, finger_thickness=1).feasible)

    def test_neighbor_between_open_finger_and_contact_blocks_closing(self):
        neighbor = np.zeros_like(self.target)
        neighbor[37, 46:52] = 255
        result = self.check(self.target, neighbor_mask=neighbor)
        self.assertFalse(result.feasible)
        self.assertEqual(result.reasons, ("neighbor_collision",))
        self.assertIsNotNone(result.contacts)

    def test_neighbor_clear_of_finger_span_does_not_block_closing(self):
        neighbor = np.zeros_like(self.target)
        neighbor[37, 80:86] = 255
        self.assertTrue(self.check(self.target, neighbor_mask=neighbor).feasible)

    def test_shared_pixels_with_other_instance_are_not_removed_from_occupancy(self):
        neighbor = np.zeros_like(self.target)
        neighbor[40:42, 46:52] = 255
        objects = analyze_instances(
            [InstanceMask(self.target), InstanceMask(neighbor)], padding=6
        )
        result = objects[0]
        self.assertIsNotNone(result.pose)
        self.assertIsNone(result.grasp)
        self.assertEqual(result.grasp_check.reasons, ("neighbor_collision",))
        self.assertEqual(len(objects), 2)

        overlay, union = render_results(np.zeros((100, 100, 3), np.uint8), objects[:1])
        np.testing.assert_array_equal(union, self.target)
        self.assertFalse(np.any((overlay[:, :, 2] > 160) & (overlay[:, :, 1] < 70)))

    def test_pipeline_rejects_broadcastable_mismatched_shapes(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            analyze_instances(
                [InstanceMask(self.target), InstanceMask(self.target[:1])]
            )

    def test_no_pose_and_unstable_axis_get_distinct_reasons(self):
        empty = np.zeros_like(self.target)
        self.assertEqual(check_grasp(empty, None, None).reasons, ("pose_unavailable",))
        square = empty.copy()
        square[40:60, 30:50] = 255
        self.assertEqual(self.check(square).reasons, ("axis_unavailable",))

    def test_reject_invalid_thickness_or_different_neighbor_shape(self):
        for thickness in (0, -1, float("inf")):
            with (
                self.subTest(thickness=thickness),
                self.assertRaisesRegex(ValueError, "finger thickness"),
            ):
                self.check(self.target, finger_thickness=thickness)
        with self.assertRaisesRegex(ValueError, "same shape"):
            self.check(self.target, neighbor_mask=self.target[:, :-1])
