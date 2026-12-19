from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration.calibrate_go_board import object_points
from projection.project_cube import estimate_go_pose


class GoProjectionTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[900., 0, 640], [0, 900, 480], [0, 0, 1]])
        self.dist = np.zeros(5)
        self.frame = np.zeros((960, 1280, 3), dtype=np.uint8)
        self.data = {'grid_spacing_mm': {'x': 22, 'y': 23.7}}

    def test_synthetic_pose_both_orientations(self):
        base_R, _ = cv2.Rodrigues(np.array([0.1, -0.15, 0.02]))
        swap_axes = np.array([[0., 1, 0], [1, 0, 0], [0, 0, -1]])
        for orientation, expected_sign in [('horizontal-x', -1), ('horizontal-y', 1)]:
            with self.subTest(orientation=orientation):
                self.data['axis_orientation'] = orientation
                obj = object_points(22, 23.7, orientation)
                rotation, _ = cv2.Rodrigues(base_R if expected_sign < 0 else base_R @ swap_axes)
                image_points, _ = cv2.projectPoints(obj, rotation,
                                                      np.array([-130., -140., 900.]), self.K, self.dist)
                with patch('projection.project_cube.detect_go_board', return_value=image_points.reshape(9, 2)):
                    cube, rv, tv = estimate_go_pose(self.frame, self.data, self.K, self.dist)
                reprojected, _ = cv2.projectPoints(obj, rv, tv, self.K, self.dist)
                np.testing.assert_allclose(reprojected, image_points, atol=0.01)
                R, _ = cv2.Rodrigues(rv)
                camera_z = (-R.T @ tv.reshape(3, 1))[2, 0]
                self.assertEqual(np.sign(camera_z), expected_sign)
                self.assertGreater(np.max(cube[:, 2] * np.sign(camera_z)), 65)
                self.assertTrue(np.all(((R @ cube.T).T + tv.reshape(1, 3))[:, 2] > 0))
                np.testing.assert_allclose(cube[:, :2].mean(axis=0), [132, 142.2])

    def test_rejects_bad_metadata_missing_detection_and_size(self):
        with self.assertRaisesRegex(ValueError, 'axis_orientation'):
            estimate_go_pose(self.frame, self.data, self.K, self.dist)
        self.data['axis_orientation'] = 'horizontal-y'
        with self.assertRaisesRegex(ValueError, 'fit within the board'):
            estimate_go_pose(self.frame, self.data, self.K, self.dist, 1000)
        with patch('projection.project_cube.detect_go_board', return_value=None):
            with self.assertRaisesRegex(ValueError, 'Cannot find nine'):
                estimate_go_pose(self.frame, self.data, self.K, self.dist)

    def test_cli_requires_calibration_and_image(self):
        result = subprocess.run([sys.executable, str(ROOT / 'projection/project_cube.py'),
                                 '--estimate-go-pose'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires both --calibration and --image', result.stderr)


if __name__ == '__main__':
    unittest.main()
