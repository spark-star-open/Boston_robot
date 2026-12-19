import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'calibration' / 'undistort.py'


class UndistortTests(unittest.TestCase):
    def test_corrected_calibration_and_resolution_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            camera = folder / 'camera.json'
            camera.write_text(json.dumps({'image_width': 320, 'image_height': 240,
                'camera_matrix': [[260, 0, 160], [0, 265, 120], [0, 0, 1]],
                'distortion_coefficients': [-0.2, 0.03, 0, 0, 0],
                'board_inner_corners': [9, 6], 'square_size': 25,
                'grid_spacing_mm': {'x': 22, 'y': 23.7}, 'axis_orientation': 'horizontal-x'}))
            image = folder / 'image.png'
            cv2.imwrite(str(image), np.full((240, 320, 3), 180, np.uint8))
            output, parameters = folder / 'out.png', folder / 'new.json'
            command = [sys.executable, str(SCRIPT), '--calibration', str(camera),
                       '--image', str(image), '--output', str(output), '--output-calibration', str(parameters)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(cv2.imread(str(output)).shape[:2], (240, 320))
            corrected = json.loads(parameters.read_text())
            self.assertEqual(corrected['distortion_coefficients'], [0.0] * 5)
            self.assertEqual(corrected['board_inner_corners'], [9, 6])
            self.assertEqual(corrected['grid_spacing_mm'], {'x': 22, 'y': 23.7})
            self.assertEqual(corrected['axis_orientation'], 'horizontal-x')
            expected, _ = cv2.getOptimalNewCameraMatrix(
                np.array([[260., 0, 160], [0, 265, 120], [0, 0, 1]]),
                np.array([-0.2, 0.03, 0, 0, 0]), (320, 240), 0, (320, 240))
            np.testing.assert_allclose(corrected['camera_matrix'], expected)
            cv2.imwrite(str(image), np.zeros((100, 100, 3), np.uint8))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('matching the calibration', result.stderr)


if __name__ == '__main__':
    unittest.main()
