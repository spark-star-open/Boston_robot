import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ProjectionTests(unittest.TestCase):
    def test_estimated_pose_draws_cube_on_chessboard_and_rejects_blank(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            pattern = folder / 'board.png'
            gen = subprocess.run([sys.executable, str(ROOT / 'calibration/calibrate.py'), 'pattern',
                                  '--square-pixels', '60', '--output', str(pattern)], capture_output=True, text=True)
            self.assertEqual(gen.returncode, 0, gen.stderr)
            board = cv2.imread(str(pattern))
            h, w = board.shape[:2]
            camera = folder / 'camera.json'
            camera.write_text(json.dumps({'image_width': w, 'image_height': h,
                'camera_matrix': [[1000, 0, w / 2], [0, 1000, h / 2], [0, 0, 1]],
                'distortion_coefficients': [0, 0, 0, 0, 0],
                'board_inner_corners': [9, 6], 'square_size': 1}))
            output = folder / 'result.png'
            command = [sys.executable, str(ROOT / 'projection/project_cube.py'),
                       '--calibration', str(camera), '--image', str(pattern),
                       '--estimate-pose', '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            overlay = cv2.imread(str(output))[:, 400:]
            red = (overlay[:, :, 2] > 150) & (overlay[:, :, 1] < 120) & (overlay[:, :, 0] < 120)
            self.assertGreater(np.count_nonzero(red), 100)
            cv2.imwrite(str(pattern), np.full_like(board, 255))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Cannot find', result.stderr)


if __name__ == '__main__':
    unittest.main()
