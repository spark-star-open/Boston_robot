import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np

module_path = Path(__file__).resolve().parents[1] / 'calibration' / 'detect_go_board.py'
spec = importlib.util.spec_from_file_location('detect_go_board', module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GoDetectionTests(unittest.TestCase):
    def test_blank_image_is_rejected(self):
        self.assertIsNone(module.detect(np.full((900, 900, 3), 255, np.uint8)))

    def test_nine_star_points_on_synthetic_board(self):
        image = np.full((1000, 1000, 3), 190, np.uint8)
        cv2.rectangle(image, (50, 50), (950, 950), (240, 240, 240), -1)
        cv2.rectangle(image, (50, 50), (950, 950), (0, 0, 0), 3)
        for i in range(19):
            xy = 80 + i * 46
            cv2.line(image, (xy, 80), (xy, 908), (0, 0, 0), 2)
            cv2.line(image, (80, xy), (908, xy), (0, 0, 0), 2)
        for y in (218, 494, 770):
            for x in (218, 494, 770):
                cv2.circle(image, (x, y), 7, (0, 0, 0), -1)
        points = module.detect(image)
        self.assertIsNotNone(points)
        expected = np.array([(x, y) for y in (218, 494, 770) for x in (218, 494, 770)])
        self.assertLess(np.max(np.linalg.norm(points - expected, axis=1)), 5)


if __name__ == '__main__':
    unittest.main()
