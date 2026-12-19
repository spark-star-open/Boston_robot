import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIBRATE = ROOT / 'calibration' / 'calibrate.py'
AUDIT = ROOT / 'calibration' / 'audit_images.py'


def run(script, *args):
    return subprocess.run([sys.executable, str(script), *map(str, args)],
                          capture_output=True, text=True)


def checkerboard(square=40, cols=9, rows=6):
    board = np.full(((rows + 3) * square, (cols + 3) * square), 255, np.uint8)
    for y in range(rows + 1):
        for x in range(cols + 1):
            if (x + y) % 2 == 0:
                board[(y + 1) * square:(y + 2) * square,
                      (x + 1) * square:(x + 2) * square] = 0
    return board


class CalibrationCliTests(unittest.TestCase):
    def test_pattern_dimensions_and_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'nested' / 'board.png'
            result = run(CALIBRATE, 'pattern', '--cols', 7, '--rows', 5,
                         '--square-pixels', 32, '--output', output)
            self.assertEqual(result.returncode, 0, result.stderr)
            image = cv2.imread(str(output), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(image.shape, (8 * 32, 10 * 32))
            self.assertTrue(cv2.findChessboardCorners(image, (7, 5))[0])
            self.assertEqual(int(image[0, 0]), 255)
            self.assertEqual(int(image[32, 32]), 0)

    def test_calibration_uses_detectable_views_and_skips_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            board = checkerboard()
            height, width = board.shape
            source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            targets = [source, np.float32([[10, 5], [width-15, 10], [width-5, height-8], [5, height-15]]),
                       np.float32([[15, 15], [width-5, 5], [width-15, height-5], [5, height-10]])]
            for index, target in enumerate(targets):
                transform = cv2.getPerspectiveTransform(source, target)
                view = cv2.warpPerspective(board, transform, (width, height), borderValue=255)
                self.assertTrue(cv2.imwrite(str(folder / f'{index}.png'), view))
            cv2.imwrite(str(folder / 'blank.png'), np.full_like(board, 255))
            cv2.imwrite(str(folder / 'different.png'), np.full((100, 100), 255, np.uint8))
            (folder / 'unreadable.png').write_bytes(b'not an image')
            output = folder / 'result' / 'camera.json'
            result = run(CALIBRATE, 'calibrate', '--images', folder / '*.png',
                         '--square-size', 25, '--output', output)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            data = json.loads(output.read_text())
            self.assertEqual((data['image_width'], data['image_height']), (width, height))
            self.assertEqual(data['board_inner_corners'], [9, 6])
            self.assertEqual(data['square_size'], 25)
            self.assertEqual(len(data['views']), 3)
            for view in data['views']:
                self.assertEqual(len(view['rotation_vector']), 3)
                self.assertEqual(len(view['translation_vector']), 3)
                self.assertTrue(np.isfinite(view['translation_vector']).all())
            self.assertTrue(np.isfinite(data['rms_reprojection_error_px']))
            self.assertEqual(np.asarray(data['camera_matrix']).shape, (3, 3))
            self.assertIn('Chessboard not found', result.stdout)
            self.assertIn('Skipping different image size', result.stdout)
            self.assertIn('Skipping unreadable file', result.stdout)

    def test_calibration_rejects_invalid_inputs_and_too_few_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for args, message in [
                (('pattern', '--square-pixels', 0), 'dimensions must be positive'),
                (('calibrate', '--cols', 1), 'board dimensions must be at least 2'),
                (('calibrate', '--square-size', 0), 'square size must be positive'),
                (('calibrate', '--images', folder / '*.png'), 'No images match'),
            ]:
                with self.subTest(args=args):
                    result = run(CALIBRATE, *args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
            cv2.imwrite(str(folder / 'view.png'), checkerboard())
            output = folder / 'camera.json'
            result = run(CALIBRATE, 'calibrate', '--images', folder / '*.png', '--output', output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Only 1 usable views', result.stderr)
            self.assertFalse(output.exists())


class PhotoAuditCliTests(unittest.TestCase):
    def test_report_detects_board_and_counts_sizes_and_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            board = checkerboard()
            height, width = board.shape
            cv2.imwrite(str(folder / 'board.png'), board)
            cv2.imwrite(str(folder / 'blank.png'), np.full((120, 160), 255, np.uint8))
            (folder / 'broken.png').write_bytes(b'not an image')
            output = folder / 'nested' / 'audit.json'
            result = run(AUDIT, '--images', folder / '*.png', '--max-dimension', 240, '--output', output)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(output.read_text())
            self.assertEqual(data['total_images'], 3)
            self.assertEqual(data['unreadable_images'], 1)
            self.assertEqual(data['checkerboard_found'], 1)
            self.assertEqual(data['preview_max_dimension'], 240)
            self.assertEqual(data['board_inner_corners'], [9, 6])
            self.assertEqual(data['image_sizes'], [{'width': 160, 'height': 120, 'count': 1},
                                                   {'width': width, 'height': height, 'count': 1}])
            views = {Path(view['file']).name: view for view in data['views']}
            self.assertTrue(views['board.png']['checkerboard_found_at_preview_resolution'])
            self.assertFalse(views['blank.png']['checkerboard_found_at_preview_resolution'])
            self.assertFalse(views['broken.png']['readable'])

    def test_audit_rejects_invalid_options_and_missing_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            glob = Path(tmp) / '*.png'
            for args, message in [
                (('--images', glob, '--cols', 1), 'board dimensions must be at least 2'),
                (('--images', glob, '--max-dimension', 99), 'preview dimension at least 100'),
                (('--images', glob), 'no images match'),
            ]:
                with self.subTest(args=args):
                    result = run(AUDIT, *args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)


if __name__ == '__main__':
    unittest.main()
