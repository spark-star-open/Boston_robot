import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'calibration'))
from calibrate_go_board import calibrate, object_points


class GoCalibrationTests(unittest.TestCase):
    def make_report(self, folder, orientation):
        matrix = np.array([[1000., 0., 640.], [0., 1020., 480.], [0., 0., 1.]])
        obj = object_points(22, 23.7, orientation)
        records = []
        poses = [([.1, .15, .02], [-130, -145, 900]),
                 ([-.2, .12, -.1], [-150, -130, 880]),
                 ([.22, -.2, .12], [-110, -140, 950]),
                 ([-.15, -.27, .05], [-140, -120, 1000]),
                 ([.3, .1, -.08], [-110, -150, 920]),
                 ([.05, -.3, -.15], [-140, -150, 850]),
                 ([-.28, .25, .09], [-130, -115, 990]),
                 ([.18, .28, .16], [-150, -140, 960])]
        for i, (rv, tv) in enumerate(poses):
            path = folder / f'{i}.png'
            cv2.imwrite(str(path), np.zeros((960, 1280), np.uint8))
            p, _ = cv2.projectPoints(obj, np.array(rv, dtype=float), np.array(tv, dtype=float), matrix, np.zeros(5))
            records.append({'file': str(path), 'status': 'detected_needs_review', 'points_px': p.reshape(-1, 2).tolist()})
        report = folder / 'report.json'
        report.write_text(json.dumps(records))
        return report, records, matrix

    def test_recovers_intrinsics_for_both_axis_orientations(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for orientation in ('horizontal-x', 'horizontal-y'):
                report, records, matrix = self.make_report(folder, orientation)
                other = folder / 'other.png'
                cv2.imwrite(str(other), np.zeros((400, 600), np.uint8))
                records.append({'file': str(other), 'status': 'detected_needs_review', 'points_px': []})
                records.append({'file': 'missing.png', 'status': 'not_detected'})
                report.write_text(json.dumps(records))
                result = calibrate(report, 1280, 960, 22, 23.7, orientation)
                np.testing.assert_allclose(np.asarray(result['camera_matrix']), matrix, atol=1.0)
                self.assertLess(result['rms_reprojection_error_px'], .01)
                self.assertEqual(len(result['views']), 8)
                self.assertEqual(len(result['skipped_views']), 2)
                self.assertEqual(result['grid_spacing_mm'], {'x': 22, 'y': 23.7})
                self.assertEqual(len(result['views'][0]['translation_vector']), 3)

    def test_invalid_data_and_missing_images_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            report, records, _ = self.make_report(Path(temp), 'horizontal-x')
            with self.assertRaisesRegex(ValueError, 'positive'):
                calibrate(report, 1280, 960, 0, 23.7, 'horizontal-x')
            records[0]['points_px'][0] = [float('nan'), 1]
            report.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, 'invalid points'):
                calibrate(report, 1280, 960, 22, 23.7, 'horizontal-x')
            records[0]['status'] = 'unrecognized'
            report.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, 'unexpected status'):
                calibrate(report, 1280, 960, 22, 23.7, 'horizontal-x')
            records[0]['status'] = 'detected_needs_review'
            records[0]['file'] = str(Path(temp) / 'missing.png')
            report.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, 'cannot read'):
                calibrate(report, 1280, 960, 22, 23.7, 'horizontal-x')
            with self.assertRaisesRegex(ValueError, 'at least 3'):
                calibrate(self.make_empty_report(Path(temp)), 100, 100, 22, 23.7, 'horizontal-x')

    @staticmethod
    def make_empty_report(folder):
        report = folder / 'empty.json'
        report.write_text('[]')
        return report

    def test_cli_requires_explicit_orientation(self):
        script = Path(__file__).resolve().parents[1] / 'calibration' / 'calibrate_go_board.py'
        result = subprocess.run([sys.executable, str(script), '--report', 'missing', '--width', '1280',
                                 '--height', '960', '--x-spacing-mm', '22', '--y-spacing-mm', '23.7',
                                 '--output', 'camera.json'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--axis-orientation', result.stderr)


if __name__ == '__main__':
    unittest.main()
