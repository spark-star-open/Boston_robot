import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import test_go_calibration as go_fixtures
from validate_go_board import validate


class GoValidationTests(unittest.TestCase):
    def test_known_camera_and_non_square_spacing_without_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            for orientation in ('horizontal-x', 'horizontal-y'):
                report, records, matrix = go_fixtures.GoCalibrationTests().make_report(Path(temp), orientation)
                original_calibrate = cv2.calibrateCamera
                original_solve = cv2.solvePnP
                with patch('validate_go_board.cv2.calibrateCamera', wraps=original_calibrate) as calibration, \
                     patch('validate_go_board.cv2.solvePnP', wraps=original_solve) as pose:
                    result = validate(report, 1280, 960, 22, 23.7, orientation)
                self.assertEqual(result['heldout_point_count'], 72)
                self.assertLess(result['leave_one_star_out_rms_px'], .01)
                self.assertLess(result['all_nine_fitted_pose_rms_px'], .01)
                for fold_index, fold in enumerate(result['folds']):
                    self.assertEqual(fold['training_files'], [r['file'] for r in records[1-fold_index::2]])
                    self.assertEqual([v['file'] for v in fold['heldout_views']],
                                     [r['file'] for r in records[fold_index::2]])
                    trained = calibration.call_args_list[fold_index].args[1]
                    for actual, record in zip(trained, records[1-fold_index::2]):
                        np.testing.assert_allclose(actual.reshape(9, 2), record['points_px'], atol=1e-4)
                    np.testing.assert_allclose(np.asarray(fold['camera_matrix']), matrix, atol=2)
                for fold_index in range(2):
                    for view_index, record in enumerate(records[fold_index::2]):
                        calls = pose.call_args_list[(fold_index * 4 + view_index) * 10:][:10]
                        points = np.asarray(record['points_px'])
                        for point_index, call in enumerate(calls[:9]):
                            np.testing.assert_allclose(call.args[1], np.delete(points, point_index, axis=0), atol=1e-4)
                        self.assertEqual(len(calls[9].args[1]), 9)
                self.assertEqual(sum(len(c.args[0]) == 8 for c in pose.call_args_list), 72)
                self.assertEqual(result['grid_spacing_mm'], {'x': 22, 'y': 23.7})

    def test_bad_data_and_insufficient_views_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            report, records, _ = go_fixtures.GoCalibrationTests().make_report(Path(temp), 'horizontal-x')
            report.write_text(json.dumps(records[:5]))
            with self.assertRaisesRegex(ValueError, 'at least 3 training'):
                validate(report, 1280, 960, 22, 23.7, 'horizontal-x')
            records[0]['points_px'][0][0] = float('nan')
            report.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, 'invalid points'):
                validate(report, 1280, 960, 22, 23.7, 'horizontal-x')

    def test_skipped_views_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            report, records, _ = go_fixtures.GoCalibrationTests().make_report(Path(temp), 'horizontal-x')
            records.append({'file': 'missing.jpg', 'status': 'not_detected'})
            report.write_text(json.dumps(records))
            result = validate(report, 1280, 960, 22, 23.7, 'horizontal-x')
            self.assertEqual(result['skipped_views'], [{'file': 'missing.jpg', 'reason': 'not_detected'}])


if __name__ == '__main__':
    unittest.main()
