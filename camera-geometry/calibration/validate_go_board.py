#!/usr/bin/env python3
"""Validate Go-board calibration using deterministic two-fold image holdout.

Pose for each predicted star point is fitted using the other eight points.
The held-out image contributes no points to its fold's camera calibration.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_go_board import object_points


def validate(report_path, width, height, x_spacing, y_spacing, orientation):
    if width <= 0 or height <= 0:
        raise ValueError('image dimensions must be positive')
    if not all(np.isfinite(s) and s > 0 for s in (x_spacing, y_spacing)):
        raise ValueError('grid spacings must be finite and positive')
    if orientation not in ('horizontal-x', 'horizontal-y'):
        raise ValueError('invalid axis orientation')
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if not isinstance(report, list):
        raise ValueError('report must be a list of detection records')
    views, skipped, seen = [], [], set()
    for record in report:
        if not isinstance(record, dict) or not isinstance(record.get('file'), str) or not record['file']:
            raise ValueError('each report record must have a file path')
        name, status = record['file'], record.get('status')
        if status in ('not_detected', 'unreadable'):
            skipped.append({'file': name, 'reason': status})
            continue
        if status != 'detected_needs_review':
            raise ValueError(f'unexpected status {status!r} for {name}')
        path = Path(name)
        if not path.is_absolute() and not path.exists():
            path = report_path.parent / path
        key = str(path.resolve())
        if key in seen:
            raise ValueError(f'duplicate detected image: {path}')
        seen.add(key)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'cannot read detected image: {path}')
        size = (image.shape[1], image.shape[0])
        if size != (width, height):
            skipped.append({'file': name, 'reason': 'different image size', 'image_size': list(size)})
            continue
        try:
            points = np.asarray(record['points_px'], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'invalid points for {path}') from exc
        if (points.shape != (9, 2) or not np.isfinite(points).all()
                or np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width)
                or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height)
                or len(np.unique(points, axis=0)) != 9):
            raise ValueError(f'invalid points for {path}: expected nine distinct finite points inside image')
        views.append((name, points))
    if len(views) < 6:
        raise ValueError(f'only {len(views)} usable views; two folds require at least 3 training views each')
    obj = object_points(x_spacing, y_spacing, orientation)
    folds, all_errors, fitted_errors = [], [], []
    for fold in range(2):
        training = [v for i, v in enumerate(views) if i % 2 != fold]
        heldout = [v for i, v in enumerate(views) if i % 2 == fold]
        rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
            [obj.copy() for _ in training], [p.reshape(-1, 1, 2) for _, p in training],
            (width, height), None, None)
        if (not all(np.isfinite(v).all() for v in (np.asarray(rms), matrix, dist, *rvecs, *tvecs))
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
            raise ValueError(f'fold {fold}: calibration returned invalid results')
        predictions = []
        for name, points in heldout:
            errors = []
            for index in range(9):
                mask = np.arange(9) != index
                ok, rv, tv = cv2.solvePnP(obj[mask], points[mask], matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok or not np.isfinite(rv).all() or not np.isfinite(tv).all():
                    raise ValueError(f'fold {fold}: pose failed for {name}, point {index}')
                projected, _ = cv2.projectPoints(obj[index:index+1], rv, tv, matrix, dist)
                error = float(np.linalg.norm(projected.reshape(2) - points[index]))
                if not np.isfinite(error):
                    raise ValueError(f'fold {fold}: non-finite prediction for {name}')
                errors.append(error)
            ok, rv, tv = cv2.solvePnP(obj, points, matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or not np.isfinite(rv).all() or not np.isfinite(tv).all():
                raise ValueError(f'fold {fold}: fitted pose failed for {name}')
            projected, _ = cv2.projectPoints(obj, rv, tv, matrix, dist)
            fitted = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - points) ** 2, axis=1))))
            if not np.isfinite(fitted):
                raise ValueError(f'fold {fold}: non-finite fitted error for {name}')
            all_errors.extend(errors)
            fitted_errors.append(fitted)
            predictions.append({'file': name, 'leave_one_star_out_errors_px': errors,
                                'leave_one_star_out_rms_px': float(np.sqrt(np.mean(np.square(errors)))),
                                'all_nine_fitted_pose_rms_px': fitted})
        folds.append({'fold': fold, 'training_files': [name for name, _ in training],
                      'heldout_count': len(heldout), 'training_count': len(training),
                      'training_rms_px': float(rms), 'camera_matrix': matrix.tolist(),
                      'distortion_coefficients': dist.ravel().tolist(),
                      'focal_length_px': {'fx': float(matrix[0, 0]), 'fy': float(matrix[1, 1])},
                      'heldout_views': predictions})
    return {'source_report': str(report_path), 'image_width': width, 'image_height': height,
            'grid_spacing_mm': {'x': x_spacing, 'y': y_spacing}, 'axis_orientation': orientation,
            'star_point_interval_intersections': 6, 'usable_view_count': len(views),
            'skipped_views': skipped, 'folds': folds,
            'heldout_point_count': len(all_errors),
            'leave_one_star_out_rms_px': float(np.sqrt(np.mean(np.square(all_errors)))),
            'all_nine_fitted_pose_rms_px': float(np.sqrt(np.mean(np.square(fitted_errors)))),
            'limitations': 'Similar training and held-out images limit generalization. Low prediction error does not establish camera matrix or distortion certainty; varied independent views and reviewed detections are needed.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--width', required=True, type=int)
    parser.add_argument('--height', required=True, type=int)
    parser.add_argument('--x-spacing-mm', required=True, type=float)
    parser.add_argument('--y-spacing-mm', required=True, type=float)
    parser.add_argument('--axis-orientation', required=True, choices=('horizontal-x', 'horizontal-y'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        result = validate(args.report, args.width, args.height, args.x_spacing_mm, args.y_spacing_mm, args.axis_orientation)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(f"Validated {result['usable_view_count']} views; leave-one-star-out RMS: {result['leave_one_star_out_rms_px']:.3f} px; saved {output}")


if __name__ == '__main__':
    main()
