#!/usr/bin/env python3
"""Calibrate from reviewed 3x3 Go-board star-point detections.

The report's points must be ordered image-top-left, row-major. Six board
intersections separate adjacent star points on a standard 19-line board.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def object_points(x_spacing, y_spacing, orientation):
    points = np.zeros((9, 3), dtype=np.float32)
    for row in range(3):
        for col in range(3):
            if orientation == 'horizontal-x':
                points[row * 3 + col, :2] = (col * 6 * x_spacing, row * 6 * y_spacing)
            else:
                points[row * 3 + col, :2] = (row * 6 * x_spacing, col * 6 * y_spacing)
    return points


def calibrate(report_path, width, height, x_spacing, y_spacing, orientation):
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
    obj = object_points(x_spacing, y_spacing, orientation)
    objects, points, used, skipped = [], [], [], []
    seen = set()
    for record in report:
        if not isinstance(record, dict) or not isinstance(record.get('file'), str) or not record['file']:
            raise ValueError('each report record must have a file path')
        status = record.get('status')
        if status in ('not_detected', 'unreadable'):
            skipped.append({'file': record['file'], 'reason': status})
            continue
        if status != 'detected_needs_review':
            raise ValueError(f"unexpected status {status!r} for {record['file']}")
        path = Path(record['file'])
        if not path.is_absolute() and not path.exists():
            path = report_path.parent / path
        key = str(path.resolve())
        if key in seen:
            raise ValueError(f'duplicate detected image: {path}')
        seen.add(key)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'cannot read detected image: {path}')
        actual_size = (image.shape[1], image.shape[0])
        if actual_size != (width, height):
            skipped.append({'file': record['file'], 'reason': 'different image size', 'image_size': list(actual_size)})
            continue
        try:
            p = np.asarray(record['points_px'], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'invalid points for {path}') from exc
        if (p.shape != (9, 2) or not np.isfinite(p).all()
                or np.any(p[:, 0] < 0) or np.any(p[:, 0] >= width)
                or np.any(p[:, 1] < 0) or np.any(p[:, 1] >= height)
                or len(np.unique(p, axis=0)) != 9):
            raise ValueError(f'invalid points for {path}: expected nine distinct finite points inside image')
        objects.append(obj.copy())
        points.append(p.reshape(-1, 1, 2))
        used.append(record['file'])
    if len(used) < 3:
        raise ValueError(f'only {len(used)} usable views of {width}x{height}; need at least 3 varied views')
    rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(objects, points, (width, height), None, None)
    if not all(np.isfinite(v).all() for v in (np.asarray(rms), matrix, dist, *rvecs, *tvecs)):
        raise ValueError('calibration returned non-finite results')
    views = []
    for name, o, p, rv, tv in zip(used, objects, points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(o, rv, tv, matrix, dist)
        error = float(np.sqrt(np.mean(np.sum((p - projected) ** 2, axis=2))))
        views.append({'file': name, 'rms_error_px': error, 'rotation_vector': rv.ravel().tolist(),
                      'translation_vector': tv.ravel().tolist()})
    return {'image_width': width, 'image_height': height, 'camera_matrix': matrix.tolist(),
            'distortion_coefficients': dist.ravel().tolist(), 'rms_reprojection_error_px': float(rms),
            'board': '19-line Go board, 3x3 star points', 'star_point_interval_intersections': 6,
            'grid_spacing_mm': {'x': x_spacing, 'y': y_spacing}, 'axis_orientation': orientation,
            'source_report': str(report_path), 'views': views, 'skipped_views': skipped,
            'note': 'Reviewed detections and varied poses are required; reprojection error alone does not guarantee accuracy.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, help='reviewed detection report JSON')
    parser.add_argument('--width', required=True, type=int, help='image width to calibrate')
    parser.add_argument('--height', required=True, type=int, help='image height to calibrate')
    parser.add_argument('--x-spacing-mm', required=True, type=float, help='adjacent grid-line spacing on board x axis')
    parser.add_argument('--y-spacing-mm', required=True, type=float, help='adjacent grid-line spacing on board y axis')
    parser.add_argument('--axis-orientation', required=True, choices=('horizontal-x', 'horizontal-y'),
                        help='board axis along image-horizontal star-point rows, for every selected view')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        result = calibrate(args.report, args.width, args.height, args.x_spacing_mm, args.y_spacing_mm, args.axis_orientation)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(f"Used {len(result['views'])} views; skipped {len(result['skipped_views'])}; RMS reprojection error: {result['rms_reprojection_error_px']:.3f} px")
    print('Reprojection error alone does not guarantee calibration accuracy.')
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
