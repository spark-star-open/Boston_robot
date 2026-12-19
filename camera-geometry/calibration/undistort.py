#!/usr/bin/env python3
"""Correct a calibrated image and optionally save its new camera parameters."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', required=True, help='camera JSON produced by calibrate.py')
    parser.add_argument('--image', required=True, help='input image matching the calibration resolution')
    parser.add_argument('--output', required=True, help='corrected image path')
    parser.add_argument('--output-calibration', help='optional camera JSON for the corrected image')
    parser.add_argument('--alpha', type=float, default=0, help='field-of-view tradeoff between 0 and 1')
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must be between 0 and 1')
    try:
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        width, height = int(data['image_width']), int(data['image_height'])
        matrix = np.asarray(data['camera_matrix'], dtype=np.float64)
        distortion = np.asarray(data['distortion_coefficients'], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
            raise ValueError('invalid camera matrix or distortion coefficients')
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f'cannot load calibration: {error}')
    image = cv2.imread(args.image)
    if image is None:
        parser.error(f'cannot read image: {args.image}')
    if image.shape[:2] != (height, width):
        parser.error(f'image must be {width}x{height}, matching the calibration')
    new_matrix, roi = cv2.getOptimalNewCameraMatrix(matrix, distortion, (width, height), args.alpha, (width, height))
    corrected = cv2.undistort(image, matrix, distortion, None, new_matrix)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), corrected):
        parser.error(f'cannot write image: {output}')
    if args.output_calibration:
        result = {'image_width': width, 'image_height': height,
                  'camera_matrix': new_matrix.tolist(), 'distortion_coefficients': [0.0] * 5,
                  'source_calibration': args.calibration, 'undistortion_alpha': args.alpha,
                  'valid_roi_xywh': [int(v) for v in roi]}
        for key in ('board_inner_corners', 'square_size', 'board', 'grid_spacing_mm',
                    'axis_orientation', 'star_point_interval_intersections'):
            if key in data:
                result[key] = data[key]
        out_cal = Path(args.output_calibration)
        out_cal.parent.mkdir(parents=True, exist_ok=True)
        out_cal.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(f'Saved corrected-image parameters to {out_cal}')
    print(f'Saved {output}; valid region (x, y, width, height): {tuple(roi)}')


if __name__ == '__main__':
    main()
