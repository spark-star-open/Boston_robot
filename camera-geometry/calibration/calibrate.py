#!/usr/bin/env python3
"""Generate a chessboard, capture views, or calibrate a camera with OpenCV."""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pattern = commands.add_parser('pattern', help='generate a printable chessboard PNG')
    pattern.add_argument('--cols', type=int, default=9, help='inner corners per row')
    pattern.add_argument('--rows', type=int, default=6, help='inner corners per column')
    pattern.add_argument('--square-pixels', type=int, default=120)
    pattern.add_argument('--output', default='calibration/chessboard.png')
    capture = commands.add_parser('capture', help='press Space to save, Q to quit')
    capture.add_argument('--camera', type=int, default=0)
    capture.add_argument('--output-dir', default='calibration/images')
    calibrate = commands.add_parser('calibrate', help='estimate camera parameters from images')
    calibrate.add_argument('--images', default='calibration/images/*', help='quoted file glob')
    calibrate.add_argument('--cols', type=int, default=9)
    calibrate.add_argument('--rows', type=int, default=6)
    calibrate.add_argument('--square-size', type=float, default=1.0, help='physical square side length; units are arbitrary')
    calibrate.add_argument('--output', default='calibration/camera.json')
    args = parser.parse_args()
    if args.command == 'pattern':
        if min(args.cols, args.rows, args.square_pixels) <= 0:
            parser.error('dimensions must be positive')
        s = args.square_pixels
        board = np.full(((args.rows + 3)*s, (args.cols + 3)*s), 255, np.uint8)
        for y in range(args.rows + 1):
            for x in range(args.cols + 1):
                if (x + y) % 2 == 0:
                    board[(y+1)*s:(y+2)*s, (x+1)*s:(x+2)*s] = 0
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(args.output, board):
            raise SystemExit('Could not write chessboard')
        print(f'Saved {args.output} ({args.cols} x {args.rows} inner corners)')
    elif args.command == 'capture':
        folder = Path(args.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        cam = cv2.VideoCapture(args.camera)
        if not cam.isOpened():
            raise SystemExit('Could not open camera. Check camera index and permissions.')
        print('Space: save frame; Q or Esc: quit')
        try:
            while True:
                ok, frame = cam.read()
                if not ok:
                    raise RuntimeError('Could not read camera frame')
                cv2.imshow('Capture chessboard', frame)
                key = cv2.waitKey(1) & 255
                if key == 32:
                    i = 1
                    while (folder / f'view_{i:03d}.png').exists():
                        i += 1
                    path = folder / f'view_{i:03d}.png'
                    if not cv2.imwrite(str(path), frame):
                        raise RuntimeError(f'Could not save {path}')
                    print(f'Saved {path}')
                elif key in (27, ord('q')):
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()
    else:
        if min(args.cols, args.rows) < 2 or not np.isfinite(args.square_size) or args.square_size <= 0:
            parser.error('board dimensions must be at least 2 and square size must be positive')
        paths = sorted(glob.glob(args.images))
        if not paths:
            raise SystemExit(f'No images match {args.images!r}')
        obj = np.zeros((args.cols * args.rows, 3), np.float32)
        obj[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_size
        objects, points, used = [], [], []
        size = None
        for path in paths:
            image = cv2.imread(path)
            if image is None:
                print(f'Skipping unreadable file: {path}')
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            current_size = (gray.shape[1], gray.shape[0])
            if size is not None and current_size != size:
                print(f'Skipping different image size: {path}')
                continue
            found, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows))
            if not found:
                print(f'Chessboard not found: {path}')
                continue
            size = current_size
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            objects.append(obj.copy()); points.append(corners); used.append(path)
        if len(used) < 3:
            raise SystemExit(f'Only {len(used)} usable views; need at least 3, preferably 10–20 varied views.')
        rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(objects, points, size, None, None)
        errors = []
        for o, p, rv, tv in zip(objects, points, rvecs, tvecs):
            projected, _ = cv2.projectPoints(o, rv, tv, matrix, dist)
            errors.append(float(np.sqrt(np.mean(np.sum((p - projected) ** 2, axis=2)))))
        result = {'image_width': size[0], 'image_height': size[1], 'camera_matrix': matrix.tolist(),
                  'distortion_coefficients': dist.ravel().tolist(), 'rms_reprojection_error_px': float(rms),
                  'board_inner_corners': [args.cols, args.rows], 'square_size': args.square_size,
                  'views': [{'file': p, 'rms_error_px': e,
                             'rotation_vector': rv.ravel().tolist(),
                             'translation_vector': tv.ravel().tolist()}
                            for p, e, rv, tv in zip(used, errors, rvecs, tvecs)]}
        output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f'Used {len(used)} views; RMS reprojection error: {rms:.3f} px')
        print(f'fx={matrix[0,0]:.3f}, fy={matrix[1,1]:.3f}, cx={matrix[0,2]:.3f}, cy={matrix[1,2]:.3f}')
        print(f'Saved {output}')


if __name__ == '__main__':
    main()
