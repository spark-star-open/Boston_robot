#!/usr/bin/env python3
"""Draw a 3D cube and its perspective projection, optionally over a real image."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.calibrate_go_board import object_points as go_object_points
from calibration.detect_go_board import detect as detect_go_board

CUBE = np.array([[x, y, z] for z in (-1., 1.) for y in (-1., 1.) for x in (-1., 1.)], dtype=np.float64)
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if sum(CUBE[i] != CUBE[j]) == 1]


def draw_edges(image, points, color, offset=(0, 0), thickness=2):
    for a, b in EDGES:
        p = tuple(np.rint(points[a] + offset).astype(int))
        q = tuple(np.rint(points[b] + offset).astype(int))
        cv2.line(image, p, q, color, thickness, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, tuple(np.rint(point + offset).astype(int)), 2 * thickness, color, -1, cv2.LINE_AA)


def estimate_go_pose(frame, data, K, dist, cube_size=None):
    spacing = data.get('grid_spacing_mm', {})
    try:
        x, y = float(spacing['x']), float(spacing['y'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('calibration must contain positive finite grid_spacing_mm x and y') from exc
    if not np.isfinite([x, y]).all() or min(x, y) <= 0:
        raise ValueError('calibration must contain positive finite grid_spacing_mm x and y')
    orientation = data.get('axis_orientation')
    if orientation not in ('horizontal-x', 'horizontal-y'):
        raise ValueError('calibration axis_orientation must be horizontal-x or horizontal-y')
    size = 3 * min(x, y) if cube_size is None else cube_size
    if not np.isfinite(size) or size <= 0 or size > 18 * min(x, y):
        raise ValueError('--cube-size must be positive, finite, and fit within the board')
    points = detect_go_board(frame)
    if points is None:
        raise ValueError('Cannot find nine Go board star points in the image')
    obj = go_object_points(x, y, orientation)
    try:
        success, rotation, translation = cv2.solvePnP(obj, points, K, dist)
    except cv2.error as exc:
        raise ValueError(f'Could not estimate the Go board pose: {exc}') from exc
    if not success or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError('Could not estimate the Go board pose')
    R, _ = cv2.Rodrigues(rotation)
    board_camera = (R @ obj.T).T + translation.reshape(1, 3)
    camera_z = (-R.T @ translation.reshape(3, 1))[2, 0]
    if np.any(board_camera[:, 2] <= 0) or abs(camera_z) < 1e-9:
        raise ValueError('Invalid Go board pose: board must be in front of the camera')
    # The two axis conventions have opposite handedness in detector order.
    # Extrude toward the camera, regardless of which normal points at it.
    cube = CUBE.copy()
    cube[:, 0] = 6 * x + cube[:, 0] * size / 2
    cube[:, 1] = 6 * y + cube[:, 1] * size / 2
    cube[:, 2] = (cube[:, 2] + 1) * size / 2 * np.sign(camera_z)
    return cube, rotation, translation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', help='camera JSON produced by calibrate.py')
    parser.add_argument('--image', help='optional image from the calibrated camera')
    parser.add_argument('--translation', type=float, nargs=3, default=[0, 0, 5], metavar=('X', 'Y', 'Z'), help='world origin in camera coordinates')
    parser.add_argument('--rotation', type=float, nargs=3, default=[0, 0, 0], metavar=('RX', 'RY', 'RZ'), help='Rodrigues rotation vector in radians')
    parser.add_argument('--estimate-pose', action='store_true', help='estimate cube pose from a chessboard in --image (requires --calibration)')
    parser.add_argument('--estimate-go-pose', action='store_true', help='estimate pose from Go board star points (requires --calibration and --image)')
    parser.add_argument('--cols', type=int, help='number of inner chessboard corners per row (overrides calibration JSON)')
    parser.add_argument('--rows', type=int, help='number of inner chessboard corners per column (overrides calibration JSON)')
    parser.add_argument('--square-size', type=float, help='chessboard square side length (overrides calibration JSON)')
    parser.add_argument('--cube-size', type=float, help='cube side length in the same units as square size (default: one square)')
    parser.add_argument('--output', default='projection/cube_projection.png')
    args = parser.parse_args()
    if args.estimate_pose and args.estimate_go_pose:
        parser.error('--estimate-pose and --estimate-go-pose are mutually exclusive')
    if (args.estimate_pose or args.estimate_go_pose) and (not args.calibration or not args.image):
        parser.error('pose estimation requires both --calibration and --image')
    if args.calibration:
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        K = np.asarray(data['camera_matrix'], dtype=np.float64)
        dist = np.asarray(data['distortion_coefficients'], dtype=np.float64)
        width, height = data['image_width'], data['image_height']
    else:
        width, height = 640, 480
        K = np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]])
        dist = np.zeros(5)
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f'Cannot read image: {args.image}')
        if frame.shape[:2] != (height, width):
            raise SystemExit(f'Image must be {width}x{height}, matching the calibration (or default camera).')
    else:
        frame = np.full((height, width, 3), 250, np.uint8)
    cube = CUBE
    if args.estimate_go_pose:
        try:
            cube, rotation, translation = estimate_go_pose(frame, data, K, dist, args.cube_size)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print('Go star-point detections are candidates; inspect the overlay and verify board axis orientation.')
    elif args.estimate_pose:
        board = data.get('board_inner_corners', [None, None])
        if not isinstance(board, (list, tuple)) or len(board) != 2:
            board = [None, None]
        cols = args.cols if args.cols is not None else board[0]
        rows = args.rows if args.rows is not None else board[1]
        square_size = args.square_size if args.square_size is not None else data.get('square_size')
        if (not isinstance(cols, int) or isinstance(cols, bool) or cols < 2 or
                not isinstance(rows, int) or isinstance(rows, bool) or rows < 2):
            parser.error('valid chessboard inner-corner dimensions (at least 2 x 2) are required via calibration JSON or --cols and --rows')
        if not isinstance(square_size, (int, float)) or not np.isfinite(square_size) or square_size <= 0:
            parser.error('a positive finite square size is required via calibration JSON or --square-size')
        cube_size = args.cube_size if args.cube_size is not None else square_size
        if not np.isfinite(cube_size) or cube_size <= 0:
            parser.error('--cube-size must be positive and finite')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if not found:
            raise SystemExit(f'Cannot find a {cols}x{rows} inner-corner chessboard in {args.image}.')
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        object_points = np.zeros((cols * rows, 3), dtype=np.float32)
        object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
        try:
            success, rotation, translation = cv2.solvePnP(object_points, corners, K, dist)
        except cv2.error as exc:
            raise SystemExit(f'Could not estimate the chessboard pose: {exc}') from exc
        if not success:
            raise SystemExit('Could not estimate the chessboard pose.')
        # Board points lie on z=0; negative z points out of the visible board face.
        cube = (CUBE + np.array([1., 1., -1.])) * (cube_size / 2)
    else:
        rotation = np.asarray(args.rotation, dtype=np.float64)
        translation = np.asarray(args.translation, dtype=np.float64)
    R, _ = cv2.Rodrigues(rotation)
    camera_points = (R @ cube.T).T + translation.reshape(1, 3)
    if np.any(camera_points[:, 2] <= 0):
        raise SystemExit('All cube vertices must be in front of the camera (Z > 0).')
    projected, _ = cv2.projectPoints(cube, rotation, translation, K, dist)
    thickness = max(2, round(max(width, height) / 640 * 2)) if args.estimate_go_pose else 2
    draw_edges(frame, projected.reshape(-1, 2), (30, 70, 220), thickness=thickness)
    # An independent oblique drawing helps visualize the 3D cube.
    panel = np.full((height, 400, 3), 245, np.uint8)
    view = np.column_stack((CUBE[:, 0] * 70 + CUBE[:, 2] * 35 + 200,
                            CUBE[:, 1] * 70 - CUBE[:, 2] * 35 + height / 2))
    draw_edges(panel, view, (190, 90, 30))
    cv2.putText(panel, '3D cube (world)', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(frame, '2D camera projection', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 2, cv2.LINE_AA)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.hstack((panel, frame))):
        raise SystemExit(f'Cannot write {output}')
    print(f'Saved {output}')
    print('Projected pixel coordinates:\n', np.round(projected.reshape(-1, 2), 2))


if __name__ == '__main__':
    main()
