#!/usr/bin/env python3
"""Summarize image sizes and probe for an alternating-color calibration board."""
import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import cv2


def audit(path, cols, rows, max_dimension):
    image = cv2.imread(path)
    if image is None:
        return {'file': path, 'readable': False}
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(width, height))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, _ = cv2.findChessboardCorners(
        gray, (cols, rows),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
    )
    return {'file': path, 'readable': True, 'image_width': width, 'image_height': height,
            'checkerboard_found_at_preview_resolution': bool(found)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, help='quoted image file glob')
    parser.add_argument('--cols', type=int, default=9, help='inner corners per row')
    parser.add_argument('--rows', type=int, default=6, help='inner corners per column')
    parser.add_argument('--max-dimension', type=int, default=1024, help='preview size used for the quick probe')
    parser.add_argument('--output', help='optional JSON report')
    args = parser.parse_args()
    if min(args.cols, args.rows) < 2 or args.max_dimension < 100:
        parser.error('board dimensions must be at least 2 and preview dimension at least 100')
    paths = sorted(glob.glob(args.images))
    if not paths:
        parser.error('no images match the supplied glob')
    views = [audit(path, args.cols, args.rows, args.max_dimension) for path in paths]
    sizes = Counter((v['image_width'], v['image_height']) for v in views if v['readable'])
    found = sum(v.get('checkerboard_found_at_preview_resolution', False) for v in views)
    result = {'board_inner_corners': [args.cols, args.rows], 'preview_max_dimension': args.max_dimension,
              'total_images': len(views), 'unreadable_images': sum(not v['readable'] for v in views),
              'checkerboard_found': found,
              'image_sizes': [{'width': w, 'height': h, 'count': count} for (w, h), count in sorted(sizes.items())],
              'views': views}
    print(f'{len(views)} images; {result["unreadable_images"]} unreadable; {found} quick checkerboard detections')
    for (w, h), count in sorted(sizes.items()):
        print(f'{w} x {h}: {count} images')
    print('Quick detection uses a downscaled image; a negative result is not definitive.')
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Saved {output}')


if __name__ == '__main__':
    main()
