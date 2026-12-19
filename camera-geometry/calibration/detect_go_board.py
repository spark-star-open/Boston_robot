#!/usr/bin/env python3
"""Detect the nine star points on a complete 19-line Go board; write visual checks."""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np


def order_quad(points):
    points = points.reshape(4, 2).astype(np.float32)
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def detect(image):
    height, width = image.shape[:2]
    scale = min(1.0, 1600 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        area = cv2.contourArea(quad)
        if len(quad) == 4 and cv2.isContourConvex(quad) and area > gray.size * 0.06:
            quads.append((area, order_quad(quad)))
    target = np.float32([[0, 0], [999, 0], [999, 999], [0, 999]])
    for _, quad in sorted(quads, key=lambda item: item[0], reverse=True)[:12]:
        H = cv2.getPerspectiveTransform(quad, target)
        warp = cv2.warpPerspective(gray, H, (1000, 1000))
        bw = cv2.adaptiveThreshold(warp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9)
        opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        detected = []
        for y in (197, 500, 803):
            for x in (197, 500, 803):
                x0, y0 = x - 65, y - 65
                patch = opened[y0:y+66, x0:x+66]
                count, labels, stats, centers = cv2.connectedComponentsWithStats(patch)
                candidates = []
                for idx in range(1, count):
                    left, top, w, h, area = stats[idx]
                    if 20 <= area <= 300 and 4 <= w <= 25 and 4 <= h <= 25 and 0.45 <= w / h <= 2:
                        cx, cy = centers[idx] + [x0, y0]
                        candidates.append((area, cx, cy))
                if not candidates:
                    break
                _, cx, cy = max(candidates)
                detected.append([cx, cy])
            else:
                continue
            break
        if len(detected) != 9:
            continue
        points = np.float32(detected).reshape(-1, 1, 2)
        points = cv2.perspectiveTransform(points, np.linalg.inv(H)).reshape(-1, 2) / scale
        return points
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, help='quoted glob of images')
    parser.add_argument('--output-dir', default='calibration/go-detections')
    args = parser.parse_args()
    paths = sorted(glob.glob(args.images))
    if not paths:
        parser.error('no images matched')
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    report = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            report.append({'file': path, 'status': 'unreadable'})
            continue
        points = detect(image)
        if points is None:
            print(f'No reliable 9-point detection: {path}')
            report.append({'file': path, 'status': 'not_detected'})
            continue
        scale = min(1, 1600 / max(image.shape[:2]))
        preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
        for i, point in enumerate(points):
            p = tuple(np.rint(point * scale).astype(int))
            cv2.circle(preview, p, 13, (0, 0, 255), 2)
            cv2.putText(preview, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
        output = folder / (Path(path).stem + '_detected.png')
        if not cv2.imwrite(str(output), preview):
            raise SystemExit(f'Cannot write {output}')
        report.append({'file': path, 'status': 'detected_needs_review', 'points_px': points.tolist(), 'preview': str(output)})
        print(f'Detected 9 candidate star points: {path} -> {output}')
    (folder / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{sum(r["status"] == "detected_needs_review" for r in report)} / {len(report)} detections; inspect all previews before using points.')


if __name__ == '__main__':
    main()
