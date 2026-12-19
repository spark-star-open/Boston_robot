"""Estimate object axes and parallel-jaw geometry in image pixels."""

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np

Point = tuple[float, float]
Finger = tuple[Point, Point]


@dataclass(frozen=True)
class Pose2D:
    """Image-plane PCA. Anisotropy is None when the minor variance is zero."""

    center: Point
    long_axis: Point | None
    short_axis: Point | None
    angle_deg: float | None
    anisotropy: float | None
    short_min: float | None
    short_max: float | None


@dataclass(frozen=True)
class Grasp2D:
    """Finger endpoint pairs, jaw separation in pixels, and closing-axis angle."""

    fingers: tuple[Finger, Finger]
    opening_px: float
    closing_angle_deg: float


def estimate_pose(mask: np.ndarray, *, min_anisotropy: float = 1.2) -> Pose2D | None:
    """Compute PCA over all visible foreground pixels, including disconnected regions."""
    if mask.ndim != 2:
        raise ValueError("pose estimation requires a two-dimensional mask")
    if not math.isfinite(min_anisotropy) or min_anisotropy < 1:
        raise ValueError("min_anisotropy must be finite and at least 1")

    rows, columns = np.nonzero(mask)
    if len(rows) < 2:
        return None

    center = (float(columns.mean()), float(rows.mean()))
    x = columns - center[0]
    y = rows - center[1]
    xy = float(x @ y)
    covariance = np.array([[x @ x, xy], [xy, y @ y]]) / len(rows)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    minor, major = map(float, eigenvalues)
    tolerance = 8 * np.finfo(float).eps * major
    ratio = major / minor if minor > tolerance else None
    if major - minor <= tolerance or (ratio is not None and ratio < min_anisotropy):
        return Pose2D(center, None, None, None, ratio, None, None)

    long_x, long_y = map(float, eigenvectors[:, 1])
    if long_y < 0 or (long_y == 0 and long_x < 0):
        long_x, long_y = -long_x, -long_y
    angle = math.degrees(math.atan2(long_y, long_x))
    if angle >= 180.0:  # A tiny positive y can still round atan2 to pi.
        long_x, long_y, angle = 1.0, 0.0, 0.0
    long_axis = (long_x, long_y)
    short_axis = (-long_y, long_x)
    projection = x * short_axis[0] + y * short_axis[1]
    return Pose2D(
        center,
        long_axis,
        short_axis,
        angle,
        ratio,
        float(projection.min()),
        float(projection.max()),
    )


def compute_grasp(
    pose: Pose2D,
    *,
    padding: float = 10,
    finger_length: float = 30,
) -> Grasp2D | None:
    """Place parallel fingers outside the extrema along the short PCA axis."""
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("padding must be finite and nonnegative")
    if not math.isfinite(finger_length) or finger_length <= 0:
        raise ValueError("finger_length must be finite and positive")
    if pose.angle_deg is None:
        return None
    if (
        pose.long_axis is None
        or pose.short_axis is None
        or pose.short_min is None
        or pose.short_max is None
    ):
        raise ValueError("an oriented pose requires axes and short-axis bounds")

    low = pose.short_min - padding
    high = pose.short_max + padding
    opening = high - low
    half_x = pose.long_axis[0] * (finger_length / 2)
    half_y = pose.long_axis[1] * (finger_length / 2)
    center_x, center_y = pose.center
    short_x, short_y = pose.short_axis

    def finger(offset: float) -> Finger:
        x = center_x + short_x * offset
        y = center_y + short_y * offset
        return (x - half_x, y - half_y), (x + half_x, y + half_y)

    fingers = (finger(low), finger(high))
    if not math.isfinite(opening) or any(
        not math.isfinite(value) for jaw in fingers for point in jaw for value in point
    ):
        raise ValueError("grasp geometry exceeds the floating-point range")
    return Grasp2D(fingers, opening, (pose.angle_deg + 90) % 180)


def _point(point: Point) -> tuple[int, int]:
    # Drawing uses signed OpenCV coordinates. Keep far-offscreen jaw geometry drawable.
    limit = (1 << 30) - 1
    x, y = point
    return round(max(-limit, min(limit, x))), round(max(-limit, min(limit, y)))


def _draw_label(image: np.ndarray, origin: tuple[int, int], label: str) -> None:
    height, width = image.shape[:2]
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, min(1.0, min(height, width) / 1200))
    (text_width, text_height), baseline = cv.getTextSize(label, font, scale, 1)
    x = max(2, min(origin[0] + 8, width - text_width - 3))
    y = max(text_height + 2, min(origin[1] - 8, height - baseline - 2))
    cv.rectangle(
        image,
        (x - 2, y - text_height - 2),
        (x + text_width + 2, y + baseline),
        (24, 24, 24),
        -1,
    )
    cv.putText(image, label, (x, y), font, scale, (255, 255, 255), 1, cv.LINE_AA)


def draw_pose(
    image: np.ndarray,
    mask: np.ndarray,
    pose: Pose2D | None,
    grasp: Grasp2D | None,
    *,
    label: str | None = None,
) -> None:
    """Draw contours, pose axes and grasp in place, using undirected axis lines."""
    if mask.shape != image.shape[:2]:
        raise ValueError("pose mask and image must have the same pixel dimensions")
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    cv.drawContours(image, contours, -1, (0, 210, 0), 2, cv.LINE_AA)

    if pose is None:
        if label is not None:
            x, y, _, _ = cv.boundingRect(mask)
            _draw_label(image, (x, y), label)
        return

    center_x, center_y = pose.center
    origin = _point(pose.center)
    if pose.long_axis is not None and pose.short_axis is not None:
        length = max(10.0, min(70.0, min(image.shape[:2]) * 0.05))
        for axis, scale, color in (
            (pose.long_axis, length, (255, 120, 0)),
            (pose.short_axis, length * 0.6, (0, 230, 255)),
        ):
            dx, dy = axis[0] * scale, axis[1] * scale
            start, end = (
                _point((center_x - dx, center_y - dy)),
                _point((center_x + dx, center_y + dy)),
            )
            cv.line(image, start, end, color, 2, cv.LINE_AA)
    if grasp is not None:
        first, second = grasp.fingers
        color = (0, 0, 255)
        cv.line(image, _point(first[0]), _point(second[0]), color, 2, cv.LINE_AA)
        for start, end in grasp.fingers:
            cv.line(image, _point(start), _point(end), color, 3, cv.LINE_AA)
    cv.circle(image, origin, 4, (24, 24, 24), -1, cv.LINE_AA)
    cv.circle(image, origin, 2, (255, 255, 255), -1, cv.LINE_AA)
    if label is not None:
        suffix = (
            f"{pose.angle_deg:.1f} deg" if pose.angle_deg is not None else "axis n/a"
        )
        _draw_label(image, origin, f"{label}  {suffix}")
