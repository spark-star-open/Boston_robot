"""Screen the two moving fingers against visible masks in the image plane."""

import math
from dataclasses import dataclass

import numpy as np

from .pose import Grasp2D, Point, Pose2D

# A raster silhouette has up to one pixel of uncertainty on each image axis.
CONTACT_TOLERANCE_PX = math.sqrt(2)
_EPSILON = 1e-9


@dataclass(frozen=True)
class GraspCheck:
    feasible: bool
    reasons: tuple[str, ...]
    contacts: tuple[Point, Point] | None
    finger_thickness_px: float


@dataclass(frozen=True)
class _Frame:
    center: Point
    along: Point
    across: Point
    half_length: float


@dataclass(frozen=True)
class _Sweep:
    center: Point
    half_width: float
    extent_x: float
    extent_y: float

    def within(self, shape: tuple[int, int]) -> bool:
        height, width = shape
        x, y = self.center
        return (
            -0.5 <= x - self.extent_x
            and x + self.extent_x <= width - 0.5
            and -0.5 <= y - self.extent_y
            and y + self.extent_y <= height - 0.5
        )


def _line_contacts(mask: np.ndarray, frame: _Frame) -> tuple[float, float] | None:
    """Intersect the closing centerline with each foreground pixel's unit square."""
    rows, columns = np.nonzero(mask)
    if not len(rows):
        return None
    lower = np.full(len(rows), -np.inf)
    upper = np.full(len(rows), np.inf)
    hits = np.ones(len(rows), dtype=bool)
    for pixels, origin, direction in zip((columns, rows), frame.center, frame.across):
        delta = pixels - origin
        if abs(direction) < _EPSILON:
            hits &= np.abs(delta) <= 0.5 + _EPSILON
        else:
            first = (delta - 0.5) / direction
            last = (delta + 0.5) / direction
            np.maximum(lower, np.minimum(first, last), out=lower)
            np.minimum(upper, np.maximum(first, last), out=upper)
    hits &= lower <= upper + _EPSILON
    if not hits.any():
        return None
    low, high = float(lower[hits].min()), float(upper[hits].max())
    if low >= -_EPSILON or high <= _EPSILON:
        return None
    return low, high


def _cross_point(frame: _Frame, offset: float) -> Point:
    return (
        frame.center[0] + frame.across[0] * offset,
        frame.center[1] + frame.across[1] * offset,
    )


def _sweep(frame: _Frame, lower: float, upper: float) -> _Sweep:
    half_width = upper / 2 - lower / 2
    return _Sweep(
        _cross_point(frame, upper / 2 + lower / 2),
        half_width,
        abs(frame.along[0]) * frame.half_length + abs(frame.across[0]) * half_width,
        abs(frame.along[1]) * frame.half_length + abs(frame.across[1]) * half_width,
    )


def _overlaps(mask: np.ndarray, frame: _Frame, sweep: _Sweep) -> bool:
    """Test a swept rectangle against the occupied pixel squares in its bounds."""
    x, y = sweep.center
    extent_x, extent_y = sweep.extent_x + 0.5, sweep.extent_y + 0.5
    height, width = mask.shape
    left = max(0, math.ceil(x - extent_x - _EPSILON))
    right = min(width, math.floor(x + extent_x + _EPSILON) + 1)
    top = max(0, math.ceil(y - extent_y - _EPSILON))
    bottom = min(height, math.floor(y + extent_y + _EPSILON) + 1)
    rows, columns = np.nonzero(mask[top:bottom, left:right])
    if not len(rows):
        return False

    # The crop handles the image x/y axes of the separating-axis test.
    dx, dy = columns + left - x, rows + top - y
    overlapping = np.ones(rows.shape, dtype=bool)
    for axis, extent in (
        (frame.along, frame.half_length),
        (frame.across, sweep.half_width),
    ):
        projection = dx * axis[0] + dy * axis[1]
        cell_radius = (abs(axis[0]) + abs(axis[1])) / 2
        overlapping &= np.abs(projection) <= extent + cell_radius + _EPSILON
    return bool(overlapping.any())


def _jaw_offset(jaw: tuple[Point, Point], frame: _Frame) -> float:
    (x1, y1), (x2, y2) = jaw
    return (x1 / 2 + x2 / 2 - frame.center[0]) * frame.across[0] + (
        y1 / 2 + y2 / 2 - frame.center[1]
    ) * frame.across[1]


def check_grasp(
    mask: np.ndarray,
    pose: Pose2D | None,
    grasp: Grasp2D | None,
    *,
    neighbor_mask: np.ndarray | None = None,
    finger_thickness: float = 3.0,
) -> GraspCheck:
    """Check centerline contacts and finite-width jaw sweeps to those contacts."""
    if mask.ndim != 2 or not mask.size:
        raise ValueError("grasp checking requires a nonempty two-dimensional mask")
    if neighbor_mask is not None and neighbor_mask.shape != mask.shape:
        raise ValueError("target and neighbor masks must have the same shape")
    if not math.isfinite(finger_thickness) or finger_thickness <= 0:
        raise ValueError("finger thickness must be finite and positive")
    if pose is None:
        return GraspCheck(False, ("pose_unavailable",), None, finger_thickness)
    if grasp is None or pose.long_axis is None or pose.short_axis is None:
        return GraspCheck(False, ("axis_unavailable",), None, finger_thickness)

    frame = _Frame(
        pose.center,
        pose.long_axis,
        pose.short_axis,
        math.dist(*grasp.fingers[0]) / 2,
    )
    offsets = _line_contacts(mask, frame)
    if offsets is None:
        return GraspCheck(False, ("missing_opposing_contacts",), None, finger_thickness)

    low, high = offsets
    contacts = (_cross_point(frame, low), _cross_point(frame, high))
    open_low, open_high = (_jaw_offset(jaw, frame) for jaw in grasp.fingers)
    outside_low, outside_high = (
        open_low - finger_thickness,
        open_high + finger_thickness,
    )
    if open_low > low + CONTACT_TOLERANCE_PX or open_high < high - CONTACT_TOLERANCE_PX:
        return GraspCheck(False, ("target_blocks_contact",), contacts, finger_thickness)

    low_sweep = _sweep(frame, outside_low, max(open_low, low))
    high_sweep = _sweep(frame, min(open_high, high), outside_high)
    if not all(sweep.within(mask.shape) for sweep in (low_sweep, high_sweep)):
        return GraspCheck(False, ("finger_out_of_bounds",), contacts, finger_thickness)

    reasons = []
    if (
        outside_low < low - CONTACT_TOLERANCE_PX
        and _overlaps(
            mask, frame, _sweep(frame, outside_low, low - CONTACT_TOLERANCE_PX)
        )
    ) or (
        high + CONTACT_TOLERANCE_PX < outside_high
        and _overlaps(
            mask, frame, _sweep(frame, high + CONTACT_TOLERANCE_PX, outside_high)
        )
    ):
        reasons.append("target_blocks_contact")
    if neighbor_mask is not None and (
        _overlaps(neighbor_mask, frame, low_sweep)
        or _overlaps(neighbor_mask, frame, high_sweep)
    ):
        reasons.append("neighbor_collision")
    return GraspCheck(not reasons, tuple(reasons), contacts, finger_thickness)
