"""Point-cloud operations in the BOP camera coordinate system.

All positions and translations use millimetres. A pose maps model points to
camera coordinates: ``p_camera = R @ p_model + t``.
"""

from __future__ import annotations

import numpy as np


def depth_to_points(
    depth: np.ndarray,
    K: np.ndarray,
    depth_scale: float = 1.0,
    stride: int = 1,
    min_depth: float = 0.0,
    max_depth: float | None = None,
) -> np.ndarray:
    """Back-project a BOP depth image into an ``(N, 3)`` camera cloud.

    BOP stores depth as integer values; ``depth_scale`` converts them to
    millimetres. Pixels with zero, non-finite, or out-of-range depths are
    omitted. The range limits are in millimetres, with both endpoints included
    except zero, which is always invalid. Stride samples the original pixel
    grid starting at its top-left corner.
    """
    depth = np.asarray(depth)
    K = np.asarray(K, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth must be a 2-D image")
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise ValueError("K must be a finite 3x3 matrix")
    if not np.allclose(K[2], [0.0, 0.0, 1.0]):
        raise ValueError("K must have a final row [0, 0, 1]")
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("depth_scale must be positive and finite")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if not np.isfinite(min_depth) or min_depth < 0:
        raise ValueError("min_depth must be finite and non-negative")
    if max_depth is not None and (not np.isfinite(max_depth) or max_depth < min_depth):
        raise ValueError("max_depth must be finite and at least min_depth")
    try:
        inverse_K = np.linalg.inv(K)
    except np.linalg.LinAlgError as exc:
        raise ValueError("K must be invertible") from exc

    sampled = depth[::stride, ::stride].astype(np.float64) * depth_scale
    valid = np.isfinite(sampled) & (sampled > 0) & (sampled >= min_depth)
    if max_depth is not None:
        valid &= sampled <= max_depth
    row, col = np.nonzero(valid)
    pixels = np.stack((col * stride, row * stride, np.ones_like(row)), axis=0)
    return ((inverse_K @ pixels) * sampled[valid]).T


def transform_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous model-to-camera transform to an ``(N, 3)`` cloud."""
    points = np.asarray(points, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite (N, 3) array")
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must be a finite 4x4 matrix")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("pose must have a final row [0, 0, 0, 1]")
    return points @ pose[:3, :3].T + pose[:3, 3]
