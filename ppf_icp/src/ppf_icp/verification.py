"""Pose verification from a visible mask, measured depth and a sampled CAD model.

Coordinates are in mm. No reference pose enters either the projection or scores.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import transform_points


def project_depth(model, pose, K, shape) -> np.ndarray:
    """Rasterize the nearest positive camera Z per pixel, with zero for no hit.

    Each sampled point has a 3x3 pixel footprint to prevent back surfaces
    showing through gaps in a sparsely sampled front surface. Clip that
    footprint to the 3x3 closing of the original silhouette to avoid growing
    the entire outline. This approximates the surface without mesh triangles.
    """
    K = np.asarray(K, dtype=np.float64)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError("Expected camera intrinsics with final row [0, 0, 1]")
    height, width = shape
    depth = np.zeros((height, width), dtype=np.float32)
    camera = transform_points(model, pose)
    z = camera[:, 2]
    # Check bounds in floating point before casting even for near-camera rays.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = np.rint((camera @ K[0]) / z)
        v = np.rint((camera @ K[1]) / z)
    inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not inside.any():
        return depth
    x = u[inside].astype(np.intp)
    y = v[inside].astype(np.intp)
    # Restrict morphological operations to the projected bounding rectangle.
    patch = depth[y.min() : y.max() + 1, x.min() : x.max() + 1]
    patch.fill(np.inf)
    np.minimum.at(depth, (y, x), z[inside].astype(np.float32))
    present = np.isfinite(patch).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(
        present, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE
    )
    patch[:] = cv2.erode(patch, kernel)
    patch[closed == 0] = 0
    return depth


class Verifier:
    """Reuse a CAD nearest-neighbor index and the same observation across poses.

    Supply a target-only Nx3 scene cloud and the *full* image depth, including
    other objects. Missing, invalid or nonpositive measured depths cast no vote.
    """

    def __init__(self, model, scene, depth_mm, mask, K, diameter):
        self.model = np.asarray(model, dtype=np.float64)
        self.scene = np.asarray(scene, dtype=np.float64)
        self.depth = np.asarray(depth_mm, dtype=np.float32)
        self.mask = np.asarray(mask, dtype=bool)
        self.K = np.asarray(K, dtype=np.float64)
        for points in (self.model, self.scene):
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or not np.isfinite(points).all()
            ):
                raise ValueError("Expected finite Nx3 point clouds")
        if self.depth.ndim != 2 or self.mask.shape != self.depth.shape:
            raise ValueError("Depth and mask must share the same 2D shape")
        if not np.isfinite(diameter) or diameter <= 0:
            raise ValueError("Model diameter must be positive and finite")
        self.tolerance = float(np.clip(0.04 * diameter, 3.0, 6.0))
        self.tree = cKDTree(self.model)
        self.valid = np.isfinite(self.depth) & (self.depth > 0)
        self.mask_area = np.count_nonzero(self.mask)
        self.valid_area = np.count_nonzero(self.valid & self.mask)

    def features(self, pose) -> tuple[float, float, float, float]:
        """Return four [0, 1] features in a fixed order.

        1. Soft masked scene-to-CAD nearest-neighbor agreement.
        2. IoU between the projected silhouette and observed visible mask.
        3. Soft depth precision. Foreground conflicts count against the pose.
           Outside the mask, surfaces hidden behind closer objects are ignored.
        4. Fraction of valid target pixels explained within the depth tolerance.

        Both soft scores use Gaussian agreement with sigma = tolerance. The
        3D search truncates beyond three sigma. Unsupported scores are zero.
        """
        pose = np.asarray(pose, dtype=np.float64)
        rendered = project_depth(self.model, pose, self.K, self.depth.shape)
        support = rendered > 0
        area = np.count_nonzero(support)
        if not area or not self.mask_area:
            return 0.0, 0.0, 0.0, 0.0
        overlap = np.count_nonzero(support & self.mask)
        iou = float(overlap / (area + self.mask_area - overlap))

        # Invert the rigid pose instead of rebuilding the tree for each pose.
        tol = self.tolerance
        match = 0.0
        if len(self.scene):
            local = (self.scene - pose[:3, 3]) @ pose[:3, :3]
            distances, _ = self.tree.query(local, distance_upper_bound=3 * tol)
            match = float(np.exp(-0.5 * np.square(distances / tol)).mean())

        observed = support & self.valid
        dz = rendered[observed] - self.depth[observed]
        target = self.mask[observed]
        tested = np.count_nonzero(target | (dz <= tol))
        target_error = dz[target]
        confidence = np.exp(-0.5 * np.square(target_error / tol))
        precision = float(confidence.sum(dtype=float) / tested) if tested else 0.0
        covered = np.count_nonzero(np.abs(target_error) <= tol)
        coverage = float(covered / self.valid_area) if self.valid_area else 0.0
        return match, iou, precision, coverage
