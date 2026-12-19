"""Symmetry-aware maximum surface distance on CAD vertices, in mm."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def _pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Expected a finite 4x4 pose")
    return pose


def _symmetries(info):
    """Read one T-LESS models_info entry. The identity is always a symmetry."""
    discrete = [np.eye(4)]
    for transform in info.get("symmetries_discrete", []):
        discrete.append(_pose(np.reshape(transform, (4, 4))))
    continuous = info.get("symmetries_continuous", [])
    if not continuous:
        return np.stack(discrete)
    if len(continuous) != 1:
        raise ValueError("Expected only one continuous symmetry axis for T-LESS")
    axis = np.asarray(continuous[0]["axis"], dtype=np.float64)
    offset = np.asarray(continuous[0]["offset"], dtype=np.float64)
    if (axis.shape != (3,) or offset.shape != (3,) or not np.isfinite(axis).all()
            or not np.isfinite(offset).all() or np.linalg.norm(axis) == 0):
        raise ValueError("Invalid continuous symmetry axis or offset")
    angles = np.arange(720) * (2 * np.pi / 720)
    rotations = Rotation.from_rotvec(angles[:, None] * (axis / np.linalg.norm(axis))).as_matrix()
    transforms = np.tile(np.eye(4), (len(angles), 1, 1))
    transforms[:, :3, :3] = rotations
    transforms[:, :3, 3] = offset - rotations @ offset
    return np.concatenate([transforms @ symmetry for symmetry in discrete])


class MSSD:
    """Reusable evaluator for model-to-camera poses of a single CAD object.

    Compute min_S max_x ||pred(x) - gt(S(x))|| with the supplied discrete
    symmetries and a 0.5 degree grid for continuous rotations. The angular
    approximation can overestimate continuous MSSD by at most
    2 * max_radius * sin(pi / 1440), where radius is measured from the axis.
    This uses the CAD model, not an official BOP benchmark evaluation.
    """

    def __init__(self, model, info):
        points = np.asarray(model, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all()):
            raise ValueError("Expected a nonempty finite Nx3 model")
        # For a fixed symmetry the norm of an affine difference is convex:
        # a maximizing point always exists among the hull vertices.
        if len(points) > 4:
            try:
                points = points[ConvexHull(points).vertices]
            except QhullError:
                pass  # Flat or collinear inputs can be evaluated directly.
        self._vertices = np.column_stack((points, np.ones(len(points))))
        self._symmetries = _symmetries(info)

    def __call__(self, pred_pose, gt_pose):
        differences = _pose(pred_pose)[:3] - _pose(gt_pose)[:3] @ self._symmetries
        if len(differences) <= 4:
            delta = differences @ self._vertices.T
            return float(np.sqrt(np.einsum("ijk,ijk->ik", delta, delta).max(axis=1).min()))

        # A single witness vertex gives a lower bound for every symmetry.
        # Always evaluate the most promising symmetry on the entire hull,
        # then use its worst vertex to tighten all remaining lower bounds.
        # Once no bound beats the incumbent, the grid minimum is exact.
        # This avoids allocating an angles x vertices x 3 tensor per pose.
        lower = np.zeros(len(differences))
        best = np.inf
        while True:
            index = lower.argmin()
            if lower[index] >= best:
                return float(np.sqrt(best))
            delta = differences[index] @ self._vertices.T
            squared = np.einsum("ij,ij->j", delta, delta)
            worst = squared.argmax()
            best = min(best, squared[worst])
            lower[index] = np.inf
            witness = differences @ self._vertices[worst]
            np.maximum(lower, np.einsum("ij,ij->i", witness, witness), out=lower)
