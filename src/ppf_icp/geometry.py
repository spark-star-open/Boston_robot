"""Small, dependency-light rigid-geometry helpers used by the pipeline."""

from __future__ import annotations

import math

import numpy as np


def as_homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def split_homogeneous(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=np.float64)
    return T[:3, :3].copy(), T[:3, 3].copy()


def invert_homogeneous(T: np.ndarray) -> np.ndarray:
    R, t = split_homogeneous(T)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    R, t = split_homogeneous(T)
    return points @ R.T + t


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rotation_angle_deg(R: np.ndarray) -> float:
    """Geodesic rotation angle. Not symmetry-aware by itself."""
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def relative_pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """Raw rotation (deg) and translation (mm) errors, without symmetries."""
    R_e, t_e = split_homogeneous(T_est)
    R_g, t_g = split_homogeneous(T_gt)
    re = rotation_angle_deg(R_e.T @ R_g)
    te = float(np.linalg.norm(t_e - t_g))
    return re, te


def rotation_about_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    K = skew(axis)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def is_valid_rotation(R: np.ndarray, atol: float = 1e-6) -> bool:
    R = np.asarray(R, dtype=np.float64)
    return (
        R.shape == (3, 3)
        and np.isfinite(R).all()
        and np.linalg.norm(R.T @ R - np.eye(3)) < atol
        and abs(np.linalg.det(R) - 1.0) < atol
    )


def project_points(points: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Project model points to pixels; returns Nx2 and assumes positive depth."""
    cam = transform_points(points, T)
    z = cam[:, 2:3]
    if np.any(z <= 0):
        raise ValueError("Projection contains points behind the camera")
    u = K[0, 0] * cam[:, 0:1] / z + K[0, 2]
    v = K[1, 1] * cam[:, 1:2] / z + K[1, 2]
    return np.hstack((u, v))
