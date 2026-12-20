"""6D pose evaluation metrics for T-LESS (ADD, ADD-S, rotation/translation error)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def transform_points(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply rigid transform (R, t) to (N, 3) points."""
    return pts @ R.T + t.reshape(1, 3)


def compute_add(
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    model_pts: np.ndarray,
) -> float:
    """Average Distance of Model Points (ADD) in mm."""
    p_pred = transform_points(model_pts, R_pred, t_pred)
    p_gt = transform_points(model_pts, R_gt, t_gt)
    return float(np.mean(np.linalg.norm(p_pred - p_gt, axis=1)))


def compute_adds(
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    model_pts: np.ndarray,
) -> float:
    """Symmetric Average Distance (ADD-S) in mm."""
    p_pred = transform_points(model_pts, R_pred, t_pred)
    p_gt = transform_points(model_pts, R_gt, t_gt)
    tree = cKDTree(p_gt)
    dists, _ = tree.query(p_pred, k=1)
    return float(np.mean(dists))


def is_symmetric(model_info: dict) -> bool:
    """Return True if the T-LESS object has discrete or continuous symmetry."""
    return bool(
        model_info.get("symmetries_discrete")
        or model_info.get("symmetries_continuous")
    )


def compute_add_or_adds(
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    model_pts: np.ndarray,
    model_info: dict,
) -> float:
    """Use ADD-S for symmetric objects and ADD for asymmetric objects."""
    if is_symmetric(model_info):
        return compute_adds(R_pred, t_pred, R_gt, t_gt, model_pts)
    return compute_add(R_pred, t_pred, R_gt, t_gt, model_pts)


def compute_rot_trans_error(
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
) -> tuple[float, float]:
    """Return (rotation_error_deg, translation_error_mm)."""
    trace = np.clip((np.trace(R_pred @ R_gt.T) - 1.0) * 0.5, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(trace)))
    trans_mm = float(np.linalg.norm(t_pred.ravel() - t_gt.ravel()))
    return rot_deg, trans_mm
