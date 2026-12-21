"""Ground-truth pose errors, including T-LESS symmetry-aware MSSD.

The symmetry construction and MSSD formula follow the definitions used by the
official BOP toolkit (Hodan et al., ECCV 2018).  They are reimplemented here
in a compact form so every transform and convention is visible and testable.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .geometry import (
    as_homogeneous,
    invert_homogeneous,
    relative_pose_error,
    rotation_about_axis,
    split_homogeneous,
    transform_points,
)


def symmetry_transforms(model_info: dict, max_sym_disc_step: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (R, t) pairs matching BOP's get_symmetry_transformations."""
    if max_sym_disc_step <= 0:
        raise ValueError("max_sym_disc_step must be positive")
    discrete: list[tuple[np.ndarray, np.ndarray]] = [(np.eye(3), np.zeros(3))]
    for raw in model_info.get("symmetries_discrete", []):
        M = np.asarray(raw, dtype=np.float64).reshape(4, 4)
        discrete.append((M[:3, :3].copy(), M[:3, 3].copy()))

    continuous: list[tuple[np.ndarray, np.ndarray]] = []
    if "symmetries_continuous" in model_info:
        n = int(math.ceil(math.pi / max_sym_disc_step))
        for sym in model_info["symmetries_continuous"]:
            axis = np.asarray(sym["axis"], dtype=np.float64)
            offset = np.asarray(sym["offset"], dtype=np.float64).reshape(3)
            for i in range(n):
                R = rotation_about_axis(axis, i * 2.0 * math.pi / n)
                t = -R @ offset + offset
                continuous.append((R, t))

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for Rd, td in discrete:
        if continuous:
            for Rc, tc in continuous:
                out.append((Rc @ Rd, Rc @ td + tc))
        else:
            out.append((Rd, td))
    return out


def mssd_mm(
    T_est: np.ndarray,
    T_gt: np.ndarray,
    model_points: np.ndarray,
    symmetries: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Maximum symmetry-aware surface distance (mm), lower is better."""
    pts = np.asarray(model_points, dtype=np.float64)
    R_e, t_e = split_homogeneous(T_est)
    R_g, t_g = split_homogeneous(T_gt)
    pts_est = transform_points(pts, T_est)
    best = float("inf")
    for R_s, t_s in symmetries:
        R_gs = R_g @ R_s
        t_gs = R_g @ t_s + t_g
        pts_g = pts @ R_gs.T + t_gs
        val = float(np.linalg.norm(pts_est - pts_g, axis=1).max())
        if val < best:
            best = val
    return best


def adds_mm(T_est: np.ndarray, T_gt: np.ndarray, model_points: np.ndarray) -> float:
    """Symmetric average nearest-neighbour surface distance, estimate -> GT."""
    pts = np.asarray(model_points, dtype=np.float64)
    est = transform_points(pts, T_est)
    gt = transform_points(pts, T_gt)
    d, _ = cKDTree(gt).query(est, k=1)
    return float(np.mean(d))


def pose_errors(
    T_est: np.ndarray,
    T_gt: np.ndarray,
    model_points: np.ndarray,
    symmetries: list[tuple[np.ndarray, np.ndarray]],
    diameter_mm: float,
    *,
    compute_adds: bool = True,
) -> dict[str, float]:
    re, te = relative_pose_error(T_est, T_gt)
    m = mssd_mm(T_est, T_gt, model_points, symmetries)
    out = {
        "mssd_mm": m,
        "mssd_norm": m / diameter_mm,
        "re_raw_deg": re,
        "te_mm": te,
    }
    if compute_adds:
        a = adds_mm(T_est, T_gt, model_points)
        out["adds_mm"] = a
        out["adds_norm"] = a / diameter_mm
    return out
