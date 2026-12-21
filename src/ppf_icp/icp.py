"""Plain and trimmed point-to-point ICP with a complete pose trajectory.

The implementation is deliberately small and explicit.  It always treats the
observed depth points as targets and the CAD points as sources, which is the
right direction for a partial view: occluded CAD points never need a scene
correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from .geometry import as_homogeneous, split_homogeneous, transform_points


@dataclass
class ICPResult:
    variant: str
    poses: np.ndarray            # (K+1, 4, 4), poses[0] is the untouched input
    rms_mm: np.ndarray           # (K+1,), all-correspondence point-to-point RMS
    median_mm: np.ndarray        # (K+1,)
    trim_rms_mm: np.ndarray      # (K+1,), RMS over the closest trim_fraction
    corr_distance_p90_mm: np.ndarray
    steps: int


def kabsch(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Return the rigid 4x4 transform mapping src onto dst (weighted allowed)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w = w / w.sum()
    c_src = (w[:, None] * src).sum(axis=0)
    c_dst = (w[:, None] * dst).sum(axis=0)
    a = src - c_src
    b = dst - c_dst
    H = (a * w[:, None]).T @ b
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    return as_homogeneous(R, t)


def run_icp(
    model_xyz: np.ndarray,
    scene_xyz: np.ndarray,
    T0: np.ndarray,
    *,
    variant: Literal["plain", "trimmed"] = "plain",
    max_iter: int = 20,
    trim_fraction: float = 0.7,
    convergence_rot_deg: float = 1e-5,
    convergence_trans_mm: float = 1e-5,
) -> ICPResult:
    """Run ICP from T0 and return every pose and diagnostic.

    Both variants optimize point-to-point squared error.  'plain' uses every
    observed point.  'trimmed' keeps the closest trim_fraction of the current
    correspondences and is therefore an exploratory robust variant.
    """
    if variant not in ("plain", "trimmed"):
        raise ValueError(f"unknown ICP variant {variant!r}")
    if not (0.0 < trim_fraction <= 1.0):
        raise ValueError("trim_fraction must be in (0, 1]")

    model_xyz = np.asarray(model_xyz, dtype=np.float64)
    scene_xyz = np.asarray(scene_xyz, dtype=np.float64)
    tree = cKDTree(model_xyz)
    T = np.asarray(T0, dtype=np.float64).copy()
    if not np.isfinite(T).all():
        raise ValueError("non-finite initial pose")

    poses: list[np.ndarray] = []
    rms: list[float] = []
    med: list[float] = []
    trim_rms: list[float] = []
    p90: list[float] = []
    n_keep = max(1, int(np.ceil(trim_fraction * len(scene_xyz))))

    def diagnostics(T_cur: np.ndarray) -> tuple[float, float, float, float]:
        R, t = split_homogeneous(T_cur)
        # Find, for each observed point, its nearest CAD point in the model
        # frame, which is equivalent to querying a tree on transformed CAD.
        in_model = (scene_xyz - t) @ R
        d, _ = tree.query(in_model, k=1)
        keep = np.sort(d)[:n_keep]
        return (
            float(np.sqrt(np.mean(d * d))),
            float(np.median(d)),
            float(np.sqrt(np.mean(keep * keep))),
            float(np.percentile(d, 90)),
        )

    def append_diag(T_cur: np.ndarray) -> None:
        poses.append(T_cur.copy())
        a, b, c, d = diagnostics(T_cur)
        rms.append(a)
        med.append(b)
        trim_rms.append(c)
        p90.append(d)

    append_diag(T)
    for _ in range(max_iter):
        R, t = split_homogeneous(T)
        in_model = (scene_xyz - t) @ R
        d, nearest = tree.query(in_model, k=1)
        if variant == "trimmed":
            sel = np.argsort(d)[:n_keep]
        else:
            sel = np.arange(len(scene_xyz))
        T_new = kabsch(model_xyz[nearest[sel]], scene_xyz[sel])
        R_new, t_new = split_homogeneous(T_new)
        dR = R_new @ R.T
        step_rot = np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
        step_tr = float(np.linalg.norm(t_new - t))
        T = T_new
        append_diag(T)
        if step_rot <= convergence_rot_deg and step_tr <= convergence_trans_mm:
            break

    return ICPResult(
        variant=variant,
        poses=np.stack(poses),
        rms_mm=np.asarray(rms),
        median_mm=np.asarray(med),
        trim_rms_mm=np.asarray(trim_rms),
        corr_distance_p90_mm=np.asarray(p90),
        steps=len(poses) - 1,
    )
