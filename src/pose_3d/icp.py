"""Baseline and improved ICP variants for 6D pose refinement on T-LESS."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class ICPResult:
    R: np.ndarray
    t: np.ndarray
    fitness: float
    inlier_rmse: float
    verify_score: float


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _se3_exp(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exponential map from se(3) [rx, ry, rz, tx, ty, tz] to (R, t)."""
    w = xi[:3]
    v = xi[3:]
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        R = np.eye(3, dtype=np.float64) + _skew(w)
        return R, v
    K = _skew(w / theta)
    R = np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    # Exact SO(3) re-orthogonalization
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R, v


def _best_fit_svd(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch SVD rigid alignment mapping src -> dst."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    H = (src - src_mean).T @ (dst - dst_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    return R, t


def icp_point_to_point(
    model_pts: np.ndarray,
    scene_pts: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    max_corr_dist: float = 20.0,
    max_iters: int = 30,
    tol: float = 1e-4,
) -> ICPResult:
    """Standard baseline Point-to-Point ICP (full model, fixed threshold, no robust loss)."""
    R = R_init.copy()
    t = t_init.copy().reshape(3)
    tree = cKDTree(scene_pts)

    prev_err = float("inf")
    fitness = 0.0
    rmse = float("inf")

    for _ in range(max_iters):
        p_trans = model_pts @ R.T + t[None, :]
        dists, idx = tree.query(p_trans, k=1)
        mask = dists <= max_corr_dist
        n_inliers = int(np.sum(mask))
        if n_inliers < 6:
            break
        fitness = n_inliers / len(model_pts)
        rmse = float(np.sqrt(np.mean(dists[mask] ** 2)))

        dR, dt = _best_fit_svd(p_trans[mask], scene_pts[idx[mask]])
        R = dR @ R
        t = dR @ t + dt

        if abs(prev_err - rmse) < tol:
            break
        prev_err = rmse

    return ICPResult(R=R, t=t, fitness=fitness, inlier_rmse=rmse, verify_score=fitness)


def _visible_model_indices(
    model_pts: np.ndarray,
    model_norms: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    cos_thresh: float = 0.05,
) -> np.ndarray:
    """Return indices of model points facing the camera at [0, 0, 0]."""
    p_cam = model_pts @ R.T + t[None, :]
    n_cam = model_norms @ R.T
    # Ray from point to camera is -p_cam
    p_norm = np.linalg.norm(p_cam, axis=1, keepdims=True)
    to_cam = -p_cam / np.maximum(p_norm, 1e-12)
    return np.sum(n_cam * to_cam, axis=1) > cos_thresh


def _point_to_plane_step(
    src_pts: np.ndarray,
    src_norms: np.ndarray,
    dst_pts: np.ndarray,
    dst_norms: np.ndarray,
    dst_tree: cKDTree,
    max_corr_dist: float,
    tukey_k: float,
    reg: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """One IRLS Point-to-Plane step with Tukey biweight + normal compatibility."""
    dists, idx = dst_tree.query(src_pts, k=1)

    matched_n = dst_norms[idx]
    normal_cos = np.sum(src_norms * matched_n, axis=1)
    mask = (dists <= max_corr_dist) & (normal_cos > 0.35)
    n_in = int(np.sum(mask))
    if n_in < 10:
        return np.eye(3), np.zeros(3), 0.0, float("inf"), n_in

    p = src_pts[mask]
    q = dst_pts[idx[mask]]
    n = matched_n[mask]

    # Signed point-to-plane residual: n . (p - q)
    r = np.sum(n * (p - q), axis=1)

    # Tukey biweight IRLS weights on point-to-plane residual
    u = np.abs(r) / max(tukey_k, 1e-6)
    w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
    # Ensure at least small support if Tukey zeros almost everything
    if np.sum(w > 1e-6) < 8:
        w = 1.0 / (1.0 + (r / max(tukey_k, 1e-6)) ** 2)

    # Linearized Point-to-Plane Jacobian: J_i = [(p_i x n_i), n_i], want J_i @ xi = -r_i
    J_pl = np.hstack([np.cross(p, n), n])  # (M, 6)
    Jw_pl = J_pl * w[:, None]
    H = Jw_pl.T @ J_pl + reg * np.eye(6, dtype=np.float64)
    b = -(Jw_pl.T @ r)

    # Small hybrid Point-to-Point anchor prevents sliding on planar/cylindrical parts
    p2p_weight = 0.08
    diff = p - q  # (M, 3)
    for ax in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[ax] = 1.0
        J_ax = np.hstack([np.cross(p, np.broadcast_to(e, p.shape)), np.broadcast_to(e, p.shape)])
        Jw_ax = J_ax * (p2p_weight * w[:, None])
        H += Jw_ax.T @ J_ax
        b -= Jw_ax.T @ diff[:, ax]

    xi = np.linalg.solve(H, b)

    # Clamp step size for stability
    rot_norm = float(np.linalg.norm(xi[:3]))
    if rot_norm > 0.35:
        xi *= 0.35 / rot_norm
    dR, dt = _se3_exp(xi)
    rmse = float(np.sqrt(np.mean(r ** 2)))
    return dR, dt, float(np.mean(w)), rmse, n_in


def icp_improved(
    model_pts: np.ndarray,
    model_norms: np.ndarray,
    scene_pts: np.ndarray,
    scene_norms: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    diameter: float,
    use_visible_culling: bool = True,
) -> ICPResult:
    """Coarse-to-fine Visible-Surface Point-to-Plane ICP with Tukey robust loss."""
    R = R_init.copy()
    t = t_init.copy().reshape(3)
    scene_tree = cKDTree(scene_pts)

    stages = [
        (0.18 * diameter, 0.12 * diameter, 12),
        (0.08 * diameter, 0.05 * diameter, 12),
        (0.035 * diameter, 0.025 * diameter, 15),
    ]

    for max_dist, tukey_k, n_iters in stages:
        for _ in range(n_iters):
            if use_visible_culling:
                vis = _visible_model_indices(model_pts, model_norms, R, t)
                if np.sum(vis) < 20:
                    vis = np.ones(len(model_pts), dtype=bool)
            else:
                vis = np.ones(len(model_pts), dtype=bool)

            src_p = model_pts[vis] @ R.T + t[None, :]
            src_n = model_norms[vis] @ R.T
            dR, dt, _, _, n_in = _point_to_plane_step(
                src_p, src_n, scene_pts, scene_norms, scene_tree, max_dist, tukey_k
            )
            if n_in < 10:
                break
            R = dR @ R
            t = dR @ t + dt
            if np.linalg.norm(dt) < 0.05 and np.trace(np.eye(3) - dR) < 1e-5:
                break

    # Symmetric verification score: scene-to-model & visible-model-to-scene
    vis = (
        _visible_model_indices(model_pts, model_norms, R, t)
        if use_visible_culling
        else np.ones(len(model_pts), dtype=bool)
    )
    if np.sum(vis) < 15:
        vis = np.ones(len(model_pts), dtype=bool)
    vis_p = model_pts[vis] @ R.T + t[None, :]
    vis_n = model_norms[vis] @ R.T

    thresh = max(0.05 * diameter, 4.0)
    d_m2s, idx_m2s = scene_tree.query(vis_p, k=1)
    n_align_m2s = np.sum(vis_n * scene_norms[idx_m2s], axis=1)
    in_m2s = (d_m2s <= thresh) & (n_align_m2s > 0.35)

    model_tree = cKDTree(vis_p)
    d_s2m, idx_s2m = model_tree.query(scene_pts, k=1)
    n_align_s2m = np.sum(scene_norms * vis_n[idx_s2m], axis=1)
    in_s2m = (d_s2m <= thresh) & (n_align_s2m > 0.35)

    fit_m2s = float(np.mean(in_m2s))
    fit_s2m = float(np.mean(in_s2m))
    fitness = 0.5 * (fit_m2s + fit_s2m)
    inlier_dists = d_s2m[in_s2m]
    rmse = float(np.sqrt(np.mean(inlier_dists ** 2))) if len(inlier_dists) else float("inf")
    # Penalize RMSE inside normalized score so tight alignments win ties
    verify_score = fitness - 0.02 * (rmse / max(thresh, 1.0)) if np.isfinite(rmse) else 0.0
    return ICPResult(R=R, t=t, fitness=fitness, inlier_rmse=rmse, verify_score=verify_score)


def score_pose_2d_depth(
    model_pts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    cam_K: np.ndarray,
    z_obs_map: np.ndarray,
    mask_visib: np.ndarray,
    diameter: float,
) -> tuple[float, dict[str, float]]:
    """Compute 2D silhouette IoU and rendered-vs-observed depth consistency/penetration."""
    import cv2

    h, w = z_obs_map.shape
    p_cam = model_pts @ R.T + t[None, :]
    z_p = p_cam[:, 2]
    valid = z_p > 10.0
    if np.sum(valid) < 10:
        return -1.0, {"iou": 0.0, "depth_inlier": 0.0, "penetration": 1.0}

    p_v = p_cam[valid]
    z_v = z_p[valid]
    u = np.round(cam_K[0, 0] * p_v[:, 0] / z_v + cam_K[0, 2]).astype(np.int32)
    v = np.round(cam_K[1, 1] * p_v[:, 1] / z_v + cam_K[1, 2]).astype(np.int32)
    in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if np.sum(in_img) < 10:
        return -1.0, {"iou": 0.0, "depth_inlier": 0.0, "penetration": 1.0}

    u, v, z_v = u[in_img], v[in_img], z_v[in_img]

    # Z-buffered projected depth map
    z_buf = np.full((h, w), np.inf, dtype=np.float64)
    np.minimum.at(z_buf, (v, u), z_v)

    # Dilate 1px (3x3) to close sub-pixel gaps from discrete CAD vertices
    proj_raw = np.isfinite(z_buf)
    kernel = np.ones((3, 3), np.uint8)
    proj_mask = cv2.dilate(proj_raw.astype(np.uint8), kernel, iterations=1) > 0
    # Fill dilated depth using min-filter (inverse of max-filter on -z_buf)
    z_filled = np.where(proj_raw, z_buf, 1e9)
    z_filled = cv2.erode(z_filled, kernel, iterations=1)

    m_vis = mask_visib > 0
    inter = int(np.sum(proj_mask & m_vis))
    union = int(np.sum(proj_mask | m_vis))
    mask_iou = inter / max(union, 1)
    visib_cov = inter / max(int(np.sum(m_vis)), 1)

    depth_tol = max(0.06 * diameter, 6.0)
    obs_valid = (z_obs_map > 10.0) & proj_mask
    if np.sum(obs_valid) > 10:
        dz = z_filled[obs_valid] - z_obs_map[obs_valid]
        # Penetration: rendered model is closer to camera than observed depth (impossible!)
        penetration = float(np.mean(dz < -depth_tol))
    else:
        penetration = 1.0

    # Depth inliers specifically inside the visible mask
    in_vis_obs = m_vis & proj_mask & (z_obs_map > 10.0)
    if np.sum(in_vis_obs) > 10:
        dz_vis = np.abs(z_filled[in_vis_obs] - z_obs_map[in_vis_obs])
        depth_inlier = float(np.mean(dz_vis <= depth_tol))
    else:
        depth_inlier = 0.0

    score_2d = 0.45 * mask_iou + 0.25 * visib_cov + 0.30 * depth_inlier - 0.60 * penetration
    return score_2d, {
        "iou": mask_iou,
        "visib_cov": visib_cov,
        "depth_inlier": depth_inlier,
        "penetration": penetration,
    }


def multi_hypothesis_icp(
    model_pts: np.ndarray,
    model_norms: np.ndarray,
    scene_pts: np.ndarray,
    scene_norms: np.ndarray,
    hypotheses: list,
    diameter: float,
    cam_K: np.ndarray | None = None,
    z_obs_map: np.ndarray | None = None,
    mask_visib: np.ndarray | None = None,
) -> tuple[ICPResult, ICPResult]:
    """Refine Top-K PPF hypotheses and return (best_3d_only, best_2d3d_verified)."""
    max_ppf = max((h.score for h in hypotheses), default=1.0)
    best_3d: ICPResult | None = None
    best_3d_score = -float("inf")
    best_2d3d: ICPResult | None = None
    best_2d3d_score = -float("inf")

    use_2d = cam_K is not None and z_obs_map is not None and mask_visib is not None

    for h in hypotheses:
        res = icp_improved(
            model_pts,
            model_norms,
            scene_pts,
            scene_norms,
            h.R,
            h.t,
            diameter=diameter,
            use_visible_culling=True,
        )
        ppf_prior = 0.12 * (h.score / max(max_ppf, 1e-6))
        s3d = res.verify_score + ppf_prior
        if best_3d is None or s3d > best_3d_score:
            best_3d = res
            best_3d_score = s3d

        if use_2d:
            s2d, _ = score_pose_2d_depth(
                model_pts, res.R, res.t, cam_K, z_obs_map, mask_visib, diameter
            )
            s_comb = s3d + 0.70 * s2d
        else:
            s_comb = s3d

        if best_2d3d is None or s_comb > best_2d3d_score:
            best_2d3d = res
            best_2d3d_score = s_comb

    assert best_3d is not None and best_2d3d is not None
    return best_3d, best_2d3d
