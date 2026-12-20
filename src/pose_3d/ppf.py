"""Drost et al. (2010) Point Pair Feature (PPF) 3D object pose estimator."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class PoseHypothesis:
    R: np.ndarray
    t: np.ndarray
    score: float


def _rot_align_to_x(n: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R such that R @ n = [1, 0, 0]."""
    nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    if nx > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if nx < -1.0 + 1e-8:
        return np.diag([-1.0, 1.0, -1.0])
    # axis = n x [1, 0, 0] = [0, nz, -ny]
    v = np.array([0.0, nz, -ny], dtype=np.float64)
    s2 = float(np.dot(v, v))
    K = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - nx) / s2)


def _rot_x(angle: float) -> np.ndarray:
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _quantize_ppf(
    d_norm: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    d_step: float,
    angle_step: float,
    n_angle: int,
) -> np.ndarray:
    """Pack quantized 4D PPF tuple into a single int64 hash key."""
    db = np.round(d_norm / d_step).astype(np.int64)
    b1 = np.clip((a1 / angle_step).astype(np.int64), 0, n_angle - 1)
    b2 = np.clip((a2 / angle_step).astype(np.int64), 0, n_angle - 1)
    b3 = np.clip((a3 / angle_step).astype(np.int64), 0, n_angle - 1)
    return ((db * n_angle + b1) * n_angle + b2) * n_angle + b3


def _compute_pair_features(
    p_r: np.ndarray,
    n_r: np.ndarray,
    pts: np.ndarray,
    norms: np.ndarray,
    d_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PPFs and local angle phi from reference point (p_r, n_r) to all pts."""
    diff = pts - p_r[None, :]
    d_norm = np.linalg.norm(diff, axis=1)
    valid = d_norm > d_min
    diff = diff[valid]
    d_norm = d_norm[valid]
    n_i = norms[valid]

    d_unit = diff / d_norm[:, None]
    a1 = np.arccos(np.clip(d_unit @ n_r, -1.0, 1.0))
    a2 = np.arccos(np.clip(np.sum(d_unit * n_i, axis=1), -1.0, 1.0))
    a3 = np.arccos(np.clip(n_i @ n_r, -1.0, 1.0))

    R_g = _rot_align_to_x(n_r)
    p_local = diff @ R_g.T
    phi = np.arctan2(p_local[:, 2], p_local[:, 1])  # [-pi, pi]
    return valid, d_norm, a1, a2, a3, phi


class PPFMatcher:
    """Point Pair Feature matcher with pose clustering and Top-K hypothesis output."""

    def __init__(
        self,
        diameter: float,
        d_step_ratio: float = 0.05,
        n_angle_bins: int = 30,
    ) -> None:
        self.diameter = float(diameter)
        self.d_step = max(self.diameter * d_step_ratio, 1.0)
        self.n_angle = int(n_angle_bins)
        self.angle_step = np.pi / self.n_angle
        self.alpha_step = 2.0 * np.pi / self.n_angle
        self.d_min = self.d_step * 0.5

        self.model_pts: np.ndarray | None = None
        self.model_norms: np.ndarray | None = None
        self.model_R_g: list[np.ndarray] = []
        self.uniq_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.starts: np.ndarray = np.empty(0, dtype=np.int64)
        self.ends: np.ndarray = np.empty(0, dtype=np.int64)
        self.sorted_mr: np.ndarray = np.empty(0, dtype=np.int32)
        self.sorted_pm: np.ndarray = np.empty(0, dtype=np.float64)

    def train(self, model_pts: np.ndarray, model_norms: np.ndarray) -> None:
        """Build vectorized sorted PPF lookup table from model points and normals."""
        self.model_pts = model_pts
        self.model_norms = model_norms
        n_pts = len(model_pts)
        self.model_R_g = [_rot_align_to_x(model_norms[i]) for i in range(n_pts)]

        all_keys, all_mr, all_pm = [], [], []
        for mr in range(n_pts):
            _, d_norm, a1, a2, a3, phi_m = _compute_pair_features(
                model_pts[mr], model_norms[mr], model_pts, model_norms, self.d_min
            )
            keys = _quantize_ppf(
                d_norm, a1, a2, a3, self.d_step, self.angle_step, self.n_angle
            )
            all_keys.append(keys)
            all_mr.append(np.full(len(keys), mr, dtype=np.int32))
            all_pm.append(phi_m)

        k_cat = np.concatenate(all_keys)
        mr_cat = np.concatenate(all_mr)
        pm_cat = np.concatenate(all_pm)
        order = np.argsort(k_cat, kind="mergesort")
        s_keys = k_cat[order]
        self.sorted_mr = mr_cat[order]
        self.sorted_pm = pm_cat[order]

        uniq, starts = np.unique(s_keys, return_index=True)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(s_keys)
        self.uniq_keys = uniq
        self.starts = starts
        self.ends = ends

    def match(
        self,
        scene_pts: np.ndarray,
        scene_norms: np.ndarray,
        ref_step: int = 5,
        top_k: int = 8,
        cluster_trans_thresh: float | None = None,
        cluster_rot_thresh_deg: float = 20.0,
    ) -> list[PoseHypothesis]:
        """Match scene point cloud against trained model and return Top-K clustered poses."""
        assert self.model_pts is not None
        n_model = len(self.model_pts)
        n_scene = len(scene_pts)
        if n_scene < 10:
            return []

        if cluster_trans_thresh is None:
            cluster_trans_thresh = 0.15 * self.diameter

        candidates: list[PoseHypothesis] = []
        ref_indices = range(0, n_scene, max(1, ref_step))

        for sr in ref_indices:
            p_sr = scene_pts[sr]
            n_sr = scene_norms[sr]
            _, d_norm, a1, a2, a3, phi_s = _compute_pair_features(
                p_sr, n_sr, scene_pts, scene_norms, self.d_min
            )
            keys = _quantize_ppf(
                d_norm, a1, a2, a3, self.d_step, self.angle_step, self.n_angle
            )

            acc = np.zeros((n_model, self.n_angle), dtype=np.int32)
            pos = np.searchsorted(self.uniq_keys, keys)
            valid_hit = (pos < len(self.uniq_keys))
            pos_v = pos[valid_hit]
            keys_v = keys[valid_hit]
            phi_v = phi_s[valid_hit]
            exact = self.uniq_keys[pos_v] == keys_v
            for p_idx, ps in zip(pos_v[exact].tolist(), phi_v[exact].tolist()):
                s0, s1 = int(self.starts[p_idx]), int(self.ends[p_idx])
                mr_arr = self.sorted_mr[s0:s1]
                pm_arr = self.sorted_pm[s0:s1]
                alpha = (pm_arr - ps) % (2.0 * np.pi)
                ab = np.clip((alpha / self.alpha_step).astype(np.int32), 0, self.n_angle - 1)
                np.add.at(acc, (mr_arr, ab), 1)

            max_votes = int(acc.max())
            if max_votes == 0:
                continue
            # Keep peaks >= 90% of max votes for this reference point
            peak_mr, peak_ab = np.where(acc >= max(1, int(0.9 * max_votes)))
            R_s2g = _rot_align_to_x(n_sr)
            for mr, ab in zip(peak_mr.tolist(), peak_ab.tolist()):
                alpha = (ab + 0.5) * self.alpha_step
                R_m2g = self.model_R_g[mr]
                R = R_s2g.T @ _rot_x(-alpha) @ R_m2g
                t = p_sr - R @ self.model_pts[mr]
                candidates.append(PoseHypothesis(R=R, t=t, score=float(acc[mr, ab])))

        # Pose clustering (greedy NMS + weighted/max cluster scoring)
        candidates.sort(key=lambda h: h.score, reverse=True)
        clusters: list[tuple[PoseHypothesis, float]] = []
        cos_thresh = np.cos(np.radians(cluster_rot_thresh_deg))

        for cand in candidates:
            matched_idx = -1
            for i, (rep, _) in enumerate(clusters):
                if np.linalg.norm(cand.t - rep.t) <= cluster_trans_thresh:
                    trace_val = 0.5 * (np.trace(cand.R @ rep.R.T) - 1.0)
                    if trace_val >= cos_thresh:
                        matched_idx = i
                        break
            if matched_idx >= 0:
                rep, total_score = clusters[matched_idx]
                clusters[matched_idx] = (rep, total_score + cand.score)
            else:
                clusters.append((cand, cand.score))

        clusters.sort(key=lambda x: x[1], reverse=True)
        return [
            PoseHypothesis(R=rep.R, t=rep.t, score=total_score)
            for rep, total_score in clusters[:top_k]
        ]
