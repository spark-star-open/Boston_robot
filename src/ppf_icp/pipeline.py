"""One-case real-data pipeline: depth back-projection, PPF, ICP, evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .geometry import is_valid_rotation, split_homogeneous
from .icp import ICPResult, run_icp
from .io_tless import Instance, TlessDataset, load_eval_points
from .metrics import mssd_mm, pose_errors, symmetry_transforms
from .ppf import Candidate, load_oriented_model, match_coarse, train_detector


@dataclass
class SceneInput:
    instance: Instance
    xyz_mm: np.ndarray
    oriented: np.ndarray
    K: np.ndarray
    info: dict
    flipped_normal_fraction: float
    preprocess_seconds: float


def prepare_scene(ds: TlessDataset, inst: Instance, cfg: dict) -> SceneInput:
    t0 = time.perf_counter()
    xyz, K, info = ds.backproject(inst)
    n = len(xyz)
    pc = np.zeros((n, 6), dtype=np.float32)
    pc[:, :3] = xyz.astype(np.float32)
    norm_cfg = cfg["scene_preprocessing"]
    _, out = cv2.ppf_match_3d.computeNormalsPC3d(
        pc,
        int(norm_cfg["normal_neighbors"]),
        False,
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    out = np.asarray(out, dtype=np.float32)
    if out.shape != (n, 6):
        raise ValueError(f"unexpected normal array shape {out.shape}, expected {(n, 6)}")
    nrm = out[:, 3:6]
    dots = np.einsum("ij,ij->i", nrm.astype(np.float64), xyz)
    flip = dots > 0.0
    nrm[flip] *= -1.0
    flipped_fraction = float(flip.mean())
    # PCA normals can be numerically zero at a few degenerate points.  They
    # are invalid inputs, not data cases to hide: drop them and count them.
    norm_ok = np.isfinite(out).all(axis=1) & (np.linalg.norm(nrm, axis=1) > 1e-6)
    if not norm_ok.all():
        info["dropped_degenerate_normals"] = int((~norm_ok).sum())
        xyz = xyz[norm_ok]
        out = out[norm_ok]
    else:
        info["dropped_degenerate_normals"] = 0
    oriented = np.ascontiguousarray(out, dtype=np.float32)
    info["normal_neighbors"] = int(norm_cfg["normal_neighbors"])
    info["oriented_cloud_points"] = int(len(oriented))
    info["flipped_normal_fraction"] = flipped_fraction
    return SceneInput(
        instance=inst,
        xyz_mm=xyz,
        oriented=oriented,
        K=K,
        info=info,
        flipped_normal_fraction=flipped_fraction,
        preprocess_seconds=time.perf_counter() - t0,
    )


def coarse_pose(
    detector: object, scene: SceneInput, cfg: dict
) -> tuple[Candidate, dict]:
    p = cfg["ppf"]
    result = match_coarse(
        detector,
        scene.oriented,
        relative_scene_sample_step=float(p["relative_scene_sample_step"]),
        relative_scene_distance_step=float(p["relative_scene_distance_step"]),
    )
    if result.chosen is None:
        raise RuntimeError("PPF returned no pose candidate")
    T = result.chosen.pose
    if not is_valid_rotation(split_homogeneous(T)[0]):
        raise RuntimeError("PPF returned a non-orthonormal rotation")
    diag = {
        "candidates_returned": result.candidates_returned,
        "top1_votes": result.chosen.votes,
        "top2_votes": result.top[1].votes if len(result.top) > 1 else None,
        "top3_votes": result.top[2].votes if len(result.top) > 2 else None,
        "top1_native_residual": result.chosen.residual,
        "top1_model_index": result.chosen.model_index,
        "top1_alpha": result.chosen.alpha,
        "ppf_match_seconds": result.match_seconds,
    }
    return result.chosen, diag


def build_detector(model6: np.ndarray, cfg: dict) -> tuple[object, dict]:
    p = cfg["ppf"]
    cv2.setRNGSeed(int(cfg["primary_sample"]["seed"]))
    t0 = time.perf_counter()
    det = train_detector(
        model6,
        relative_sampling_step=float(p["relative_sampling_step"]),
        relative_distance_step=float(p["relative_distance_step"]),
        num_angles=int(p["num_angles"]),
    )
    return det, {"train_seconds": time.perf_counter() - t0}


def run_icp_variants(
    model_xyz: np.ndarray, scene_xyz: np.ndarray, T0: np.ndarray, cfg: dict
) -> tuple[ICPResult, ICPResult, dict]:
    t0 = time.perf_counter()
    plain = run_icp(
        model_xyz,
        scene_xyz,
        T0,
        variant="plain",
        max_iter=int(cfg["icp"]["max_iter"]),
        convergence_rot_deg=float(cfg["icp"]["convergence_rot_deg"]),
        convergence_trans_mm=float(cfg["icp"]["convergence_trans_mm"]),
    )
    t1 = time.perf_counter()
    trimmed = run_icp(
        model_xyz,
        scene_xyz,
        T0,
        variant="trimmed",
        max_iter=int(cfg["icp"]["max_iter"]),
        trim_fraction=float(cfg["icp"]["trim_fraction_exploratory"]),
        convergence_rot_deg=float(cfg["icp"]["convergence_rot_deg"]),
        convergence_trans_mm=float(cfg["icp"]["convergence_trans_mm"]),
    )
    t2 = time.perf_counter()
    return plain, trimmed, {
        "icp_plain_seconds": t1 - t0,
        "icp_trimmed_seconds": t2 - t1,
    }


class MetricContext:
    """Cache official evaluation points and symmetry transforms by object."""

    def __init__(self, ds: TlessDataset, cfg: dict):
        self.ds = ds
        self.cfg = cfg
        self._eval: dict[int, np.ndarray] = {}
        self._fast: dict[int, np.ndarray] = {}
        self._sym_full: dict[int, list] = {}
        self._sym_fast: dict[int, list] = {}

    def full_eval_points(self, obj_id: int) -> np.ndarray:
        if obj_id not in self._eval:
            self._eval[obj_id] = load_eval_points(self.ds, obj_id)
        return self._eval[obj_id]

    def fast_eval_points(self, obj_id: int) -> np.ndarray:
        if obj_id not in self._fast:
            pts = self.full_eval_points(obj_id)
            n = int(self.cfg["metrics"]["trajectory_error_approx"]["points_per_model"])
            idx = np.unique(np.linspace(0, len(pts) - 1, n).round().astype(int))
            self._fast[obj_id] = pts[idx]
        return self._fast[obj_id]

    def syms_full(self, obj_id: int) -> list:
        if obj_id not in self._sym_full:
            info = self.ds.info[str(obj_id)]
            self._sym_full[obj_id] = symmetry_transforms(
                info, float(self.cfg["metrics"]["max_sym_disc_step"])
            )
        return self._sym_full[obj_id]

    def syms_fast(self, obj_id: int) -> list:
        if obj_id not in self._sym_fast:
            info = self.ds.info[str(obj_id)]
            self._sym_fast[obj_id] = symmetry_transforms(
                info, float(self.cfg["metrics"]["trajectory_error_approx"]["max_sym_disc_step"])
            )
        return self._sym_fast[obj_id]

    def endpoints(self, obj_id: int, T_gt: np.ndarray, poses: dict[str, np.ndarray]) -> list[dict]:
        pts = self.full_eval_points(obj_id)
        syms = self.syms_full(obj_id)
        d = float(self.ds.info[str(obj_id)]["diameter"])
        out = []
        for name, T in poses.items():
            m = pose_errors(T, T_gt, pts, syms, d, compute_adds=True)
            m.update(
                variant=name,
                correct_mssd=bool(m["mssd_norm"] < 0.10),
            )
            out.append(m)
        return out

    def fast_mssd(self, obj_id: int, T: np.ndarray, T_gt: np.ndarray) -> float:
        return mssd_mm(T, T_gt, self.fast_eval_points(obj_id), self.syms_fast(obj_id))
