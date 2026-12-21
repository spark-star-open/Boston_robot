"""Thin, reproducible wrapper around OpenCV's PPF-3D matcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from .ply import read_ply_vertices


@dataclass
class Candidate:
    pose: np.ndarray
    votes: int
    residual: float
    model_index: int
    alpha: float


@dataclass
class MatchResult:
    chosen: Candidate | None
    candidates_returned: int
    candidates_used_top: int
    match_seconds: float
    top: list[Candidate]


def load_oriented_model(root: str | Path, obj_id: int, *, source: str = "models_cad") -> np.ndarray:
    path = Path(root) / source / f"obj_{obj_id:06d}.ply"
    pts = read_ply_vertices(path, ("x", "y", "z", "nx", "ny", "nz"))
    if pts.ndim != 2 or pts.shape[1] != 6 or len(pts) == 0:
        raise ValueError(f"model {obj_id} did not load as Nx6 oriented points: {pts.shape}")
    return np.asarray(pts, dtype=np.float32)


def train_detector(
    model6: np.ndarray,
    *,
    relative_sampling_step: float,
    relative_distance_step: float,
    num_angles: int,
) -> object:
    detector = cv2.ppf_match_3d.PPF3DDetector(
        float(relative_sampling_step), float(relative_distance_step), int(num_angles)
    )
    detector.trainModel(np.asarray(model6, dtype=np.float32))
    return detector


def match_coarse(
    detector: object,
    scene6: np.ndarray,
    *,
    relative_scene_sample_step: float,
    relative_scene_distance_step: float,
    keep_top: int = 5,
) -> MatchResult:
    t0 = time.perf_counter()
    raw = detector.match(
        np.asarray(scene6, dtype=np.float32),
        float(relative_scene_sample_step),
        float(relative_scene_distance_step),
    )
    elapsed = time.perf_counter() - t0
    # OpenCV returns a tuple of Pose3D objects.  Do not assume its order is a
    # contract: sort explicitly by PPF votes, then native residual, then order.
    cands = []
    for order, p in enumerate(raw):
        T = np.asarray(p.pose, dtype=np.float64).reshape(4, 4).copy()
        T[3] = [0.0, 0.0, 0.0, 1.0]
        cands.append(
            (
                -int(p.numVotes),
                float(p.residual),
                order,
                Candidate(T, int(p.numVotes), float(p.residual), int(p.modelIndex), float(p.alpha)),
            )
        )
    cands.sort(key=lambda z: z[:3])
    ordered = [z[3] for z in cands]
    return MatchResult(
        chosen=ordered[0] if ordered else None,
        candidates_returned=len(ordered),
        candidates_used_top=min(keep_top, len(ordered)),
        match_seconds=elapsed,
        top=ordered[:keep_top],
    )
