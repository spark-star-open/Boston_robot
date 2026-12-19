"""Read T-LESS data in the BOP directory layout.

BOP meshes and translations are in millimetres. Depth images contain integer
samples and must be multiplied by the per-image depth_scale to obtain mm.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GroundTruthPose:
    obj_id: int
    pose: np.ndarray  # 4x4 model-to-camera transform; translation in mm


@dataclass(frozen=True)
class BOPFrame:
    depth: np.ndarray  # raw depth image, before multiplying by depth_scale
    K: np.ndarray
    depth_scale: float
    ground_truth: list[GroundTruthPose]


def _json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


class BOPDataset:
    """Access a T-LESS dataset root containing test_primesense and models_*.

    ``model_type`` can be ``reconst``, ``cad`` or ``eval``.
    """

    def __init__(self, root, model_type="reconst"):
        self.root = Path(root)
        if model_type not in {"reconst", "cad", "eval"}:
            raise ValueError("model_type must be reconst, cad, or eval")
        self.model_type = model_type

    def load_frame(self, scene_id: int, image_id: int) -> BOPFrame:
        scene = self.root / "test_primesense" / f"{scene_id:06d}"
        camera_path = scene / "scene_camera.json"
        camera_entries = _json(camera_path)
        key = str(image_id)
        if key not in camera_entries:
            raise KeyError(f"Image {image_id} not found in {camera_path}")
        camera = camera_entries[key]
        K = np.asarray(camera["cam_K"], dtype=np.float64).reshape(3, 3)
        depth_scale = float(camera["depth_scale"])
        if not np.isfinite(depth_scale) or depth_scale <= 0:
            raise ValueError(f"Invalid depth scale for image {image_id}: {depth_scale}")

        depth_path = scene / "depth" / f"{image_id:06d}.png"
        if not depth_path.is_file():
            raise FileNotFoundError(depth_path)
        import cv2
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2:
            raise ValueError(f"Cannot read single-channel depth image: {depth_path}")

        gt_path = scene / "scene_gt.json"
        ground_truth = []
        if gt_path.is_file():
            for entry in _json(gt_path).get(key, []):
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = np.asarray(entry["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                pose[:3, 3] = np.asarray(entry["cam_t_m2c"], dtype=np.float64).reshape(3)
                ground_truth.append(GroundTruthPose(int(entry["obj_id"]), pose))
        return BOPFrame(depth, K, depth_scale, ground_truth)

    def model_path(self, obj_id: int) -> Path:
        path = self.root / f"models_{self.model_type}" / f"obj_{obj_id:06d}.ply"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def load_model(self, obj_id: int) -> np.ndarray:
        """Return model mesh vertices as an N x 3 array in millimetres."""
        path = self.model_path(obj_id)
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(path))
        vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(f"No model vertices found in {path}")
        return vertices
