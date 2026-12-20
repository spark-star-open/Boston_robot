"""T-LESS dataset I/O, PLY model loading, and RGB-D point cloud utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_ply_ascii(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices (N, 3) and normals (N, 3) from an ASCII T-LESS CAD PLY file."""
    path = Path(path)
    num_vertices = 0
    header_end = 0
    with path.open("rb") as f:
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                num_vertices = int(line.split()[-1])
            elif line == "end_header":
                header_end = f.tell()
                break

    data = np.loadtxt(path, skiprows=0, max_rows=num_vertices, comments=None,
                      dtype=np.float64,
                      converters=None) if False else None
    # Fast read after header_end
    with path.open("rb") as f:
        f.seek(header_end)
        arr = np.fromfile(f, sep=" ", count=num_vertices * 6, dtype=np.float64)
    arr = arr.reshape(num_vertices, 6)
    pts = arr[:, :3]
    norms = arr[:, 3:6]
    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.divide(norms, np.maximum(n_len, 1e-12))
    return pts, norms


def voxel_downsample(
    pts: np.ndarray,
    normals: np.ndarray | None = None,
    voxel_size: float = 4.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Downsample point cloud by averaging points (and normals) inside each voxel."""
    if len(pts) == 0 or voxel_size <= 0:
        return pts, normals
    coords = np.floor(pts / voxel_size).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    out_pts = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(out_pts, inv, pts)
    out_pts /= counts[:, None]

    out_norms = None
    if normals is not None:
        out_norms = np.zeros((n_vox, 3), dtype=np.float64)
        np.add.at(out_norms, inv, normals)
        n_len = np.linalg.norm(out_norms, axis=1, keepdims=True)
        out_norms = np.divide(out_norms, np.maximum(n_len, 1e-12))
    return out_pts, out_norms


def estimate_depth_normals(xyz_map: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Estimate smooth surface normals from an organized (H, W, 3) point map."""
    dz_dx = np.zeros_like(xyz_map)
    dz_dy = np.zeros_like(xyz_map)
    dz_dx[:, 1:-1] = xyz_map[:, 2:] - xyz_map[:, :-2]
    dz_dy[1:-1, :] = xyz_map[2:, :] - xyz_map[:-2, :]

    # Check 4-neighbor validity so we don't differentiate across depth jumps / borders
    v = valid_mask
    grad_valid = np.zeros(v.shape, dtype=bool)
    grad_valid[1:-1, 1:-1] = (
        v[1:-1, :-2] & v[1:-1, 2:] & v[:-2, 1:-1] & v[2:, 1:-1]
    )
    # Cross product: dy x dx points toward camera (-z) in right-handed image coords
    normals = np.cross(dz_dy, dz_dx)
    n_len = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.divide(normals, np.maximum(n_len, 1e-12))

    # Orient normals toward camera (dot(n, -xyz) > 0)
    dot_cam = np.sum(normals * (-xyz_map), axis=2, keepdims=True)
    normals = np.where(dot_cam < 0, -normals, normals)
    # Fallback normal for invalid boundary pixels: point toward camera
    cam_dir = -xyz_map / np.maximum(np.linalg.norm(xyz_map, axis=2, keepdims=True), 1e-12)
    normals = np.where(grad_valid[..., None] & (n_len > 1e-8), normals, cam_dir)
    return normals


def depth_mask_to_pointcloud(
    depth_raw: np.ndarray,
    mask: np.ndarray,
    cam_K: np.ndarray,
    depth_scale: float,
    erode_px: int = 0,
    z_min: float = 100.0,
    z_max: float = 3000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project masked depth pixels into 3D camera coordinates (mm) with normals."""
    m = mask > 0
    if erode_px > 0:
        kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
        m = cv2.erode(m.astype(np.uint8), kernel, iterations=1) > 0

    z = depth_raw.astype(np.float64) * depth_scale
    valid = (z > z_min) & (z < z_max)

    h, w = z.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    fx, fy = cam_K[0, 0], cam_K[1, 1]
    cx, cy = cam_K[0, 2], cam_K[1, 2]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    xyz_map = np.stack([x, y, z], axis=-1)
    norm_map = estimate_depth_normals(xyz_map, valid)

    sel = m & valid
    return xyz_map[sel], norm_map[sel]


def remove_statistical_outliers(
    pts: np.ndarray,
    normals: np.ndarray | None = None,
    k: int = 12,
    std_ratio: float = 1.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Remove flying-pixel / background outliers using k-NN mean distance."""
    from scipy.spatial import cKDTree

    if len(pts) <= k + 1:
        return pts, normals
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=k + 1)
    mean_d = dists[:, 1:].mean(axis=1)
    thresh = mean_d.mean() + std_ratio * mean_d.std()
    keep = mean_d <= thresh
    return pts[keep], (normals[keep] if normals is not None else None)


def load_models_info(tless_dir: str | Path) -> dict[int, dict[str, Any]]:
    """Load T-LESS models_info.json keyed by integer obj_id."""
    p = Path(tless_dir) / "models_cad" / "models_info.json"
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def load_scene_annotations(
    tless_dir: str | Path, scene_id: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load scene_camera.json, scene_gt.json, and scene_gt_info.json for a scene."""
    sdir = Path(tless_dir) / "test_primesense" / f"{scene_id:06d}"
    with (sdir / "scene_camera.json").open("r", encoding="utf-8") as f:
        cam = json.load(f)
    with (sdir / "scene_gt.json").open("r", encoding="utf-8") as f:
        gt = json.load(f)
    with (sdir / "scene_gt_info.json").open("r", encoding="utf-8") as f:
        gt_info = json.load(f)
    return cam, gt, gt_info
