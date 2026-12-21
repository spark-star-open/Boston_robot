"""Read-only access to the real T-LESS BOP-scenewise archives."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .geometry import as_homogeneous
from .ply import read_ply_vertices


@dataclass(frozen=True)
class Instance:
    scene_id: int
    im_id: int
    gt_id: int
    obj_id: int
    visib_fract: float

    @property
    def case_id(self) -> str:
        return (
            f"s{self.scene_id:06d}_i{self.im_id:06d}_"
            f"g{self.gt_id:06d}_o{self.obj_id:06d}"
        )


class TlessDataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.test_root = self.root / "test_primesense"
        self.info = json.loads((self.root / "models_cad" / "models_info.json").read_text())
        self.targets = json.loads((self.root / "test_targets_bop19.json").read_text())

    @lru_cache(maxsize=None)
    def _json(self, scene_id: int, filename: str):
        p = self.test_root / f"{scene_id:06d}" / filename
        return json.loads(p.read_text())

    def scene(self, scene_id: int) -> dict[int, list[dict]]:
        return {int(k): v for k, v in self._json(scene_id, "scene_gt.json").items()}

    def gt_info(self, scene_id: int) -> dict[int, list[dict]]:
        return {int(k): v for k, v in self._json(scene_id, "scene_gt_info.json").items()}

    def cameras(self, scene_id: int) -> dict[int, dict]:
        return {int(k): v for k, v in self._json(scene_id, "scene_camera.json").items()}

    def gt_pose(self, inst: Instance) -> np.ndarray:
        g = self.scene(inst.scene_id)[inst.im_id][inst.gt_id]
        if g["obj_id"] != inst.obj_id:
            raise ValueError(f"ground-truth index changed for {inst.case_id}")
        return as_homogeneous(
            np.asarray(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3),
            np.asarray(g["cam_t_m2c"], dtype=np.float64).reshape(3),
        )

    def iter_instances(self) -> Iterator[Instance]:
        for sdir in sorted(self.test_root.iterdir()):
            if not sdir.is_dir():
                continue
            scene_id = int(sdir.name)
            gts = self.scene(scene_id)
            infos = self.gt_info(scene_id)
            for im_id in sorted(gts):
                for gt_id, g in enumerate(gts[im_id]):
                    yield Instance(
                        scene_id=scene_id,
                        im_id=im_id,
                        gt_id=gt_id,
                        obj_id=int(g["obj_id"]),
                        visib_fract=float(infos[im_id][gt_id]["visib_fract"]),
                    )

    def bop19_target_keys(self) -> set[tuple[int, int, int]]:
        return {(int(t["scene_id"]), int(t["im_id"]), int(t["obj_id"])) for t in self.targets}

    def mask_and_depth(self, inst: Instance) -> tuple[np.ndarray, np.ndarray]:
        base = self.test_root / f"{inst.scene_id:06d}"
        mask = cv2.imread(
            str(base / "mask_visib" / f"{inst.im_id:06d}_{inst.gt_id:06d}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        depth_raw = cv2.imread(
            str(base / "depth" / f"{inst.im_id:06d}.png"), cv2.IMREAD_UNCHANGED
        )
        if mask is None or depth_raw is None:
            raise FileNotFoundError(f"missing mask/depth for {inst.case_id}")
        return mask > 0, depth_raw

    def backproject(
        self, inst: Instance, *, mask: np.ndarray | None = None, depth_raw: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Return valid observed XYZ (mm), K, and data-quality counts."""
        if mask is None or depth_raw is None:
            mask, depth_raw = self.mask_and_depth(inst)
        cam = self.cameras(inst.scene_id)[inst.im_id]
        K = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
        scale = float(cam["depth_scale"])
        z = depth_raw.astype(np.float64) * scale
        valid = mask & (z > 0) & np.isfinite(z)
        vs, us = np.nonzero(valid)
        zz = z[vs, us]
        xx = (us.astype(np.float64) - K[0, 2]) * zz / K[0, 0]
        yy = (vs.astype(np.float64) - K[1, 2]) * zz / K[1, 1]
        xyz = np.column_stack((xx, yy, zz)).astype(np.float64)
        n_mask = int(mask.sum())
        info = {
            "mask_px": n_mask,
            "valid_depth_px": int(valid.sum()),
            "depth_valid_fraction": float(valid.sum()) / max(1, n_mask),
            "depth_scale_mm": scale,
        }
        return xyz, K, info


def load_eval_points(dataset: TlessDataset, obj_id: int) -> np.ndarray:
    path = dataset.root / "models_eval" / f"obj_{obj_id:06d}.ply"
    return read_ply_vertices(path, ("x", "y", "z"))
