"""Run a single T-LESS pose estimate with a supplied mask. No pose labels are read."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from evaluate import proper_pose
from sampling import DATA, ROOT, model_info, points, read
from shortlist import indices
from surface import sample_surface

from ppf_icp.registration import _cloud
from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible


def observation(scene, image, index=None, mask_file=None):
    if (index is None) == (mask_file is None):
        raise ValueError("Supply exactly one mask")
    folder = ROOT / f"test_primesense/{scene:06}"
    camera = read(folder / "scene_camera.json")[str(image)]
    mask_path = (
        mask_file
        if mask_file is not None
        else folder / f"mask_visib/{image:06}_{index:06}.png"
    )
    depth = cv2.imread(str(folder / f"depth/{image:06}.png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if depth is None or mask is None or mask.shape != depth.shape or mask.ndim != 2:
        raise ValueError(
            "Depth and binary single-channel mask must have the same dimensions"
        )
    return (
        depth * float(camera["depth_scale"]),
        mask > 0,
        np.reshape(camera["cam_K"], (3, 3)),
    )


class Predictor:
    """Reuse one trained PPF model for many frames of a known object."""

    def __init__(self, obj, weights=(0.6, 0.2, 0.1, 0.1)):
        import open3d as o3d

        self.obj = obj
        self.weights = np.array(weights, float)
        if (
            self.weights.shape != (4,)
            or not np.isclose(self.weights.sum(), 1)
            or np.any(self.weights < 0)
        ):
            raise ValueError("Expected four nonnegative normalized weights")
        mesh = o3d.io.read_triangle_mesh(str(DATA.model_path(obj)))
        self.diameter = model_info()[str(obj)]["diameter"]
        self.model, self.normals = sample_surface(mesh)
        self.detector = cv2.ppf_match_3d.PPF3DDetector(0.075, 0.05, 30)
        self.detector.trainModel(
            np.ascontiguousarray(
                np.hstack([self.model, self.normals]), dtype=np.float32
            )
        )

    def predict(self, depth, mask, K, *, mode="robust", top=5, rule="score"):
        if (
            top not in range(1, 21)
            or mode not in ("robust", "zbuf")
            or rule not in ("score", "votes", "hybrid")
        ):
            raise ValueError("Unsupported mode, budget, or selection rule")
        start = perf_counter()
        xyz = points(depth, mask, K, "s2r5vox")
        proposals = []
        if len(xyz) >= 3:
            cloud = _cloud(xyz, 5.0, 30, scene=True)
            sn = np.asarray(cloud.normals).copy()
            data = np.ascontiguousarray(np.hstack([xyz, sn]), dtype=np.float32)
            for p in sorted(
                self.detector.match(data, 0.05, 0.03), key=lambda x: -x.numVotes
            ):
                if np.isfinite(p.pose).all():
                    proposals.append(proper_pose(p.pose))
                if len(proposals) == 20:
                    break
        result = {
            "object": self.obj,
            "rule": rule,
            "mode": mode,
            "budget": top,
            "n_ppf": len(proposals),
            "ranks": [],
            "choice": None,
        }
        if proposals:
            verifier = Verifier(self.model, xyz, depth, mask, K, self.diameter)
            if rule == "votes":
                proposals = proposals[:top]
            features = [verifier.features(p) for p in proposals]
            selected = indices(features, self.weights, top, rule)
            result["ranks"] = [i + 1 for i in selected]
            options = []
            for i in selected:
                p = proposals[i]
                q = refine_visible(
                    self.model[:4000],
                    self.normals[:4000],
                    xyz,
                    sn,
                    p,
                    K,
                    depth.shape,
                    mode,
                )
                for stage, pose, f in [
                    (mode, q, verifier.features(q)),
                    ("pre", p, features[i]),
                ]:
                    options.append(
                        {
                            "ppf_rank": i + 1,
                            "stage": stage,
                            "score": float(np.dot(f, self.weights)),
                            "features": list(map(float, f)),
                            "model_to_camera_mm": pose.tolist(),
                        }
                    )
            result["choice"] = max(
                options, key=lambda v: (v["score"], v["stage"] != "pre")
            )
        return result | {"predict_s": perf_counter() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=int, required=True)
    p.add_argument("--image", type=int, required=True)
    p.add_argument("--object", type=int, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--mask-index",
        type=int,
        help="Assisted experiment with a reference visible mask",
    )
    source.add_argument(
        "--mask-file", type=Path, help="External binary single-channel PNG"
    )
    p.add_argument("--top", type=int, choices=range(1, 21), default=5)
    p.add_argument("--rule", choices=["score", "votes", "hybrid"], default="score")
    p.add_argument("--mode", choices=["zbuf", "robust"], default="robust")
    args = p.parse_args()
    observation_data = observation(
        args.scene, args.image, args.mask_index, args.mask_file
    )
    start = perf_counter()
    predictor = Predictor(args.object)
    train = perf_counter() - start
    prediction = predictor.predict(
        *observation_data, mode=args.mode, top=args.top, rule=args.rule
    )
    print(json.dumps(prediction | {"setup_s": train}, indent=2, allow_nan=False))
