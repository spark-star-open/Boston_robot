"""Compute independent per-frame candidate measurements, no selection by labels."""

import argparse
import os
import time
from functools import lru_cache
from time import perf_counter

import numpy as np
from sampling import DATA, OUT, folder_for, frame, model_info, points, read, write
from scipy.spatial import cKDTree
from surface import sample_surface

from ppf_icp.mssd import MSSD
from ppf_icp.registration import _cloud, refine_icp
from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible

OLD = "75-s4r5raw"
MODES = ["full", "normal", "zbuf", "robust"]


@lru_cache(maxsize=2)
def data(o):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(DATA.model_path(o)))
    model = np.asarray(mesh.vertices).copy()
    info = model_info()[str(o)]
    return model, MSSD(model, info), info["diameter"], *sample_surface(mesh)


def proper_pose(p):
    # OpenCV may average rotations to a non-orthogonal matrix. Apply the
    # same nearest proper rotation to every method before matching/evaluation.
    pose = np.array(p, dtype=float)
    u, _, vh = np.linalg.svd(pose[:3, :3])
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    pose[:3, :3] = u @ vh
    return pose


def coarse(row, config):
    step, name = config.split("-")
    radius = int(name[3:-3])
    return folder_for(row["o"], step, radius) / name / (row["key"] + ".json")


def result_path(r, config, kind):
    return OUT / "measure" / config / kind / (r["key"] + ".json")


def run_frame(r, config, kind, top=5):
    start = perf_counter()
    path = result_path(r, config, kind)
    if path.exists() and read(path)["limit"] >= top:
        return
    c = read(coarse(r, config))
    assert c["row"] == r
    model, metric, diameter, dense, normals = data(r["o"])
    depth, mask, K, truth = frame(r)
    scene = points(depth, mask, K, c["setting"])
    record = {
        "row": r,
        "config": config,
        "n": len(scene),
        "train": c["train"],
        "match": c["match"],
        "diameter": diameter,
        "limit": top,
        "candidates": [],
    }
    if not c["poses"]:
        write(path, record)
        return
    if kind == "visible":
        t = perf_counter()
        sn = np.asarray(_cloud(scene, 5.0, 30, scene=True).normals).copy()
        tree = cKDTree(scene)
        record["init"] = perf_counter() - t
        t = perf_counter()
        verifier = Verifier(dense, scene, depth, mask, K, diameter)
        record["verify_init"] = perf_counter() - t
    for votes, p in c["poses"][:top]:
        initial = proper_pose(p)
        item = {
            "votes": votes,
            "rotation_fix": float(np.linalg.norm(p - initial)),
            "poses": {},
        }
        for mode in ["pre", "native"] if kind == "native" else ["pre", *MODES]:
            t = perf_counter()
            fitness = rmse = 0.0
            if mode == "pre":
                pose = initial
            elif mode == "native":
                refined = refine_icp(model, scene, initial)
                pose = refined.pose
                fitness, rmse = refined.fitness, refined.inlier_rmse
                if (
                    not np.isfinite(pose).all()
                    or not np.isfinite([fitness, rmse]).all()
                ):
                    raise ValueError(f"Non-finite Open3D result for {r}")
            else:
                pose = refine_visible(
                    dense[:4000],
                    normals[:4000],
                    scene,
                    sn,
                    initial,
                    K,
                    depth.shape,
                    mode,
                )
                # Identical CAD-to-scene score for all refined variants.
                distances = tree.query(
                    model @ pose[:3, :3].T + pose[:3, 3], distance_upper_bound=5.0
                )[0]
                inliers = np.asarray(distances)[np.isfinite(distances)]
                fitness = len(inliers) / len(model)
                rmse = float(np.sqrt(np.mean(inliers**2))) if fitness else 0.0
            seconds = perf_counter() - t
            info = {
                "pose": pose.tolist(),
                "fitness": fitness,
                "rmse": rmse,
                "seconds": seconds,
                "error": metric(pose, truth),
                "translation": float(np.linalg.norm(pose[:3, 3] - truth[:3, 3])),
            }
            if kind == "visible":
                t = perf_counter()
                info["features"] = verifier.features(pose)
                info["score_seconds"] = perf_counter() - t
            item["poses"][mode] = info
        record["candidates"].append(item)
    record["wall"] = perf_counter() - start
    write(path, record)


def run_object(job):
    rows, config, kind, top, deadline = job
    start = time.time()
    for row in rows:
        if time.time() >= deadline:
            return False
        run_frame(row, config, kind, top)
    print(
        time.ctime(),
        config,
        kind,
        rows[0]["o"],
        len(rows),
        round(time.time() - start, 2),
        flush=True,
    )
    return True


def main():
    import multiprocessing as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["debug", "dev", "test"], default="dev")
    parser.add_argument("--config", default=OLD)
    parser.add_argument("--kind", choices=["native", "visible"], default="native")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--available", action="store_true", help="skip pending input records"
    )
    args = parser.parse_args()
    rows = read(OUT / "splits.json")[args.split]
    if args.available:
        rows = [r for r in rows if coarse(r, args.config).exists()]
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    assert 1 <= args.top <= 20
    deadline = float(os.getenv("DEADLINE", "inf"))
    jobs = [(rs, args.config, args.kind, args.top, deadline) for rs in groups.values()]
    print("Scheduled", len(rows), "inputs", len(jobs), "objects", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        if not all(pool.imap_unordered(run_object, jobs)):
            raise SystemExit("Reached deadline")


if __name__ == "__main__":
    main()
