"""Fixed T-LESS splits and resumable, model-reusing OpenCV PPF acquisition."""

import json
import os
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ppf_icp.dataset import BOPDataset
from ppf_icp.geometry import depth_to_points
from ppf_icp.registration import _cloud

ROOT = Path(os.environ.get("TLESS_ROOT", "data/tless"))
OUT = Path(os.environ.get("RELIABILITY_OUT", "results/reliability"))
DATA = BOPDataset(ROOT, "cad")


@lru_cache(None)
def model_info():
    return read(ROOT / "models_cad/models_info.json")


BASE = "s4r5raw"
cv2.setNumThreads(1)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(value, allow_nan=False))
    pending.replace(path)


def read(path):
    return json.loads(path.read_text())


def make_splits():
    # Fixed objects and per-object quotas. Round-robin through visibility
    # strata and scenes to cover harder instances without choosing by results.
    splits = {}
    for name, scenes, objects, n in [
        ("dev", range(1, 4), [2, 25, 5, 18], 25),
        (
            "test",
            range(4, 16),
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18, 19, 21, 22, 23, 25, 27, 28],
            24,
        ),
    ]:
        pool = defaultdict(lambda: defaultdict(list))
        for s in scenes:
            folder = ROOT / f"test_primesense/{s:06}"
            gt, info = (
                read(folder / f"scene_gt{suffix}.json") for suffix in ["", "_info"]
            )
            for file in sorted((folder / "depth").glob("*.png")):
                i = int(file.stem)
                for j, entry in enumerate(gt[str(i)]):
                    o = entry["obj_id"]
                    item = info[str(i)][j]
                    v = item["visib_fract"]
                    if o not in objects or v < 0.1:
                        continue
                    key = f"{s:02}_{i:04}_{j:02}"
                    pool[o][(s, int(v >= 0.5) + int(v >= 0.85))].append(
                        {
                            "key": key,
                            "s": s,
                            "i": i,
                            "j": j,
                            "o": o,
                            "v": v,
                            "valid_fraction": item["px_count_valid"]
                            / max(1, item["px_count_all"]),
                        }
                    )
        rng = random.Random(261211)
        rows = []
        for o in objects:
            bins = pool[o]
            for group in bins.values():
                rng.shuffle(group)
            selected = []
            if name == "dev" and o == 2:
                for i in (1, 418):
                    group = next(
                        g for g in bins.values() if any(x["i"] == i for x in g)
                    )
                    selected.append(
                        group.pop(next(k for k, x in enumerate(group) if x["i"] == i))
                    )
            while len(selected) < n:
                active = [g for g in bins.values() if g]
                if not active:
                    raise ValueError(f"not enough frames for object {o}")
                rng.shuffle(active)
                selected.extend(g.pop() for g in active[: n - len(selected)])
            rows.extend(selected)
        splits[name] = rows
    splits["debug"] = splits["dev"][:10]
    return splits


@lru_cache(None)
def metadata(s):
    folder = ROOT / f"test_primesense/{s:06}"
    return folder, read(folder / "scene_camera.json"), read(folder / "scene_gt.json")


def frame(r):
    folder, cameras, gt = metadata(r["s"])
    i, j = r["i"], r["j"]
    camera = cameras[str(i)]
    obj = gt[str(i)][j]
    assert obj["obj_id"] == r["o"]
    depth = cv2.imread(str(folder / f"depth/{i:06}.png"), -1)
    mask = cv2.imread(str(folder / f"mask_visib/{i:06}_{j:06}.png"), -1)
    if depth is None or mask is None or mask.shape != depth.shape:
        raise ValueError(f"missing/invalid image {r}")
    pose = np.eye(4)
    pose[:3, :3] = np.reshape(obj["cam_R_m2c"], (3, 3))
    pose[:3, 3] = obj["cam_t_m2c"]
    return (
        depth * float(camera["depth_scale"]),
        mask > 0,
        np.reshape(camera["cam_K"], (3, 3)),
        pose,
    )


def points(depth, mask, K, setting):
    stride, method = int(setting[1]), setting[3:].lstrip("0123456789")
    xyz = depth_to_points(np.where(mask, depth, 0), K, stride=stride)
    if method == "sor" and len(xyz) > 10:
        distances = cKDTree(xyz).query(xyz, k=11)[0][:, 1:].mean(axis=1)
        xyz = xyz[distances <= distances.mean() + 1.5 * distances.std()]
    elif method == "vox" and len(xyz):
        _, idx, counts = np.unique(
            np.floor(xyz / 2.0), axis=0, return_inverse=True, return_counts=True
        )
        xyz = np.column_stack(
            [np.bincount(idx.ravel(), weights=x) / counts for x in xyz.T]
        )
    elif method not in ("raw", "sor", "vox"):
        raise ValueError(method)
    return xyz


def with_normals(xyz, radius, scene):
    cloud = _cloud(xyz, radius, 30, scene=scene)
    return np.ascontiguousarray(
        np.hstack((xyz, np.asarray(cloud.normals))), dtype=np.float32
    )


def folder_for(o, step, radius):
    return OUT / "ppf" / f"o{o:02}_m{step}_r{radius}"


def acquire(rows, o, step, radius, settings):
    folder = folder_for(o, step, radius)
    jobs = [
        (r, f"s{s}r{radius}{method}")
        for r in rows
        if r["o"] == o
        for s, method in settings
    ]
    jobs = [(r, c) for r, c in jobs if not (folder / c / (r["key"] + ".json")).exists()]
    if not jobs:
        return
    import open3d as o3d
    from surface import sample_surface

    surface = str(step).startswith("mesh")
    value = int(str(step).removeprefix("mesh")) / 1000
    if surface:
        mesh = o3d.io.read_triangle_mesh(str(DATA.model_path(o)))
        model, normals = sample_surface(mesh)
    else:
        model = DATA.load_model(o)
    print(f"training {folder.name} for {len(jobs)} records", flush=True)
    start = perf_counter()
    detector = cv2.ppf_match_3d.PPF3DDetector(value, 0.05, 30)
    detector.trainModel(
        np.ascontiguousarray(np.hstack((model, normals)), dtype=np.float32)
        if surface
        else with_normals(model, radius, False)
    )
    train = perf_counter() - start
    print(f"trained {folder.name} {train:.2f}s", flush=True)
    for k, (r, c) in enumerate(jobs):
        depth, mask, K, _ = frame(r)
        t = perf_counter()
        xyz = points(depth, mask, K, c)
        found = []
        if len(xyz) >= 3:
            matches = detector.match(with_normals(xyz, radius, True), 0.05, 0.03)
            for item in sorted(matches, key=lambda x: -x.numVotes):
                pose = np.asarray(item.pose).reshape(4, 4)
                if np.isfinite(pose).all():
                    found.append([int(item.numVotes), pose.tolist()])
                if len(found) == 20:
                    break
        elapsed = perf_counter() - t
        write(
            folder / c / (r["key"] + ".json"),
            {
                "row": r,
                "setting": c,
                "model_step": value,
                "surface": surface,
                "n": len(xyz),
                "train": train,
                "match": elapsed,
                "poses": found,
            },
        )
        if k % 25 == 0 or k == len(jobs) - 1:
            print(
                folder.name,
                k + 1,
                len(jobs),
                r["key"],
                c,
                len(xyz),
                len(found),
                round(elapsed, 3),
                flush=True,
            )


if __name__ == "__main__":
    splits = make_splits()
    if (OUT / "splits.json").exists():
        assert read(OUT / "splits.json") == splits
    else:
        write(OUT / "splits.json", splits)
    for name, rows in splits.items():
        print(name, len(rows), sorted({r["s"] for r in rows}), flush=True)
