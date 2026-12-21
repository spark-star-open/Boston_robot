"""Test rigid scene-to-CAD ICP from known, deliberately perturbed starting poses."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from trimesh.registration import icp

ROOT = Path(__file__).resolve().parent
ANGLES = (0, 5, 15, 30, 50)
DISTANCES = (0, 5, 10, 20, 30)
N_DIRECTIONS = 3


def direction(rng):
    a = rng.normal(size=3)
    return a / np.linalg.norm(a)


def starts(truth, index):
    rng = np.random.default_rng(8219 + index)
    for repeat in range(N_DIRECTIONS):
        axis, offset = direction(rng), direction(rng)
        for angle in ANGLES:
            for mm in DISTANCES:
                if repeat and not (angle or mm):
                    continue  # a single perfect-start control per observation
                pose = truth.copy()
                pose[:3,:3] = Rotation.from_rotvec(axis*np.deg2rad(angle)).as_matrix() @ truth[:3,:3]
                pose[:3,3] += offset*mm
                yield repeat, angle, mm, pose


def refine(points, model, tree, start, limit):
    # The library sends the observation into model coordinates. Return model-to-camera.
    inverse = np.linalg.inv(start)
    if limit is not None:
        local = points @ inverse[:3,:3].T + inverse[:3,3]
        points = points[tree.query(local)[0] <= limit]
    if len(points) < 30:
        return None, len(points)
    alignment, _, _ = icp(points, model, initial=inverse, scale=False, reflection=False,
                          max_iterations=35, threshold=1e-5)
    return np.linalg.inv(alignment), len(points)


def evaluate(job):
    directory, index, record = job
    model = np.load(directory / f"cad{record['obj']}.npy")
    tree = cKDTree(model)
    with np.load(directory / (record["case"]+".npz")) as data:
        truth = data["truth"]
        clouds = [(k, data[k]) for k in ("clean","wide")]
    rows, transforms = [], []
    for repeat, angle, mm, pose in starts(truth, index):
        for variant, cloud in clouds:
            for method in ("raw", "median", "surface"):
                diameter = record["diameter_mm"]
                points = cloud
                if method == "median":
                    dz = np.abs(cloud[:,2]-np.median(cloud[:,2]))
                    points = cloud[dz <= diameter]
                limit = .15*diameter if method == "surface" else None
                final, n = refine(points, model, tree, pose, limit)
                ok = final is not None
                if ok:
                    error = Rotation.from_matrix(final[:3,:3] @ truth[:3,:3].T)
                    rot = float(np.rad2deg(error.magnitude()))
                    trans = float(np.linalg.norm(final[:3,3]-truth[:3,3]))
                else:
                    rot = trans = float("nan")
                    final = np.full((4,4), np.nan)
                rows.append(dict(case=record["case"], obj=record["obj"], group=record["group"],
                                 direction=repeat, start_deg=angle, start_mm=mm,
                                 mask=variant, method=method, kept=n, fitted=int(ok),
                                 final_deg=round(rot,6), final_mm=round(trans,6),
                                 pass_5=int(ok and rot<=5 and trans<=5),
                                 pass_10=int(ok and rot<=10 and trans<=10)))
                transforms.append(np.stack([pose[:3], final[:3]]))
    return rows, transforms


def run(sample, out, jobs, quick):
    cases = json.loads((sample / "cases.json").read_text(encoding="utf8"))
    if quick:
        cases = cases[:1]
    tasks = [(sample,i,c) for i,c in enumerate(cases)]
    out.mkdir(exist_ok=True,parents=True)
    mats = []
    with ProcessPoolExecutor(max_workers=jobs) as pool, (out/"trials.csv").open("w",newline="") as f:
        for i,(rows,poses) in enumerate(pool.map(evaluate, tasks)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            mats.extend(poses)
            print(f"{i+1}/{len(tasks)}  {cases[i]['case']}",flush=True)
    np.savez_compressed(out/"poses.npz", camera_from_model=np.asarray(mats))
    print(len(mats),"trials")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sample",type=Path,default=ROOT/"sample")
    p.add_argument("--out",type=Path,default=ROOT/"rerun")
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--quick",action="store_true",help="Only the first observation")
    args=p.parse_args()
    run(args.sample,args.out,args.jobs,args.quick)
