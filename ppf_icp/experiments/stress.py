"""Controlled mask/depth perturbations. The same corruption applies to every stage."""

import argparse
import multiprocessing as mp
import os
import time
from time import perf_counter

import cv2
import numpy as np
from diagnose import save_csv
from evaluate import data, proper_pose
from report import read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, frame, points, read, with_normals, write

from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible

CONDITIONS = ("clean", "erode2", "dilate2", "right3", "drop30")


def perturb(depth, mask, kind, key):
    if kind == "clean":
        return depth, mask
    if kind in ("erode2", "dilate2"):
        op = cv2.erode if kind == "erode2" else cv2.dilate
        return depth, op(
            mask.astype("uint8"), np.ones((5, 5), "uint8"), iterations=1
        ) > 0
    if kind == "right3":
        shifted = np.zeros_like(mask)
        shifted[:, 3:] = mask[:, :-3]
        return depth, shifted
    if kind == "drop30":
        rng = np.random.default_rng(261211 + int(key.replace("_", "")))
        return np.where(rng.random(depth.shape) < 0.3, 0.0, depth), mask
    raise ValueError(kind)


def match(detector, depth, mask, K, d, dense, normals, w):
    """Actual path without reference pose, evaluation, or disk reads."""
    start = perf_counter()
    xyz = points(depth, mask, K, "s2r5vox")
    candidates = []
    if len(xyz) >= 3:
        cloud = with_normals(xyz, 5, True)
        raw = detector.match(cloud, 0.05, 0.03)
        poses = [
            p
            for p in sorted(raw, key=lambda p: -p.numVotes)
            if np.isfinite(p.pose).all()
        ][:20]
        if poses:
            verifier = Verifier(dense, xyz, depth, mask, K, d)
            for rank, entry in enumerate(poses, 1):
                p = proper_pose(entry.pose)
                q = refine_visible(
                    dense[:4000],
                    normals[:4000],
                    xyz,
                    cloud[:, 3:],
                    p,
                    K,
                    depth.shape,
                    "robust",
                )
                for name, T in [("robust", q), ("pre", p)]:
                    scores = verifier.features(T)
                    candidates.append(
                        {
                            "rank": rank,
                            "stage": name,
                            "pose": T,
                            "score": float(np.dot(scores, w)),
                        }
                    )
                candidates[-1]["elapsed"] = perf_counter() - start
    return candidates, perf_counter() - start


def measure(candidates, t, r, kind, d, metric, gt):
    # Score only by observations; equal scores prefer a refined pose.
    out = []
    for k in [5, 20]:
        pool = [x for x in candidates if x["rank"] <= k]
        chosen = max(
            pool, key=lambda x: (x["score"], x["stage"] == "robust"), default=None
        )
        score = rank = stage = e = tr = best = pose = None
        if chosen is not None:
            rank = chosen["rank"]
            stage = chosen["stage"]
            score = chosen["score"]
            pose = chosen["pose"].tolist()
            e = metric(chosen["pose"], gt)
            tr = float(np.linalg.norm(chosen["pose"][:3, 3] - gt[:3, 3]))
            best = min(metric(x["pose"], gt) for x in pool)
        out.append(
            {
                "arm": f"{kind}_{k}",
                "key": r["key"],
                "scene": r["s"],
                "object": r["o"],
                "rank": rank,
                "stage": stage,
                "returned": len(pool) // 2,
                "score": score,
                "mssd": e,
                "translation": tr,
                "diameter": d,
                "seconds": pool[-1]["elapsed"] if pool else t,
                "hit": int(e is not None and e < 0.1 * d),
                "possible": int(best is not None and best < 0.1 * d),
                "regret": None if e is None else e - best,
                "loss": min(e / d, 1) if e is not None else 1.0,
                "pose": pose,
            }
        )
    return out


def job(args):
    o, rows, weights, conditions, seed = args
    folder = OUT / "stress" if seed == 261211 else OUT / "repeat" / str(seed)
    todo = [
        (r, kind, folder / kind / (r["key"] + ".json"))
        for r in rows
        for kind in conditions
        if not (folder / kind / (r["key"] + ".json")).exists()
    ]
    if not todo:
        return True
    t = perf_counter()
    _, metric, d, dense, normals = data(o)
    if seed != 261211:
        import open3d as o3d
        from sampling import DATA
        from surface import sample_surface

        mesh = o3d.io.read_triangle_mesh(str(DATA.model_path(o)))
        dense, normals = sample_surface(mesh, seed=seed)
    detector = cv2.ppf_match_3d.PPF3DDetector(0.075, 0.05, 30)
    detector.trainModel(
        np.ascontiguousarray(np.hstack((dense, normals)), dtype=np.float32)
    )
    print(
        time.ctime(), "trained", o, len(todo), round(perf_counter() - t, 2), flush=True
    )
    for r, kind, path in todo:
        if time.time() >= float(os.environ.get("DEADLINE", "inf")):
            return False
        depth, mask, K, gt = frame(r)
        depth, mask = perturb(depth, mask, kind, r["key"])
        candidates, elapsed = match(
            detector, depth, mask, K, d, dense, normals, weights
        )
        write(path, measure(candidates, elapsed, r, kind, d, metric, gt))
    print(time.ctime(), "done", o, round(perf_counter() - t, 2), flush=True)
    return True


def report(rows, conditions):
    arms = {}
    for kind in conditions:
        for r in rows:
            for a in read(OUT / "stress" / kind / (r["key"] + ".json")):
                arms.setdefault(a["arm"], []).append(a)
    out = OUT / "stress_results"
    save_csv(out / "summary.csv", [summarize(rows) for rows in arms.values()])
    save_csv(out / "decisions.csv", [x for rows in arms.values() for x in rows])
    save_csv(
        out / "contrasts.csv",
        [
            paired_bootstrap(arms[f"clean_{k}"], arms[f"{kind}_{k}"])
            for k in (5, 20)
            for kind in conditions
            if kind != "clean" and "clean" in conditions
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS
    )
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    lock = read_lock(OUT / "primary/locked.json")
    assert lock["config"] == "mesh75-s2r5vox" and lock["mode"] == "robust"
    rows = read(OUT / "splits.json")["test"]
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    if not args.report_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(
                pool.imap_unordered(
                    job,
                    [
                        (o, g, lock["weights"], args.conditions, 261211)
                        for o, g in groups.items()
                    ],
                )
            ):
                raise SystemExit("Reached deadline")
    report(rows, args.conditions)
