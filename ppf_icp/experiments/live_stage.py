"""Time and run mask-assisted hypotheses without any reference-pose inputs."""

import argparse
import csv
import random
from time import perf_counter

import numpy as np
from diagnose import save_csv
from diversity import select_diverse
from evaluate import proper_pose
from predict import Predictor, observation
from sampling import model_info, points, read, write
from stages import RUN, WEIGHTS, finalists, inputs

from ppf_icp.occlusion import refine_occluded
from ppf_icp.registration import _cloud
from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible

ARMS = ("C", "D", "E", "F", "G", "Z", "H", "I", "Z20")
DEST = RUN / "live"


def propose(detector, depth, mask, K):
    scene = points(depth, mask, K, "s2r5vox")
    poses = []
    sn = np.empty_like(scene)
    if len(scene) >= 3:
        sn = np.asarray(_cloud(scene, 5.0, 30, scene=True).normals).copy()
        cloud = np.ascontiguousarray(np.hstack((scene, sn)), dtype=np.float32)
        for x in sorted(detector.match(cloud, 0.05, 0.03), key=lambda x: -x.numVotes):
            if np.isfinite(x.pose).all():
                poses.append(proper_pose(x.pose))
            if len(poses) == 20:
                break
    return scene, sn, poses


def solve(model, depth, mask, K, proposals, arm, cfg):
    if arm not in ARMS:
        raise ValueError(arm)
    scene, sn, poses = proposals
    if not poses:
        return {"rank": None, "stage": None, "pose": None, "trials": [], "kept": []}
    mode = "zbuf" if arm in ("H", "I", "Z", "Z20") else "robust"
    verifier = Verifier(model.model, scene, depth, mask, K, model.diameter)
    pre = [float(np.dot(verifier.features(p), WEIGHTS)) for p in poses]
    staged = arm in ("E", "F", "H", "I")
    count = 10 if staged else 20 if arm in ("G", "Z20") else 5
    strength = cfg["diversity"] if staged or arm == "D" else 0.0
    ids = sorted(
        select_diverse(poses, pre, model_info()[str(model.obj)], count, strength)
    )

    def refine(p, steps, external):
        args = (
            model.model[:4000],
            model.normals[:4000],
            scene,
            sn,
            p,
            K,
            depth.shape,
            mode,
        )
        if external:
            return refine_occluded(
                *args,
                depth=depth,
                mask=mask,
                diameter=model.diameter,
                iterations=steps,
                strength=cfg["strength"],
                start_iteration=20 - steps,
            )
        return refine_visible(*args, iterations=steps)

    trials = []
    if staged:
        trials = [i + 1 for i in ids]
        start = {i: refine(poses[i], 3, False) for i in ids}
        scores = {i: float(np.dot(verifier.features(start[i]), WEIGHTS)) for i in ids}
        ids = finalists({i: pre[i] for i in ids}, scores, cfg["beta"])
    else:
        start = {i: poses[i] for i in ids}
    options = []
    for i in ids:
        p = refine(start[i], 17 if staged else 20, arm in ("F", "I"))
        options.append((float(np.dot(verifier.features(p), WEIGHTS)), True, -i, p))
        options.append((pre[i], False, -i, poses[i]))
    quality, post, negative, p = max(options, key=lambda x: x[:3])
    return {
        "rank": 1 - negative,
        "stage": "post" if post else "pre",
        "pose": p.tolist(),
        "trials": trials,
        "kept": [i + 1 for i in ids],
        "quality": quality,
    }


def sample(rows, n):
    rng = random.Random(261213)
    out = []
    for o in sorted({r["o"] for r in rows}):
        group = [r for r in rows if r["o"] == o]
        out.extend(rng.sample(group, min(n, len(group))))
    return out


def benchmark(n):
    from holdout import retain

    cfg = read(RUN / "progress/lock.json")
    rows = sample(inputs("test"), n)
    retain(
        DEST / "plan.json",
        {"keys": [x["key"] for x in rows], "arms": list(ARMS), "cfg": cfg},
    )
    current = None
    model = None
    train = 0.0
    for j, r in enumerate(rows):
        target = RUN / "live_raw" / (r["key"] + ".json")
        if target.exists():
            continue
        if current != r["o"]:
            current = r["o"]
            t = perf_counter()
            model = Predictor(current)
            train = perf_counter() - t
            print(j, current, "trained", round(train, 2), flush=True)
        assert model is not None
        depth, mask, K = observation(r["s"], r["i"], index=r["j"])
        t = perf_counter()
        shared = propose(model.detector, depth, mask, K)
        ppf_s = perf_counter() - t
        predictions = {}
        offset = j % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            t = perf_counter()
            result = solve(model, depth, mask, K, shared, arm, cfg)
            predictions[arm] = result | {"solve_s": perf_counter() - t}
        write(
            target,
            {
                "row": r,
                "ppf_s": ppf_s,
                "train": train,
                "n": len(shared[2]),
                "predictions": predictions,
            },
        )
    audit(rows)


def audit(rows):
    from evaluate import data
    from sampling import frame

    ref = {}
    for directory in ("progress", "cascade"):
        with (RUN / directory / "test/outcomes.csv").open() as f:
            for p in csv.DictReader(f):
                ref[p["key"], p["arm"]] = p
    records = []
    for r in rows:
        raw = read(RUN / "live_raw" / (r["key"] + ".json"))
        truth = frame(r)[-1]
        _, metric, d, *_ = data(r["o"])
        for arm, p in raw["predictions"].items():
            key = r["key"]
            q = ref[key, arm]
            err = None if p["pose"] is None else metric(np.array(p["pose"]), truth)
            hit = int(err is not None and err < 0.1 * d)
            exact = (err is None and not q["mssd"]) or (
                err is not None and q["mssd"] and abs(err - float(q["mssd"])) < 1e-6
            )
            same = (
                exact
                and q["rank"] == str(p["rank"] or "")
                and q["stage"] == (p["stage"] or "")
            )
            records.append(
                {
                    "arm": arm,
                    "key": key,
                    "object": r["o"],
                    "scene": r["s"],
                    "ppf_s": raw["ppf_s"],
                    "solve_s": p["solve_s"],
                    "total_s": raw["ppf_s"] + p["solve_s"],
                    "train_s": raw["train"],
                    "hit": hit,
                    "mssd": err,
                    "rank": p["rank"],
                    "matched": int(bool(same)),
                    "same_hit": int(hit == int(q["hit"])),
                }
            )
    summary = []
    for arm in ARMS:
        subset = [x for x in records if x["arm"] == arm]
        times = [x["total_s"] for x in subset]
        summary.append(
            {
                "arm": arm,
                "n": len(subset),
                "median_s": float(np.median(times)),
                "p90_s": float(np.percentile(times, 90)),
                "mean_s": float(np.mean(times)),
                "median_ppf_s": float(np.median([x["ppf_s"] for x in subset])),
                "median_solve_s": float(np.median([x["solve_s"] for x in subset])),
                "hits": sum(x["hit"] for x in subset),
                "matched": sum(x["matched"] for x in subset),
                "same_hit": sum(x["same_hit"] for x in subset),
            }
        )
    save_csv(DEST / "measurements.csv", records)
    save_csv(DEST / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--benchmark", type=int, help="number of main-panel instances per object"
    )
    p.add_argument("--scene", type=int)
    p.add_argument("--image", type=int)
    p.add_argument("--object", type=int)
    p.add_argument("--mask-index", type=int)
    p.add_argument("--mask-file")
    p.add_argument("--arm", choices=ARMS, default="F")
    args = p.parse_args()
    if args.benchmark:
        benchmark(args.benchmark)
    else:
        import json

        model = Predictor(args.object)
        obs = observation(args.scene, args.image, args.mask_index, args.mask_file)
        cfg = read(RUN / "progress/lock.json")
        t = perf_counter()
        result = solve(model, *obs, propose(model.detector, *obs), args.arm, cfg)
        print(json.dumps(result | {"elapsed_s": perf_counter() - t}, indent=2))
