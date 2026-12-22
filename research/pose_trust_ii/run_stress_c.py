#!/usr/bin/env python3
"""Experiment D — re-run the C arm under the five mask/depth stress conditions.

Two precision modes (protocol v1.1):
  --mode stress        : D main, uses stress.py float32-cast scene normals; 5 conditions x 480
  --mode predictor-clean: independent clean validation using Predictor.predict original precision; 480

The C arm: PPF proposals up to 20; top-5 by initial joint score; robust-refine only
those five; choose post/robust vs pre by joint score (tie robust first, then lower rank).
All GT/MSSD use happens only after the chosen candidate and score are fixed.
"""
from __future__ import annotations
import os
# thread limits should be set by the caller as well; spawn inherits environment.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import argparse, csv, json, math, multiprocessing as mp, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PPF = ROOT / "ppf_icp"
R = ROOT / "research/pose_trust_ii"
os.environ["TLESS_ROOT"] = str(PPF / "data/tless")
os.environ.setdefault("RELIABILITY_OUT", str(PPF / "results/reliability"))
sys.path.insert(0, str(PPF / "src"))
sys.path.insert(0, str(PPF / "experiments"))
import cv2  # noqa: E402
from evaluate import data as eval_data, proper_pose  # noqa: E402
from predict import Predictor, observation  # noqa: E402
from sampling import frame, points, read, with_normals  # noqa: E402
from stress import CONDITIONS, perturb  # noqa: E402
from ppf_icp.registration import _cloud  # noqa: E402
from ppf_icp.verification import Verifier  # noqa: E402
from ppf_icp.visibility import refine_visible  # noqa: E402

WEIGHTS = np.array([0.6, 0.2, 0.1, 0.1], dtype=float)


def _score(features):
    return float(np.dot(np.asarray(features, float), WEIGHTS))


def choose_c_stress(predictor, depth, mask, K):
    """Mirror shortlist_stress.compare (stress precision), only refine selected five."""
    start = time.perf_counter()
    xyz = points(depth, mask, K, "s2r5vox")
    pre = []
    cloud = None
    if len(xyz) >= 3:
        cloud = with_normals(xyz, 5, True)
        raw = predictor.detector.match(cloud, 0.05, 0.03)
        entries = [p for p in sorted(raw, key=lambda x: -x.numVotes) if np.isfinite(p.pose).all()][:20]
        if entries:
            verifier = Verifier(predictor.model, xyz, depth, mask, K, predictor.diameter)
            for rank, entry in enumerate(entries, 1):
                p = proper_pose(entry.pose)
                pre.append({"rank": rank, "pose": p, "score": _score(verifier.features(p))})
    chosen = None
    ranks = []
    if pre:
        # C shortlist: top 5 initial scores; stable order = PPF order.
        top = sorted(pre, key=lambda c: -c["score"])[:5]
        ranks = sorted(int(c["rank"]) for c in top)
        rankset = set(ranks)
        # same order as stress.match candidates: for each rank -> robust then pre
        options = []
        for rank in sorted(rankset):
            c = next(x for x in pre if x["rank"] == rank)
            q = refine_visible(predictor.model[:4000], predictor.normals[:4000], xyz,
                               cloud[:, 3:], c["pose"], K, depth.shape, "robust")
            options.append({"ppf_rank": rank, "stage": "robust", "pose": q,
                            "score": _score(verifier.features(q))})
            options.append({"ppf_rank": rank, "stage": "pre", "pose": c["pose"], "score": c["score"]})
        chosen = max(options, key=lambda v: (v["score"], v["stage"] != "pre"))
    elapsed = time.perf_counter() - start
    if chosen is None:
        return {"n_ppf": len(pre), "selected": ranks, "rank": None, "stage": None,
                "score": None, "pose": None, "seconds": elapsed}
    return {"n_ppf": len(pre), "selected": ranks, "rank": chosen["ppf_rank"],
            "stage": chosen["stage"], "score": chosen["score"], "pose": chosen["pose"],
            "seconds": elapsed}


def _work_stress(task):
    o, rows = task
    pred = Predictor(o)
    metric = eval_data(o)[1]
    out = []
    for r in rows:
        # Read observations only; the GT pose is loaded after the choice is fixed.
        depth, mask, K = observation(r["s"], r["i"], index=r["j"])
        for kind in CONDITIONS:
            d, m = perturb(depth, mask, kind, r["key"])
            res = choose_c_stress(pred, d, m, K)
            if res["rank"] is None:
                err = None; hit = 0
            else:
                _, _, _, gt = frame(r)  # GT read strictly after choice
                err = float(metric(np.asarray(res["pose"], float), gt))
                hit = int(err < 0.1 * pred.diameter)
            out.append({"condition": kind, "key": r["key"], "scene": r["s"], "object": o,
                        "selected": json.dumps(res["selected"]), "rank": res["rank"] or "",
                        "stage": res["stage"] or "", "score": "" if res["score"] is None else res["score"],
                        "mssd": "" if err is None else err, "hit": hit, "n_ppf": res["n_ppf"],
                        "seconds": res["seconds"]})
    return out


def _work_predictor_clean(task):
    o, rows = task
    pred = Predictor(o)
    metric = eval_data(o)[1]
    out = []
    for r in rows:
        depth, mask, K = observation(r["s"], r["i"], index=r["j"])
        got = pred.predict(depth, mask, K, mode="robust", top=5, rule="score")
        ch = got["choice"]
        if ch is None:
            err = None; hit = 0
        else:
            _, _, _, gt = frame(r)  # GT read strictly after choice
            err = float(metric(np.asarray(ch["model_to_camera_mm"], float), gt))
            hit = int(err < 0.1 * pred.diameter)
        out.append({"key": r["key"], "scene": r["s"], "object": o,
                    "selected": json.dumps(got["ranks"]), "rank": "" if ch is None else ch["ppf_rank"],
                    "stage": "" if ch is None else ch["stage"],
                    "score": "" if ch is None else ch["score"],
                    "mssd": "" if err is None else err, "hit": hit, "n_ppf": got["n_ppf"],
                    "seconds": got["predict_s"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stress", "predictor-clean"], default="stress")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = read(PPF / "results/reliability/splits.json")["test"]
    assert len(rows) == 480 and len({r["key"] for r in rows}) == 480
    groups = {}
    for r in rows: groups.setdefault(r["o"], []).append(r)
    tasks = [(o, groups[o]) for o in sorted(groups)]
    out = Path(args.out) if args.out else R / ("eval/stress_C_scores.csv" if args.mode == "stress" else "eval/clean_predictor_scores.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")
    fn = _work_stress if args.mode == "stress" else _work_predictor_clean
    all_rows = []
    start = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(fn, tasks), 1):
            all_rows.extend(part)
            print(f"[{k}/{len(tasks)}] objects done, rows={len(all_rows)} elapsed={time.time()-start:.1f}s", flush=True)
    if args.mode == "stress":
        fields = ["condition", "key", "scene", "object", "selected", "rank", "stage", "score", "mssd", "hit", "n_ppf", "seconds"]
        all_rows.sort(key=lambda r: (r["condition"], r["key"]))
    else:
        fields = ["key", "scene", "object", "selected", "rank", "stage", "score", "mssd", "hit", "n_ppf", "seconds"]
        all_rows.sort(key=lambda r: r["key"])
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_rows)
    print("wrote", out, len(all_rows), "elapsed", round(time.time()-start, 1), flush=True)


if __name__ == "__main__":
    main()
