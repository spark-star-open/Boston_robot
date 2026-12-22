#!/usr/bin/env python3
"""Phase III pose runner: GT-mask control and MobileSAM-predicted-mask arms.

Run with ppf_icp/.venv. Selection sees only observation() -> depth, mask, K;
GT pose is loaded with frame(r) only after the chosen pose/score is fixed.
Original-precision Predictor.predict is used (not stress precision).
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import argparse, csv, json, math, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PPF = ROOT / "ppf_icp"
R = ROOT / "research/pose_trust_iii"
os.environ["TLESS_ROOT"] = str(PPF / "data/tless")
os.environ.setdefault("RELIABILITY_OUT", str(PPF / "results/reliability"))
sys.path.insert(0, str(PPF / "src"))
sys.path.insert(0, str(PPF / "experiments"))
from evaluate import data as eval_data  # noqa: E402
from predict import Predictor, observation  # noqa: E402
from sampling import frame, read  # noqa: E402

WEIGHTS = (0.6, 0.2, 0.1, 0.1)


def predict_choice(predictor, depth, mask, K):
    """Only observation arrays; no GT pose/mask is accepted here."""
    return predictor.predict(depth, mask, K, mode="robust", top=5, rule="score")


def _work(task):
    o, rows, source = task
    pred = Predictor(o, weights=WEIGHTS)
    metric = eval_data(o)[1]
    out = []
    for r in rows:
        if source == "gt":
            depth, mask, K = observation(r["s"], r["i"], index=r["j"])
        elif source == "pred":
            mask_path = R / "eval/pred_masks" / f"{r['key']}.png"
            if not mask_path.exists():
                raise FileNotFoundError(mask_path)
            depth, mask, K = observation(r["s"], r["i"], mask_file=str(mask_path))
        else:
            raise ValueError(source)
        got = predict_choice(pred, depth, mask, K)
        ch = got["choice"]
        if ch is None:
            err = None; hit = 0
        else:
            # GT pose is accessed only after the choice/score are fixed.
            _, _, _, gt = frame(r)
            err = float(metric(np.asarray(ch["model_to_camera_mm"], float), gt))
            hit = int(err < 0.1 * pred.diameter)
        out.append({"key": r["key"], "scene": r["s"], "object": o, "source": source,
                    "n_ppf": got["n_ppf"], "selected": json.dumps(got["ranks"]),
                    "rank": "" if ch is None else ch["ppf_rank"],
                    "stage": "" if ch is None else ch["stage"],
                    "score": "" if ch is None else ch["score"],
                    "mssd": "" if err is None else err, "hit": hit,
                    "seconds": got["predict_s"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gt", "pred"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = read(PPF / "results/reliability/splits.json")["test"]
    assert len(rows) == 480 and len({r["key"] for r in rows}) == 480
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    tasks = [(o, groups[o], args.source) for o in sorted(groups)]
    out = Path(args.out) if args.out else R / ("eval/gt_control_scores.csv" if args.source == "gt" else "eval/predmask_C_scores.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")
    all_rows = []
    start = time.time()
    with mp.get_context("spawn").Pool(processes=args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(_work, tasks), 1):
            all_rows.extend(part)
            print(f"[{k}/{len(tasks)}] objects done, rows={len(all_rows)} elapsed={time.time()-start:.1f}s", flush=True)
    all_rows.sort(key=lambda r: r["key"])
    fields = ["key", "scene", "object", "source", "n_ppf", "selected", "rank", "stage", "score", "mssd", "hit", "seconds"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_rows)
    print("wrote", out, len(all_rows), "elapsed", round(time.time()-start, 1), flush=True)


if __name__ == "__main__":
    main()
