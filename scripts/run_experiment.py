"""Run the frozen PPF/ICP measurement pipeline and checkpoint every real case.

Raw outputs are one JSON object per case (records.jsonl), plus failures.jsonl.
Compilation into analysis tables is intentionally a separate, repeatable step.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import cv2
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppf_icp.io_tless import Instance, TlessDataset  # noqa: E402
from ppf_icp.pipeline import (  # noqa: E402
    MetricContext,
    build_detector,
    coarse_pose,
    prepare_scene,
    run_icp_variants,
)
from ppf_icp.ppf import load_oriented_model  # noqa: E402


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            # A process killed in the middle of a write can leave one damaged
            # final line. Preserve the raw file and ignore only that line.
            print(f"WARN ignoring incomplete trailing JSONL line in {path}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/primary.json")
    ap.add_argument("--sample", choices=["primary", "replication"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug only; 0 means all")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cases_path = ROOT / "artifacts" / "selection" / f"{args.sample}_cases.csv"
    cases = pd.read_csv(cases_path).to_dict("records")
    cases.sort(key=lambda r: (int(r["obj_id"]), int(r["scene_id"]), int(r["im_id"]), int(r["gt_id"])))

    records_path = out / "records.jsonl"
    failures_path = out / "failures.jsonl"
    if not args.resume:
        for p in (records_path, failures_path, out / "run_meta.json", out / "progress.json"):
            if p.exists():
                raise FileExistsError(f"refusing to overwrite {p}; pass --resume or a new --out")
    already = {r["instance"]["case_id"] for r in read_records(records_path)} if args.resume else set()
    todo = [r for r in cases if r["case_id"] not in already]
    if args.limit > 0:
        todo = todo[: args.limit]

    cv2.setNumThreads(int(args.threads))
    cv2.setRNGSeed(int(cfg["primary_sample"]["seed"]))
    np.random.seed(int(cfg["primary_sample"]["seed"]))
    ds = TlessDataset(ROOT / cfg["data_root"])
    mctx = MetricContext(ds, cfg)
    seed = int(cfg["primary_sample"]["seed"])
    snapshots = set(int(x) for x in cfg["metrics"]["trajectory_snapshot_iterations"])

    meta_path = out / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "started_utc": utcnow(),
            "sample": args.sample,
            "command_argv": sys.argv,
            "config_path": str(cfg_path),
            "config_sha256": file_hash(cfg_path),
            "cases_sha256": file_hash(cases_path),
            "requested_cases": len(cases),
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "cv2": cv2.__version__,
            "cv2_threads_requested": int(args.threads),
            "cv2_threads_effective": int(cv2.getNumThreads()),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "gpu_used": False,
            "notes": "CPU-only. PPF from OpenCV; ICP/metrics original Python implementation. Smoke/debug runs use a different --out and are not pooled into formal results.",
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"START sample={args.sample} requested={len(cases)} already={len(already)} todo={len(todo)}", flush=True)
    t_all = time.perf_counter()
    attempted = 0
    succeeded = 0
    by_obj: dict[int, list[dict]] = {}
    for c in todo:
        by_obj.setdefault(int(c["obj_id"]), []).append(c)

    with records_path.open("a", encoding="utf-8") as frec, failures_path.open("a", encoding="utf-8") as ffail:
        for oi, (obj_id, obj_cases) in enumerate(sorted(by_obj.items())):
            to = time.perf_counter()
            model6 = load_oriented_model(ds.root, obj_id)
            model_xyz = np.asarray(model6[:, :3], dtype=np.float64)
            det, train_info = build_detector(model6, cfg)
            print(f"OBJ {obj_id} cases={len(obj_cases)} model_vertices={len(model_xyz)} train_s={time.perf_counter()-to:.3f}", flush=True)
            with (out / "object_training.jsonl").open("a", encoding="utf-8") as ftrain:
                ftrain.write(json.dumps({"object_id": obj_id, "cad_vertices": len(model_xyz), **train_info, "utc": utcnow()}) + "\n")
            for c in obj_cases:
                attempted += 1
                t0 = time.perf_counter()
                try:
                    inst = Instance(
                        scene_id=int(c["scene_id"]), im_id=int(c["im_id"]),
                        gt_id=int(c["gt_id"]), obj_id=int(c["obj_id"]),
                        visib_fract=float(c["visib_fract"]),
                    )
                    scene = prepare_scene(ds, inst, cfg)
                    T_gt = ds.gt_pose(inst)
                    cv2.setRNGSeed(seed)
                    cand, ppf_diag = coarse_pose(det, scene, cfg)
                    T0 = cand.pose
                    plain, trimmed, icp_time = run_icp_variants(model_xyz, scene.xyz_mm, T0, cfg)
                    poses = {"ppf": T0, "plain": plain.poses[-1], "trimmed": trimmed.poses[-1]}
                    em = mctx.endpoints(obj_id, T_gt, poses)
                    trajectories = []
                    for res in (plain, trimmed):
                        n_steps = len(res.poses)
                        for step in range(n_steps):
                            take_true = step in snapshots or step == n_steps - 1
                            tr = {
                                "case_id": inst.case_id,
                                "variant": res.variant,
                                "step": step,
                                "rms_mm": float(res.rms_mm[step]),
                                "median_mm": float(res.median_mm[step]),
                                "trim_rms_mm": float(res.trim_rms_mm[step]),
                                "corr_distance_p90_mm": float(res.corr_distance_p90_mm[step]),
                                "mssd_fast_mm": (
                                    mctx.fast_mssd(obj_id, res.poses[step], T_gt)
                                    if take_true else None
                                ),
                            }
                            trajectories.append(tr)
                    instance = {
                        "case_id": inst.case_id, "sample": args.sample,
                        "scene_id": inst.scene_id, "im_id": inst.im_id,
                        "gt_id": inst.gt_id, "obj_id": inst.obj_id,
                        "visib_fract": inst.visib_fract, **scene.info,
                    }
                    rec = {
                        "instance": instance,
                        "ppf": {**ppf_diag, "cad_vertices": len(model_xyz)},
                        "icp": {
                            "plain_steps": plain.steps, "trimmed_steps": trimmed.steps,
                            "max_iter": int(cfg["icp"]["max_iter"]),
                            **icp_time,
                        },
                        "timing": {
                            "preprocess_seconds": scene.preprocess_seconds,
                            "ppf_match_seconds": ppf_diag["ppf_match_seconds"],
                            "icp_plain_seconds": icp_time["icp_plain_seconds"],
                            "icp_trimmed_seconds": icp_time["icp_trimmed_seconds"],
                            "pipeline_seconds": time.perf_counter() - t0,
                        },
                        "endpoint_metrics": em,
                        "poses": {k: v.tolist() for k, v in poses.items()},
                        "trajectory": trajectories,
                        "completed_utc": utcnow(),
                    }
                    frec.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                    frec.flush()
                    succeeded += 1
                except Exception as exc:
                    failure = {
                        "case": c, "utc": utcnow(), "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                    ffail.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    ffail.flush()
                    print(f"FAIL {c['case_id']}: {exc!r}", flush=True)
                elapsed = time.perf_counter() - t_all
                progress = {
                    "updated_utc": utcnow(), "attempted_this_run": attempted,
                    "succeeded_this_run": succeeded, "todo": len(todo),
                    "elapsed_seconds": elapsed,
                    "seconds_per_case_this_run": elapsed / attempted,
                    "last_case": c["case_id"],
                }
                (out / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                if attempted == 1 or attempted % 5 == 0 or attempted == len(todo):
                    print(f"PROGRESS {attempted}/{len(todo)} success={succeeded} elapsed={elapsed:.1f}s rate={elapsed/attempted:.2f}s/case last={c['case_id']}", flush=True)

    meta.update(
        finished_utc=utcnow(), status="completed", attempted_this_run=attempted,
        succeeded_this_run=succeeded, seconds_this_run=time.perf_counter() - t_all,
        records_now=len(read_records(records_path)),
        failures_now=len(read_records(failures_path)),
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE {json.dumps({k: meta[k] for k in ['status','attempted_this_run','succeeded_this_run','records_now','failures_now','seconds_this_run']})}", flush=True)


if __name__ == "__main__":
    main()
