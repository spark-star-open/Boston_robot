"""Compile checkpointed raw JSONL records into transparent analysis tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sample", choices=["primary", "replication"], required=True)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "tables"
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for line in (run / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    if len({r["instance"]["case_id"] for r in recs}) != len(recs):
        raise ValueError("duplicate case_id in records.jsonl")
    expected = pd.read_csv(Path("artifacts/selection") / f"{args.sample}_cases.csv")
    got_ids = {r["instance"]["case_id"] for r in recs}
    exp_ids = set(expected.case_id)
    missing = sorted(exp_ids - got_ids)
    extra = sorted(got_ids - exp_ids)
    failures = []
    fp = run / "failures.jsonl"
    if fp.exists():
        failures = [json.loads(x) for x in fp.read_text(encoding="utf-8").splitlines() if x.strip()]

    inst_rows, ep_rows, tr_rows = [], [], []
    for r in recs:
        inst = r["instance"]
        ppf, icp, timing = r["ppf"], r["icp"], r["timing"]
        base = {
            "case_id": inst["case_id"], "sample": inst["sample"],
            "scene_id": inst["scene_id"], "im_id": inst["im_id"],
            "gt_id": inst["gt_id"], "obj_id": inst["obj_id"],
            "visib_fract": inst["visib_fract"], "mask_px": inst["mask_px"],
            "valid_depth_px": inst["valid_depth_px"],
            "depth_valid_fraction": inst["depth_valid_fraction"],
            "oriented_cloud_points": inst["oriented_cloud_points"],
            "dropped_degenerate_normals": inst["dropped_degenerate_normals"],
            "flipped_normal_fraction": inst["flipped_normal_fraction"],
            "cad_vertices": ppf["cad_vertices"],
            "candidates_returned": ppf["candidates_returned"],
            "top1_votes": ppf["top1_votes"], "top2_votes": ppf["top2_votes"],
            "top3_votes": ppf["top3_votes"], "top1_native_residual": ppf["top1_native_residual"],
            "plain_steps": icp["plain_steps"], "trimmed_steps": icp["trimmed_steps"],
            "icp_max_iter": icp["max_iter"],
            "preprocess_seconds": timing["preprocess_seconds"],
            "ppf_match_seconds": timing["ppf_match_seconds"],
            "icp_plain_seconds": timing["icp_plain_seconds"],
            "icp_trimmed_seconds": timing["icp_trimmed_seconds"],
            "pipeline_seconds": timing["pipeline_seconds"],
        }
        inst_rows.append(base)
        for m in r["endpoint_metrics"]:
            row = {**base, **m}
            ep_rows.append(row)
        for t in r["trajectory"]:
            tr_rows.append(t)
    instances = pd.DataFrame(inst_rows).sort_values("case_id")
    endpoints = pd.DataFrame(ep_rows).sort_values(["case_id", "variant"])
    traj = pd.DataFrame(tr_rows).sort_values(["case_id", "variant", "step"])
    instances.to_csv(out / "instances.csv", index=False, float_format="%.12g")
    endpoints.to_csv(out / "endpoints.csv", index=False, float_format="%.12g")
    traj.to_csv(out / "trajectories.csv", index=False, float_format="%.12g")
    # Wide endpoint view is a convenience table derived only from endpoints.csv.
    wide_cols = ["case_id", "mssd_mm", "mssd_norm", "adds_mm", "adds_norm", "te_mm", "re_raw_deg", "correct_mssd"]
    wide = endpoints.pivot(index="case_id", columns="variant", values=wide_cols[1:])
    wide.columns = [f"{v}_{m}" for m, v in wide.columns]
    wide = instances[["case_id", "scene_id", "obj_id", "visib_fract"]].merge(wide.reset_index(), on="case_id")
    wide.to_csv(out / "endpoints_wide.csv", index=False, float_format="%.12g")
    summary = {
        "sample": args.sample, "expected_n": int(len(expected)), "raw_records": len(recs),
        "unique_success_ids": len(got_ids), "missing_n": len(missing), "missing_ids": missing,
        "extra_ids": extra, "failures_n": len(failures),
        "successful_frac_of_requested": len(got_ids) / len(expected),
        "endpoint_rows": len(endpoints), "trajectory_rows": len(traj),
        "source_sha256": {"records.jsonl": sha256(run / "records.jsonl")},
        "output_sha256": {p.name: sha256(p) for p in [out / "instances.csv", out / "endpoints.csv", out / "trajectories.csv", out / "endpoints_wide.csv"]},
    }
    (out / "compile_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    display = {k: v for k, v in summary.items() if not k.endswith("sha256") and k != "missing_ids"}
    print(json.dumps(display, indent=2))


if __name__ == "__main__":
    main()
