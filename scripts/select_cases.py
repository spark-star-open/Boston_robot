"""Apply the frozen eligibility rules and write deterministic sample manifests."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppf_icp.io_tless import TlessDataset  # noqa: E402


def rank_key(seed: int, case_id: str) -> str:
    return hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/primary.json")
    ap.add_argument("--out", default="artifacts/selection")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds = TlessDataset(cfg["data_root"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = ds.bop19_target_keys()
    inc = cfg["eligibility"]
    rows = []
    t0 = time.time()
    # Cache the (small) metadata maps in the dataset object.
    for inst in ds.iter_instances():
        target = (inst.scene_id, inst.im_id, inst.obj_id) in targets
        rec = {
            "case_id": inst.case_id,
            "scene_id": inst.scene_id,
            "im_id": inst.im_id,
            "gt_id": inst.gt_id,
            "obj_id": inst.obj_id,
            "visib_fract": inst.visib_fract,
            "bop19_target": bool(target),
            "mask_px": None,
            "valid_depth_px": None,
            "depth_valid_fraction": None,
        }
        eligible = bool(
            target and inst.visib_fract >= float(inc["visib_fract_min"])
        )
        if eligible:
            mask, depth = ds.mask_and_depth(inst)
            n_mask = int(mask.sum())
            n_valid = int((mask & (depth > 0)).sum())
            rec.update(
                mask_px=n_mask,
                valid_depth_px=n_valid,
                depth_valid_fraction=n_valid / max(1, n_mask),
            )
            eligible = bool(
                rec["depth_valid_fraction"] >= float(inc["depth_valid_fraction_min"])
                and n_valid >= int(inc["valid_depth_points_min"])
            )
        rec["eligible"] = eligible
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out / "eligibility.csv", index=False, float_format="%.12g")
    elig = df[df.eligible].copy()
    primary_rows = []
    replication_rows = []
    for scene, part in elig.groupby("scene_id", sort=True):
        pseed = int(cfg["primary_sample"]["seed"])
        nprim = int(cfg["primary_sample"]["n_per_scene"])
        p = part.copy()
        p["rank_key"] = [rank_key(pseed, c) for c in p.case_id]
        p = p.sort_values(["rank_key", "case_id"]).reset_index(drop=True)
        if len(p) < nprim:
            raise RuntimeError(f"scene {scene}: only {len(p)} eligible < {nprim}")
        prim = p.iloc[:nprim].copy()
        prim["sample"] = "primary"
        prim["within_sample_rank"] = range(1, len(prim) + 1)
        primary_rows.append(prim)
        rseed = int(cfg["replication_sample"]["seed"])
        r = p.iloc[nprim:].copy()
        r["rank_key"] = [rank_key(rseed, c) for c in r.case_id]
        r = r.sort_values(["rank_key", "case_id"]).head(nprim).copy()
        r["sample"] = "replication"
        r["within_sample_rank"] = range(1, len(r) + 1)
        replication_rows.append(r)
    primary = pd.concat(primary_rows, ignore_index=True)
    replication = pd.concat(replication_rows, ignore_index=True)
    cols = [
        "case_id", "sample", "within_sample_rank", "scene_id", "im_id", "gt_id",
        "obj_id", "visib_fract", "mask_px", "valid_depth_px",
        "depth_valid_fraction", "rank_key",
    ]
    primary[cols].to_csv(out / "primary_cases.csv", index=False, float_format="%.12g")
    replication[cols].to_csv(out / "replication_cases.csv", index=False, float_format="%.12g")
    summary = {
        "total_annotated_instances": int(len(df)),
        "in_bop19_target_object_set": int(df.bop19_target.sum()),
        "eligible_total": int(len(elig)),
        "eligible_per_scene": {str(int(k)): int(v) for k, v in elig.groupby("scene_id").size().items()},
        "primary_n": int(len(primary)),
        "primary_instances_per_scene": {str(int(k)): int(v) for k, v in primary.groupby("scene_id").size().items()},
        "primary_unique_images": int(primary[["scene_id", "im_id"]].drop_duplicates().shape[0]),
        "primary_unique_objects": int(primary.obj_id.nunique()),
        "primary_object_counts": {str(int(k)): int(v) for k, v in primary.groupby("obj_id").size().items()},
        "primary_visibility_quantiles": {
            str(q): float(primary.visib_fract.quantile(q)) for q in [0, .1, .25, .5, .75, .9, 1]
        },
        "replication_n": int(len(replication)),
        "replication_unique_images": int(replication[["scene_id", "im_id"]].drop_duplicates().shape[0]),
        "overlap_case_ids": int(len(set(primary.case_id) & set(replication.case_id))),
        "eligibility_seconds": round(time.time() - t0, 2),
        "notes": "Selection used metadata and depth validity only; no PPF/ICP outcome was computed yet.",
    }
    (out / "selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
