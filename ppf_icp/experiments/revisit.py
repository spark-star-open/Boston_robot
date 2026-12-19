"""Retest the full new pipeline on the 50 archived frames, for diagnosis only."""

import argparse
from pathlib import Path

import numpy as np
from diagnose import save_csv
from evaluate import run_frame
from report import decision, load_measure, summarize
from sampling import OUT, ROOT, acquire, frame, read, write


def panels(archive):
    items = []
    info = read(ROOT / "test_primesense/000001/scene_gt_info.json")
    for f in archive["frames"]:
        assert f["scene_id"] == 1 and f["object_id"] == 2
        i, j = f["image_id"], f["mask_index"]
        label = info[str(i)][j]
        row = {
            "s": 1,
            "o": 2,
            "i": i,
            "j": j,
            "key": f"01_{i:04}_{j:02}",
            "v": f["visibility_fraction"],
            "valid_fraction": label["px_count_valid"] / max(1, label["px_count_all"]),
        }
        np.testing.assert_allclose(
            frame(row)[-1], f["ground_truth_pose_model_to_camera_mm"], atol=1e-6
        )
        items.append(row)
    assert len(items) == len({r["key"] for r in items}) == 50
    return items


def compare(archive, rows, lock, dev):
    groups = {}
    comparisons = []
    baseline = []
    diameter = archive["model_diameter_mm"]
    for r, f in zip(rows, archive["frames"], strict=True):
        e = next(
            (
                c["icp_truth_error"]["mssd_mm"]
                for c in f["candidates"]
                if c["ppf_rank"] == f["cli_selected_ppf_rank"]
            ),
            None,
        )
        valid = e is not None
        baseline.append(
            {
                "arm": "archived",
                "key": r["key"],
                "mssd": e,
                "hit": int(valid and e < 0.1 * diameter),
            }
        )
        result = {
            "key": r["key"],
            "image": r["i"],
            "in_dev": int(r["key"] in dev),
            "visible": r["v"],
            "archived_mm": e,
        }
        rec = load_measure(r, lock["config"], "visible", 20)
        for k in [5, 20]:
            sub = rec | {"candidates": rec["candidates"][:k]}
            for mode in ["robust", "zbuf"]:
                label = f"{mode}_{k}"
                d = decision(sub, [mode, "pre"], "joint", lock["weights"], label, k)
                groups.setdefault(label, []).append(d)
                result.update(
                    {
                        label + "_mm": d["mssd"],
                        label + "_stage": d["stage"],
                        label + "_rank": d["rank"],
                    }
                )
        comparisons.append(result)
    valid = [x["mssd"] for x in baseline if x["mssd"] is not None]
    keys = ["arm", "n", "pred", "hits", "recall", "median_mssd"]
    hits = sum(x["hit"] for x in baseline)
    summary = [
        dict(
            zip(
                keys,
                [
                    "archived",
                    len(rows),
                    len(valid),
                    hits,
                    hits / len(rows),
                    np.median(valid),
                ],
            )
        )
    ]
    for g in groups.values():
        item = summarize(g)
        summary.append({k: item[k] for k in keys})
    save_csv(OUT / "comparison.csv", comparisons)
    save_csv(OUT / "summary.csv", summary)
    save_csv(OUT / "predictions.csv", [d for g in groups.values() for d in g])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("results/obj2_cad_icp_screen/scene1_coarser_ppf.json"),
    )
    args = parser.parse_args()
    if OUT.name != "history":
        raise SystemExit(
            "Set RELIABILITY_OUT to the history/ subdirectory of the study"
        )
    lock = read(OUT.parent / "primary/locked.json")
    assert lock["config"] == "mesh75-s2r5vox"
    dev = {r["key"] for r in read(OUT.parent / "splits.json")["dev"]}
    archive = read(args.archive)
    rows = panels(archive)
    write(OUT / "instances.json", rows)
    acquire(rows, 2, "mesh75", 5, [(2, "vox")])
    for row in rows:
        run_frame(row, lock["config"], "visible", 20)
    compare(archive, rows, lock, dev)
