"""Evaluate PPF + Baseline ICP vs Improved ICP on T-LESS test_primesense."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pose_3d.icp import icp_improved, icp_point_to_point, multi_hypothesis_icp  # noqa: E402
from pose_3d.metrics import (  # noqa: E402
    compute_add_or_adds,
    compute_rot_trans_error,
    is_symmetric,
)
from pose_3d.ppf import PPFMatcher  # noqa: E402
from pose_3d.tless_io import (  # noqa: E402
    depth_mask_to_pointcloud,
    load_models_info,
    load_ply_ascii,
    load_scene_annotations,
    remove_statistical_outliers,
    voxel_downsample,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T-LESS PPF + ICP baseline & improved eval")
    p.add_argument("--tless-dir", default="tless")
    p.add_argument("--scenes", type=int, nargs="+", default=[1, 2, 5, 8, 12, 16])
    p.add_argument("--frames-per-scene", type=int, default=2)
    p.add_argument("--max-instances", type=int, default=36)
    p.add_argument("--max-high-vis", type=int, default=None, help="cap high-vis (>=0.85) instances")
    p.add_argument("--max-occluded", type=int, default=None, help="cap occluded (<0.85) instances")
    p.add_argument("--min-visib", type=float, default=0.35)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--out", default="results/tless_ppf_icp_eval.json")
    return p.parse_args()


def summarize(records: list[dict], key: str) -> dict:
    adds = np.array([r[key]["add_mm"] for r in records], dtype=np.float64)
    trans = np.array([r[key]["trans_mm"] for r in records], dtype=np.float64)
    diams = np.array([r["diameter"] for r in records], dtype=np.float64)
    rec10 = float(np.mean(adds < 0.10 * diams) * 100.0)
    rec20 = float(np.mean(adds < 0.20 * diams) * 100.0)
    return {
        "mean_add_mm": round(float(np.mean(adds)), 2),
        "median_add_mm": round(float(np.median(adds)), 2),
        "mean_trans_mm": round(float(np.mean(trans)), 2),
        "recall_0.1d_pct": round(rec10, 1),
        "recall_0.2d_pct": round(rec20, 1),
    }


def main() -> int:
    a = parse_args()
    tless_dir = ROOT / a.tless_dir
    models_info = load_models_info(tless_dir)

    model_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PPFMatcher]] = {}

    def get_model(obj_id: int):
        if obj_id not in model_cache:
            ply_path = tless_dir / "models_cad" / f"obj_{obj_id:06d}.ply"
            pts_full, norms_full = load_ply_ascii(ply_path)
            diam = float(models_info[obj_id]["diameter"])
            # ~250-450 pts for fast PPF, ~1200-2000 pts for ICP & eval
            ppf_vox = max(diam * 0.065, 3.5)
            icp_vox = max(diam * 0.025, 1.5)
            pts_ppf, norms_ppf = voxel_downsample(pts_full, norms_full, ppf_vox)
            pts_icp, norms_icp = voxel_downsample(pts_full, norms_full, icp_vox)
            matcher = PPFMatcher(diameter=diam, d_step_ratio=0.05, n_angle_bins=30)
            matcher.train(pts_ppf, norms_ppf)
            model_cache[obj_id] = (pts_ppf, pts_icp, norms_icp, matcher)
        return model_cache[obj_id]

    records: list[dict] = []
    n_hi = 0
    n_occ = 0
    t0 = time.perf_counter()

    for scene_id in a.scenes:
        if len(records) >= a.max_instances:
            break
        cam, gt, gt_info = load_scene_annotations(tless_dir, scene_id)
        sdir = tless_dir / "test_primesense" / f"{scene_id:06d}"
        frame_keys = sorted(gt.keys(), key=lambda x: int(x))
        # Pick evenly spaced frames
        step = max(1, len(frame_keys) // a.frames_per_scene)
        chosen_frames = frame_keys[::step][: a.frames_per_scene]

        for fkey in chosen_frames:
            if len(records) >= a.max_instances:
                break
            f_idx = int(fkey)
            depth_path = sdir / "depth" / f"{f_idx:06d}.png"
            depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if depth_raw is None:
                continue

            cam_K = np.array(cam[fkey]["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(cam[fkey]["depth_scale"])

            for inst_idx, (gt_obj, info_obj) in enumerate(zip(gt[fkey], gt_info[fkey])):
                if len(records) >= a.max_instances:
                    break
                visib = float(info_obj.get("visib_fract", 1.0))
                if visib < a.min_visib or info_obj.get("px_count_visib", 0) < 200:
                    continue
                is_occ = visib < 0.85
                if is_occ and a.max_occluded is not None and n_occ >= a.max_occluded:
                    continue
                if (not is_occ) and a.max_high_vis is not None and n_hi >= a.max_high_vis:
                    continue

                obj_id = int(gt_obj["obj_id"])
                R_gt = np.array(gt_obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_gt = np.array(gt_obj["cam_t_m2c"], dtype=np.float64)
                minfo = models_info[obj_id]
                diam = float(minfo["diameter"])

                mask_path = sdir / "mask_visib" / f"{f_idx:06d}_{inst_idx:06d}.png"
                mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask_img is None:
                    continue

                # 1) Raw masked point cloud (for baseline PPF + Baseline ICP)
                s_pts_raw, s_norms_raw = depth_mask_to_pointcloud(
                    depth_raw, mask_img, cam_K, depth_scale, erode_px=0
                )
                if len(s_pts_raw) < 30:
                    continue
                icp_vox = max(diam * 0.025, 1.5)
                ppf_vox = max(diam * 0.065, 3.5)
                s_pts_ppf, s_norms_ppf = voxel_downsample(s_pts_raw, s_norms_raw, ppf_vox)
                s_pts_base, _ = voxel_downsample(s_pts_raw, s_norms_raw, icp_vox)

                # 2) Cleaned scene point cloud (mask erosion + statistical outlier removal)
                s_pts_er, s_norms_er = depth_mask_to_pointcloud(
                    depth_raw, mask_img, cam_K, depth_scale, erode_px=2
                )
                if len(s_pts_er) < 30:
                    s_pts_er, s_norms_er = s_pts_raw, s_norms_raw
                s_pts_clean, s_norms_clean = voxel_downsample(s_pts_er, s_norms_er, icp_vox)
                s_pts_clean, s_norms_clean = remove_statistical_outliers(
                    s_pts_clean, s_norms_clean, k=10, std_ratio=1.5
                )
                if len(s_pts_clean) < 20:
                    continue

                _, pts_icp, norms_icp, matcher = get_model(obj_id)

                hyps = matcher.match(
                    s_pts_ppf, s_norms_ppf, ref_step=4, top_k=a.top_k
                )
                if not hyps:
                    continue

                # Eval points (subset of icp model points for fast ADD/ADD-S)
                eval_pts = pts_icp[:: max(1, len(pts_icp) // 500)]

                # Method A: PPF Top-1
                h0 = hyps[0]
                # Method B: PPF Top-1 + Baseline Point-to-Point ICP
                res_base = icp_point_to_point(
                    pts_icp,
                    s_pts_base,
                    h0.R,
                    h0.t,
                    max_corr_dist=0.15 * diam,
                    max_iters=30,
                )
                # Method C: PPF Top-1 + Improved ICP
                res_imp1 = icp_improved(
                    pts_icp,
                    norms_icp,
                    s_pts_clean,
                    s_norms_clean,
                    h0.R,
                    h0.t,
                    diameter=diam,
                    use_visible_culling=True,
                )
                # Method D & E: PPF Top-K + Improved ICP (3D-only vs 2D+3D Silhouette & Depth Verification)
                z_obs_map = depth_raw.astype(np.float64) * depth_scale
                res_impk, res_impk_2d3d = multi_hypothesis_icp(
                    pts_icp,
                    norms_icp,
                    s_pts_clean,
                    s_norms_clean,
                    hyps,
                    diameter=diam,
                    cam_K=cam_K,
                    z_obs_map=z_obs_map,
                    mask_visib=mask_img,
                )

                def eval_pose(R_p: np.ndarray, t_p: np.ndarray) -> dict:
                    add_mm = compute_add_or_adds(R_p, t_p, R_gt, t_gt, eval_pts, minfo)
                    r_deg, t_mm = compute_rot_trans_error(R_p, t_p, R_gt, t_gt)
                    return {
                        "add_mm": round(add_mm, 2),
                        "rot_deg": round(r_deg, 2),
                        "trans_mm": round(t_mm, 2),
                    }

                rec = {
                    "scene": scene_id,
                    "frame": f_idx,
                    "inst": inst_idx,
                    "obj_id": obj_id,
                    "symmetric": is_symmetric(minfo),
                    "diameter": round(diam, 2),
                    "visib_fract": round(visib, 3),
                    "ppf_top1": eval_pose(h0.R, h0.t),
                    "ppf_base_icp": eval_pose(res_base.R, res_base.t),
                    "ppf_imp_icp_top1": eval_pose(res_imp1.R, res_imp1.t),
                    "ppf_imp_icp_topk": eval_pose(res_impk.R, res_impk.t),
                    "ppf_imp_icp_2d3d": eval_pose(res_impk_2d3d.R, res_impk_2d3d.t),
                }
                records.append(rec)
                if is_occ:
                    n_occ += 1
                else:
                    n_hi += 1
                print(
                    f"[{len(records)}/{a.max_instances}] s{scene_id:02d} f{f_idx:03d} obj{obj_id:02d} "
                    f"vis={visib:.2f} | PPF={rec['ppf_top1']['add_mm']} "
                    f"BaseICP={rec['ppf_base_icp']['add_mm']} "
                    f"Imp3D={rec['ppf_imp_icp_topk']['add_mm']} "
                    f"Imp2D3D={rec['ppf_imp_icp_2d3d']['add_mm']}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    methods = [
        "ppf_top1",
        "ppf_base_icp",
        "ppf_imp_icp_top1",
        "ppf_imp_icp_topk",
        "ppf_imp_icp_2d3d",
    ]
    summary = {m: summarize(records, m) for m in methods}

    # Diagnostic breakdown: where did baseline ICP degrade vs PPF Top-1?
    degraded = [
        r for r in records
        if r["ppf_base_icp"]["add_mm"] > r["ppf_top1"]["add_mm"] + 1.0
    ]
    improved_base = [
        r for r in records
        if r["ppf_base_icp"]["add_mm"] < r["ppf_top1"]["add_mm"] - 1.0
    ]
    high_vis = [r for r in records if r["visib_fract"] >= 0.85]
    low_vis = [r for r in records if r["visib_fract"] < 0.85]

    print(f"\nEvaluated {len(records)} instances in {elapsed:.1f}s")
    print("=" * 78)
    print(f"{'Method':<22} {'MeanADD':>9} {'MedADD':>9} {'MeanTrans':>10} {'R@0.1d':>8} {'R@0.2d':>8}")
    print("-" * 78)
    for m in methods:
        s = summary[m]
        print(
            f"{m:<22} {s['mean_add_mm']:>8.2f} {s['median_add_mm']:>8.2f} "
            f"{s['mean_trans_mm']:>9.2f} {s['recall_0.1d_pct']:>7.1f}% {s['recall_0.2d_pct']:>7.1f}%"
        )
    print("=" * 78)
    print(
        f"Baseline ICP vs PPF Top-1: improved={len(improved_base)}, "
        f"degraded={len(degraded)}, unchanged={len(records) - len(improved_base) - len(degraded)}"
    )
    if high_vis and low_vis:
        print(
            f"High visib (>=0.85, n={len(high_vis)}): "
            f"PPF={summarize(high_vis, 'ppf_top1')['recall_0.1d_pct']}% | "
            f"BaseICP={summarize(high_vis, 'ppf_base_icp')['recall_0.1d_pct']}% | "
            f"Imp3D={summarize(high_vis, 'ppf_imp_icp_topk')['recall_0.1d_pct']}% | "
            f"Imp2D3D={summarize(high_vis, 'ppf_imp_icp_2d3d')['recall_0.1d_pct']}%"
        )
        print(
            f"Occluded (<0.85, n={len(low_vis)}):    "
            f"PPF={summarize(low_vis, 'ppf_top1')['recall_0.1d_pct']}% | "
            f"BaseICP={summarize(low_vis, 'ppf_base_icp')['recall_0.1d_pct']}% | "
            f"Imp3D={summarize(low_vis, 'ppf_imp_icp_topk')['recall_0.1d_pct']}% | "
            f"Imp2D3D={summarize(low_vis, 'ppf_imp_icp_2d3d')['recall_0.1d_pct']}%"
        )

    out_path = ROOT / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved detailed results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
