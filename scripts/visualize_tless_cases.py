"""Render side-by-side RGB projection overlays (GT vs PPF vs BaseICP vs Imp2D3D)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pose_3d.icp import icp_point_to_point, multi_hypothesis_icp  # noqa: E402
from pose_3d.metrics import compute_add_or_adds  # noqa: E402
from pose_3d.ppf import PPFMatcher  # noqa: E402
from pose_3d.tless_io import (  # noqa: E402
    depth_mask_to_pointcloud,
    load_models_info,
    load_ply_ascii,
    load_scene_annotations,
    remove_statistical_outliers,
    voxel_downsample,
)


def project_overlay(
    rgb: np.ndarray,
    model_pts: np.ndarray,
    cam_K: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    R_est: np.ndarray,
    t_est: np.ndarray,
    est_color: tuple[int, int, int],
) -> np.ndarray:
    """Draw GT (green) and estimated pose (est_color) projected CAD points on RGB."""
    vis = rgb.copy()
    h, w = vis.shape[:2]

    def draw_pts(R: np.ndarray, t: np.ndarray, color: tuple[int, int, int], radius: int = 1):
        p = model_pts @ R.T + t.reshape(1, 3)
        z = p[:, 2]
        valid = z > 10.0
        p = p[valid]
        z = z[valid]
        u = np.round(cam_K[0, 0] * p[:, 0] / z + cam_K[0, 2]).astype(np.int32)
        v = np.round(cam_K[1, 1] * p[:, 1] / z + cam_K[1, 2]).astype(np.int32)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        for ui, vi in zip(u[ok].tolist(), v[ok].tolist()):
            cv2.circle(vis, (ui, vi), radius, color, -1)

    draw_pts(R_gt, t_gt, (60, 220, 80), radius=1)  # Green = GT
    draw_pts(R_est, t_est, est_color, radius=1)
    return vis


def crop_around_mask(img: np.ndarray, mask: np.ndarray, pad: int = 35, size: int = 260) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    h, w = img.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    # Make square crop
    ch, cw = y1 - y0, x1 - x0
    side = max(ch, cw)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, min(h - side, cy - side // 2))
    x0 = max(0, min(w - side, cx - side // 2))
    crop = img[y0 : min(h, y0 + side), x0 : min(w, x0 + side)]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def add_header(panel: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    header_h = 46
    out = np.full((panel.shape[0] + header_h, panel.shape[1], 3), 245, dtype=np.uint8)
    out[header_h:, :] = panel
    cv2.putText(out, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 30, 50), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 80, 95), 1, cv2.LINE_AA)
    return out


def render_case(tless_dir: Path, out_dir: Path, scene_id: int, frame_idx: int, obj_id: int, tag: str) -> Path:
    models_info = load_models_info(tless_dir)
    minfo = models_info[obj_id]
    diam = float(minfo["diameter"])
    cam, gt, gt_info = load_scene_annotations(tless_dir, scene_id)

    fkey = str(frame_idx)
    inst_idx = [i for i, g in enumerate(gt[fkey]) if int(g["obj_id"]) == obj_id][0]
    gt_obj = gt[fkey][inst_idx]
    info_obj = gt_info[fkey][inst_idx]
    visib = float(info_obj["visib_fract"])

    sdir = tless_dir / "test_primesense" / f"{scene_id:06d}"
    rgb = cv2.imread(str(sdir / "rgb" / f"{frame_idx:06d}.png"))
    depth_raw = cv2.imread(str(sdir / "depth" / f"{frame_idx:06d}.png"), cv2.IMREAD_UNCHANGED)
    mask_img = cv2.imread(str(sdir / "mask_visib" / f"{frame_idx:06d}_{inst_idx:06d}.png"), cv2.IMREAD_GRAYSCALE)

    cam_K = np.array(cam[fkey]["cam_K"], dtype=np.float64).reshape(3, 3)
    depth_scale = float(cam[fkey]["depth_scale"])
    R_gt = np.array(gt_obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
    t_gt = np.array(gt_obj["cam_t_m2c"], dtype=np.float64)

    pts_full, norms_full = load_ply_ascii(tless_dir / "models_cad" / f"obj_{obj_id:06d}.ply")
    ppf_vox = max(diam * 0.065, 3.5)
    icp_vox = max(diam * 0.025, 1.5)
    pts_ppf, norms_ppf = voxel_downsample(pts_full, norms_full, ppf_vox)
    pts_icp, norms_icp = voxel_downsample(pts_full, norms_full, icp_vox)
    eval_pts = pts_icp[:: max(1, len(pts_icp) // 500)]
    draw_pts_sub = pts_icp[:: max(1, len(pts_icp) // 450)]

    matcher = PPFMatcher(diameter=diam, d_step_ratio=0.05, n_angle_bins=30)
    matcher.train(pts_ppf, norms_ppf)

    s_pts_raw, s_norms_raw = depth_mask_to_pointcloud(depth_raw, mask_img, cam_K, depth_scale, erode_px=0)
    s_pts_ppf, s_norms_ppf = voxel_downsample(s_pts_raw, s_norms_raw, ppf_vox)
    s_pts_base, _ = voxel_downsample(s_pts_raw, s_norms_raw, icp_vox)

    s_pts_er, s_norms_er = depth_mask_to_pointcloud(depth_raw, mask_img, cam_K, depth_scale, erode_px=2)
    s_pts_clean, s_norms_clean = voxel_downsample(s_pts_er, s_norms_er, icp_vox)
    s_pts_clean, s_norms_clean = remove_statistical_outliers(s_pts_clean, s_norms_clean, k=10, std_ratio=1.5)

    hyps = matcher.match(s_pts_ppf, s_norms_ppf, ref_step=4, top_k=8)
    h0 = hyps[0]
    res_base = icp_point_to_point(pts_icp, s_pts_base, h0.R, h0.t, max_corr_dist=0.15 * diam, max_iters=30)
    z_obs_map = depth_raw.astype(np.float64) * depth_scale
    _, res_2d3d = multi_hypothesis_icp(
        pts_icp, norms_icp, s_pts_clean, s_norms_clean, hyps,
        diameter=diam, cam_K=cam_K, z_obs_map=z_obs_map, mask_visib=mask_img,
    )

    e_ppf = compute_add_or_adds(h0.R, h0.t, R_gt, t_gt, eval_pts, minfo)
    e_base = compute_add_or_adds(res_base.R, res_base.t, R_gt, t_gt, eval_pts, minfo)
    e_2d3d = compute_add_or_adds(res_2d3d.R, res_2d3d.t, R_gt, t_gt, eval_pts, minfo)

    # Panel 1: full scene with target bbox
    scene_vis = rgb.copy()
    ys, xs = np.where(mask_img > 0)
    cv2.rectangle(scene_vis, (int(xs.min()) - 4, int(ys.min()) - 4), (int(xs.max()) + 4, int(ys.max()) + 4), (0, 220, 255), 2)
    p1 = cv2.resize(scene_vis, (260, 260))

    # Panels 2-4: zoomed overlays (BGR colors)
    ov_ppf = project_overlay(rgb, draw_pts_sub, cam_K, R_gt, t_gt, h0.R, h0.t, (0, 140, 255))       # Orange
    ov_base = project_overlay(rgb, draw_pts_sub, cam_K, R_gt, t_gt, res_base.R, res_base.t, (240, 120, 40))  # Blue
    ov_imp = project_overlay(rgb, draw_pts_sub, cam_K, R_gt, t_gt, res_2d3d.R, res_2d3d.t, (230, 50, 230))   # Magenta

    p2 = crop_around_mask(ov_ppf, mask_img)
    p3 = crop_around_mask(ov_base, mask_img)
    p4 = crop_around_mask(ov_imp, mask_img)

    row = np.hstack([
        add_header(p1, f"Scene {scene_id} F{frame_idx} Obj{obj_id}", f"vis={visib:.2f} | d={diam:.1f}mm"),
        add_header(p2, "PPF Top-1 (Orange)", f"ADD(-S): {e_ppf:.2f} mm"),
        add_header(p3, "BaseICP (Blue)", f"ADD(-S): {e_base:.2f} mm"),
        add_header(p4, "Imp2D3D (Magenta)", f"ADD(-S): {e_2d3d:.2f} mm"),
    ])

    # Footer legend
    footer = np.full((28, row.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        footer,
        f"Green = GT | Threshold 0.1d = {0.1*diam:.1f} mm | Case: {tag}",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (40, 50, 65),
        1,
        cv2.LINE_AA,
    )
    canvas = np.vstack([row, footer])
    out_path = out_dir / f"case_s{scene_id:02d}_f{frame_idx:03d}_obj{obj_id:02d}.png"
    cv2.imwrite(str(out_path), canvas)
    print(f"Saved {out_path} | PPF={e_ppf:.2f} Base={e_base:.2f} Imp2D3D={e_2d3d:.2f}", flush=True)
    return out_path


def main() -> int:
    tless_dir = ROOT / "tless"
    out_dir = ROOT / "results" / "vis_tless_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        (1, 1, 2, "Teammate PPT Slide 12 case (BaseICP drifts, Imp2D3D aligns)"),
        (5, 7, 27, "Occluded vis=0.67 (PPF/BaseICP fail, Imp2D3D rescues)"),
        (1, 1, 25, "Symmetric part (Imp3D failed 12.9mm, Imp2D3D -> 8.8mm)"),
        (8, 1, 22, "Failure case (180-deg pseudo-symmetry flip in PPF)"),
    ]
    for s, f, o, tag in cases:
        render_case(tless_dir, out_dir, s, f, o, tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
