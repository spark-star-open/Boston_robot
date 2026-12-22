#!/usr/bin/env python3
"""Phase III mask generation: oracle-box-prompted MobileSAM on the fixed 480 test split.

Run with root `.venv` (torch + ultralytics). Only RGB + GT visible-mask bbox prompt
are given to MobileSAM; the GT mask is used to build that box and to score masks.
Outputs: eval/pred_masks/*.png (480 lossless masks), eval/mask_quality.csv, eval/mask_generation_meta.json.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ppf_icp/data/tless"
SPLITS = ROOT / "ppf_icp/results/reliability/splits.json"
OUT = ROOT / "research/pose_trust_iii/eval"
MODEL_SHA = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt"


def bbox_from_mask(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty GT mask cannot define a prompt box")
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def mask_quality(pred, gt):
    """Both boolean arrays; area=0 conventions exactly as protocol."""
    pa, ga = int(pred.sum()), int(gt.sum())
    inter = int((pred & gt).sum())
    union = pa + ga - inter
    return {
        "pred_area": pa, "gt_area": ga,
        "mask_iou": inter / union if union else 0.0,
        "mask_recall": inter / ga if ga else 0.0,
        "mask_precision": inter / pa if pa else 0.0,
        "area_ratio": pa / ga if ga else 0.0,
    }


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT.parent / "weights/mobile_sam.pt"))
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.outdir); masks_dir = out / "pred_masks"; masks_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    actual_sha = sha_file(model_path)
    if actual_sha != MODEL_SHA:
        raise SystemExit(f"model sha mismatch: {actual_sha} != {MODEL_SHA}")
    from ultralytics import SAM
    import torch
    rows = json.loads(SPLITS.read_text())["test"]
    assert len(rows) == 480 and len({r["key"] for r in rows}) == 480
    model = SAM(str(model_path))
    model.to("cpu")
    details = []
    t_all = time.time()
    meta_defaults = None
    for n, r in enumerate(rows, 1):
        key, s, i, j = r["key"], r["s"], r["i"], r["j"]
        folder = DATA / f"test_primesense/{s:06}"
        img = cv2.imread(str(folder / f"rgb/{i:06}.png"))
        gt = cv2.imread(str(folder / f"mask_visib/{i:06}_{j:06}.png"), cv2.IMREAD_UNCHANGED)
        if img is None or gt is None or gt.shape[:2] != img.shape[:2]:
            raise SystemExit(f"missing/mismatched RGB/GT for {key}")
        gt_bool = gt > 0
        bbox = bbox_from_mask(gt_bool)
        t0 = time.time()
        try:
            result = model(img, bboxes=[bbox], verbose=False, device="cpu")
        except Exception as e:
            raise SystemExit(f"inference error {key}: {e!r}")
        if meta_defaults is None:
            args_ns = getattr(getattr(model, "predictor", None), "args", None)
            meta_defaults = {"conf": getattr(args_ns, "conf", None),
                             "imgsz": getattr(args_ns, "imgsz", None),
                             "torch_threads": torch.get_num_threads(),
                             "model_mask_threshold": float(getattr(model.model, "mask_threshold", float("nan")))}
        dt = time.time() - t0
        rr = result[0]
        missing = 0; empty = 0
        masks = None if rr.masks is None else rr.masks.data
        if masks is None or len(masks) == 0:
            missing = 1; empty = 0
            mask_bool = np.zeros(img.shape[:2], dtype=bool)
        else:
            if len(masks) != 1:
                raise SystemExit(f"unexpected multiple masks for {key}: {len(masks)}")
            arr = masks[0].detach().cpu().numpy()
            if arr.shape != img.shape[:2]:
                raise SystemExit(f"mask shape {arr.shape} != image {img.shape[:2]} for {key}")
            mask_bool = arr > 0.5
            empty = int(not mask_bool.any())
        # save lossless predicted mask (including all-zero)
        rel = masks_dir / f"{key}.png"
        cv2.imwrite(str(rel), (mask_bool.astype(np.uint8) * 255))
        msha = sha_file(rel)
        q = mask_quality(mask_bool, gt_bool)
        row = {"key": key, "scene": s, "object": r["o"],
               "prompt_xmin": bbox[0], "prompt_ymin": bbox[1], "prompt_xmax": bbox[2], "prompt_ymax": bbox[3],
               **q, "mask_empty": empty, "mask_missing": missing,
               "mask_path": str(rel.relative_to(ROOT)), "mask_sha256": msha, "seconds": dt}
        details.append(row)
        if n % 40 == 0 or n == 480:
            print(f"[{n}/480] {key} iou={q['mask_iou']:.3f} missing={missing} empty={empty} elapsed={time.time()-t_all:.1f}s", flush=True)
    with (out / "mask_quality.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["key", "scene", "object", "prompt_xmin", "prompt_ymin", "prompt_xmax", "prompt_ymax",
                  "pred_area", "gt_area", "mask_iou", "mask_recall", "mask_precision", "area_ratio",
                  "mask_empty", "mask_missing", "mask_path", "mask_sha256", "seconds"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(details)
    meta = {"model_path": str(model_path), "model_url": MODEL_URL, "model_sha256": MODEL_SHA,
            "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": __import__("ultralytics").__version__,
                        "opencv": cv2.__version__, "numpy": np.__version__},
            "actual_after_first_call": meta_defaults,
            "protocol": "Pose-Trust III v1.1", "n": len(details), "elapsed_s": time.time() - t_all}
    (out / "mask_generation_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
