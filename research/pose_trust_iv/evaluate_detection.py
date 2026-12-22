#!/usr/bin/env python3
"""Phase IV-A evaluation: target detection recall of zero-shot YOLOE proposals (GT only for scoring)."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_iv"
DATA = ROOT / "ppf_icp/data/tless"
SPLITS = ROOT / "ppf_icp/results/reliability/splits.json"
import cv2


def bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0: return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    un = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / un if un > 0 else 0.0


def load_dets(path):
    with open(path, encoding="utf-8") as f: rows = list(csv.DictReader(f))
    by = defaultdict(list)
    for r in rows:
        by[r["image_key"]].append({"prompt": r["prompt"], "box": (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])), "conf": float(r["conf"])})
    return rows, by


def prompt_set(by, prompt=None):
    return {k: [d for d in v if prompt is None or d["prompt"] == prompt] for k, v in by.items()}


def target_recall(targets, dets_by, thresholds=(0.1, 0.3, 0.5)):
    best = []
    for t in targets:
        boxes = dets_by.get(t["image_key"], [])
        vals = [iou(t["bbox"], d["box"]) for d in boxes]
        b = max(vals) if vals else 0.0
        best.append(b)
    best = np.asarray(best, float)
    return best, {str(th): float((best >= th).mean()) for th in thresholds}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=str(R / "eval")); args = ap.parse_args()
    out = Path(args.outdir)
    rows = json.loads(SPLITS.read_text())["test"]
    target = []
    for r in rows:
        m = cv2.imread(str(DATA / f"test_primesense/{r['s']:06}/mask_visib/{r['i']:06}_{r['j']:06}.png"), -1)
        if m is None: raise SystemExit(f"missing mask {r['key']}")
        bb = bbox(m > 0)
        if bb is None: raise SystemExit(f"empty visible target mask {r['key']}")
        target.append({"key": r["key"], "image_key": f"{r['s']:02d}_{r['i']:06}", "scene": r["s"], "object": r["o"], "bbox": bb})
    det_rows, by_image = load_dets(out / "detections.csv")
    det_prompts = sorted({d["prompt"] for d in det_rows})
    meta = json.loads((out / "detection_meta.json").read_text())
    union = prompt_set(by_image)
    best_union, rec_union = target_recall(target, union)
    # per-prompt (target recall at 0.5) and box counts
    per_prompt = []
    for p in meta["prompts"]:
        best, rec = target_recall(target, prompt_set(by_image, p))
        per_prompt.append({"prompt": p, "target_recall_0.1": rec["0.1"], "target_recall_0.3": rec["0.3"],
                           "target_recall_0.5": rec["0.5"], "mean_best_iou": float(best.mean()),
                           "n_detection_boxes": int(sum(len(v) for v in prompt_set(by_image, p).values()))})
    # per target table
    with (out / "target_detection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "image_key", "scene", "object", "best_iou", "hit_at_0.5", "any_box"]); w.writeheader()
        for t, b in zip(target, best_union):
            w.writerow({"key": t["key"], "image_key": t["image_key"], "scene": t["scene"], "object": t["object"],
                        "best_iou": float(b), "hit_at_0.5": int(b >= 0.5), "any_box": int(len(union.get(t["image_key"], [])) > 0)})
    # image-level counts
    counts = {r["image_key"]: int(r["boxes_union"]) for r in csv.DictReader((out / "detection_image_counts.csv").open())}
    nbox = np.array(list(counts.values()), int)
    # image-level descriptive GT recall/precision over all visible instances
    imgrows = []; all_gt_n = all_gt_hit = all_pred_n = all_pred_hit = 0
    for ik in sorted(counts):
        s, i = int(ik[:2]), int(ik.split("_")[1])
        gboxes = []
        for f in sorted((DATA / f"test_primesense/{s:06}/mask_visib").glob(f"{i:06}_*.png")):
            m = cv2.imread(str(f), -1)
            if m is None: continue
            bb = bbox(m > 0)
            if bb is not None: gboxes.append(bb)
        pboxes = [d["box"] for d in union.get(ik, [])]
        gcov = sum(any(iou(g, p) >= 0.5 for p in pboxes) for g in gboxes)
        pmatch = sum(any(iou(g, p) >= 0.5 for g in gboxes) for p in pboxes)
        imgrows.append({"image_key": ik, "n_gt_instances": len(gboxes), "n_pred_boxes": len(pboxes),
                        "gt_covered_0.5": gcov, "pred_matched_0.5": pmatch})
        all_gt_n += len(gboxes); all_gt_hit += gcov; all_pred_n += len(pboxes); all_pred_hit += pmatch
    # outputs
    with (out / "detection_by_prompt.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prompt[0])); w.writeheader(); w.writerows(per_prompt)
    with (out / "image_detection_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(imgrows[0])); w.writeheader(); w.writerows(imgrows)
    gate = bool(rec_union["0.5"] >= 0.5)
    summary = {"protocol": "Pose-Trust IV-A v1.0",
               "gate": "PASS" if gate else "FAIL_STOP",
               "gate_rule": "target recall@IoU>=0.5 >= 0.50 required to proceed",
               "target_n": len(target), "unique_images": len(counts), "detections": len(det_rows), "prompts": meta["prompts"],
               "union_target_recall": rec_union, "union_best_iou": {"mean": float(best_union.mean()), "median": float(np.median(best_union)), "min": float(best_union.min()), "max": float(best_union.max())},
               "boxes_per_image": {"mean": float(nbox.mean()), "median": float(np.median(nbox)), "min": int(nbox.min()), "max": int(nbox.max()), "images_zero": int((nbox == 0).sum())},
               "image_level": {"n_gt_instances": all_gt_n, "gt_recall_at_0.5": all_gt_hit / all_gt_n if all_gt_n else None,
                               "proposal_precision_at_0.5": all_pred_hit / all_pred_n if all_pred_n else None},
               "per_prompt": per_prompt}
    (out / "detection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
