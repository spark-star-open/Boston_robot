#!/usr/bin/env python3
"""Phase IV-A feasibility gate: zero-shot YOLOE boxes for T-LESS test (no GT prompt)."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ppf_icp/data/tless"
SPLITS = ROOT / "ppf_icp/results/reliability/splits.json"
PROMPTS = ["small object", "object", "item", "component", "part", "device", "tool",
           "hardware", "industrial part", "appliance", "metal object", "plastic object"]
YOLOE_SHA = "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3"
CLIP_SHA = "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "weights/yoloe-11s-seg.pt"))
    ap.add_argument("--out", default=str(ROOT / "research/pose_trust_iv/eval/detections.csv"))
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    weight = Path(args.weights).resolve()
    if sha(weight) != YOLOE_SHA: raise SystemExit("YOLOE weight SHA mismatch")
    clip = weight.parent / "mobileclip_blt.ts"
    if not clip.exists() or sha(clip) != CLIP_SHA: raise SystemExit("mobileclip_blt.ts missing/SHA mismatch")
    out = Path(args.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(SPLITS.read_text())["test"]
    assert len(rows) == 480 and len({r["key"] for r in rows}) == 480
    images = sorted({(r["s"], r["i"]) for r in rows})
    assert len(images) == 334
    os.chdir(weight.parent)  # YOLOE finds mobileclip_blt.ts beside the weights
    from ultralytics import YOLOE
    import torch
    model = YOLOE(str(weight))
    tpes = {p: model.get_text_pe([p]) for p in PROMPTS}
    start = time.time(); details = []; img_stats = []
    for n, (s, i) in enumerate(images, 1):
        path = DATA / f"test_primesense/{s:06}/rgb/{i:06}.png"
        img = cv2.imread(str(path))
        if img is None: raise SystemExit(f"missing image {path}")
        nboxes = 0
        for p in PROMPTS:
            model.set_classes([p], tpes[p])
            rr = model.predict(img, conf=args.conf, imgsz=args.imgsz, device="cpu", verbose=False)[0]
            if rr.boxes is None or len(rr.boxes) == 0: continue
            xyxy = rr.boxes.xyxy.cpu().numpy(); conf = rr.boxes.conf.cpu().numpy()
            for b, cf in zip(xyxy, conf):
                details.append({"image_key": f"{s:02d}_{i:06}", "scene": s, "image": i, "prompt": p,
                                "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
                                "conf": float(cf)})
                nboxes += 1
        img_stats.append({"image_key": f"{s:02d}_{i:06}", "scene": s, "image": i, "boxes_union": nboxes})
        if n % 25 == 0 or n == len(images):
            print(f"[{n}/{len(images)}] boxes={len(details)} elapsed={time.time()-start:.1f}s", flush=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        fields = ["image_key", "scene", "image", "prompt", "x1", "y1", "x2", "y2", "conf"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(details)
    with (out.parent / "detection_image_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(img_stats[0])); w.writeheader(); w.writerows(img_stats)
    meta = {"protocol": "Pose-Trust IV-A v1.0", "model": "yoloe-11s-seg.pt", "model_sha256": YOLOE_SHA,
            "text_encoder": "mobileclip_blt.ts", "text_encoder_sha256": CLIP_SHA,
            "weights_path": str(weight), "prompts": PROMPTS, "conf": args.conf, "imgsz": args.imgsz,
            "unique_images": len(images), "target_instances": len(rows), "detections": len(details),
            "elapsed_s": time.time() - start, "python": sys.version.split()[0], "torch": torch.__version__,
            "ultralytics": __import__("ultralytics").__version__}
    (out.parent / "detection_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=2)[:2500], flush=True)


if __name__ == "__main__":
    main()
