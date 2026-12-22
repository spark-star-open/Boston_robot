#!/usr/bin/env python3
"""Phase III input/model/environment manifest (no inference)."""
from __future__ import annotations
import json, hashlib, subprocess, sys, platform
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_iii"
P2 = ROOT / "research/pose_trust_ii"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    model = ROOT.parent / "weights/mobile_sam.pt"
    inputs = {
        "protocol": R / "protocol.md",
        "splits": ROOT / "ppf_icp/results/reliability/splits.json",
        "phase2_clean_predictor_scores": P2 / "eval/clean_predictor_scores.csv",
        "phase2_clean_precision_validation": P2 / "eval/clean_precision_validation.json",
        "phase1_panel_C_scores": ROOT / "research/pose_trust/eval/panel_C_scores.csv",
    }
    out = {
        "protocol_sha256": sha(R / "protocol.md"),
        "phase2_base_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "main_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "main"], text=True).strip(),
        "inputs": {k: {"path": str(v.relative_to(ROOT)), "sha256": sha(v), "bytes": v.stat().st_size} for k, v in inputs.items()},
        "model": {"path_at_run": str(model), "sha256": sha(model), "bytes": model.stat().st_size,
                  "url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt"},
        "tless_manifest_copy": "manifest/tless_manifest.json",
        "tless_source": str((P2 / "manifest/tless_manifest.json").relative_to(ROOT)),
        "test_split": {"n": 480, "unique_keys": 480, "scenes": [4,5,6,7,8,9,10,11,12,13,14,15], "images": 334, "objects": 20},
        "environment_root_venv": {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
                                  "note": "torch 2.15.0 / torchvision 0.29.2 / ultralytics 8.4.216 recorded in eval/mask_generation_meta.json"},
        "environment_pose_venv": {"python": "3.12.14", "numpy": "2.5.5", "opencv": "4.14.0", "open3d": "0.19.0"},
    }
    (R / "manifest/sources.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (R / "manifest/tless_manifest.json").write_bytes((P2 / "manifest/tless_manifest.json").read_bytes())
    print(json.dumps(out, indent=2)[:3000])


if __name__ == "__main__":
    main()
