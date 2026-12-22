#!/usr/bin/env python3
"""Write manifest/sources.json + manifest/tless_manifest.json (no analysis)."""
from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, open3d, scipy

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research/pose_trust_ii"
DATA = ROOT / "ppf_icp/data/tless"

def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    inputs = {
        "phase1_panel_C_scores": "research/pose_trust/eval/panel_C_scores.csv",
        "phase1_risk_primary": "research/pose_trust/eval/risk_primary.json",
        "phase1_residual_summary": "research/pose_trust/eval/residual_summary.json",
        "reliability_splits": "ppf_icp/results/reliability/splits.json",
        "stress_preselection_decisions": "ppf_icp/results/reliability/study/stress_results/preselection_decisions.csv",
        "stress_decisions": "ppf_icp/results/reliability/study/stress_results/decisions.csv",
        "stress_preselection_summary": "ppf_icp/results/reliability/study/stress_results/preselection.csv",
        "primary_locked": "ppf_icp/results/reliability/study/primary/locked.json",
        "reliability_measurements_zip": "ppf_icp/results/reliability/measurements.zip",
        "research2_evidence_zip": "ppf_icp/results/research2/evidence.zip",
    }
    inp = {k: {"path": v, "sha256": sha_file(ROOT / v), "bytes": (ROOT / v).stat().st_size} for k, v in inputs.items()}

    # Full T-LESS manifest digest (relative path, size, sha256; sorted by path)
    files = sorted(p for p in DATA.rglob("*") if p.is_file())
    def one(p):
        rel = p.relative_to(DATA).as_posix()
        return p, rel, p.stat().st_size, sha_file(p)
    with ThreadPoolExecutor(max_workers=16) as ex:
        info = list(ex.map(one, files))
    rows = []
    counts = {}
    total = 0
    for p, rel, size, digest_one in info:
        kind = rel.split("/")[2] if rel.startswith("test_primesense/") else rel.split("/")[0]
        counts[kind] = counts.get(kind, 0) + 1
        total += size
        rows.append(f"{rel}\t{size}\t{digest_one}\n")
    digest = hashlib.sha256("".join(rows).encode()).hexdigest()
    (R / "manifest/tless_manifest.json").write_text(json.dumps({
        "root": "ppf_icp/data/tless", "file_count": len(rows), "total_bytes": total,
        "counts_by_kind": counts, "digest_sha256": digest,
        "digest_rule": "sha256 over sorted concatenation of (relative_path<TAB>size<TAB>sha256<LF>)",
    }, indent=2) + "\n")
    sources = {
        "protocol_version": "v1.1", "protocol_sha256": sha_file(R / "protocol.md"),
        "phase1_results_commit": "d8215757e582273f4889f85eaef0317bb9b27c78",
        "base_main": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "main"], text=True).strip(),
        "inputs": inp,
        "tless_manifest": "manifest/tless_manifest.json",
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "opencv": cv2.__version__, "open3d": open3d.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(),
            "thread_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]},
        },
    }
    (R / "manifest/sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(json.dumps({"protocol": sources["protocol_sha256"], "data_files": len(rows), "data_digest": digest,
                      "counts": counts}, indent=2)[:3000])

if __name__ == "__main__":
    main()
