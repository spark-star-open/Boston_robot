"""Create or verify SHA-256 manifest of final code, reports, figures and tables."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(include_replication: bool) -> list[Path]:
    patterns = [
        "README.md", "requirements.txt", "pyproject.toml", ".gitignore",
        "configs/primary.json", "configs/FREEZE_MANIFEST.json",
        "configs/DOCUMENT_REVISIONS.json",
        "report/REPORT.md", "report/PROTOCOL.md", "report/DEVIATIONS.md",
        "report/PUBLICATION_NOTES.md",
        "data/DATA_MANIFEST.json",
        "src/ppf_icp/*.py", "scripts/*.py", "tests/*.py",
        "artifacts/selection/*.csv", "artifacts/selection/*.json",
        "artifacts/runs/primary_v1.1/records.jsonl",
        "artifacts/runs/primary_v1.1/failures.jsonl",
        "artifacts/runs/primary_v1.1/run_meta.json",
        "artifacts/runs/primary_v1.1/object_training.jsonl",
        "artifacts/runs/primary_v1.1/tables/*",
        "artifacts/analysis/primary_v1.1/*.csv",
        "artifacts/analysis/primary_v1.1/*.json",
        "figures/primary/*.png",
        "figures/real/*.png", "figures/real/*.json",
        "artifacts/qc/repeatability.json",
        "artifacts/qc/final_checks.json",
    ]
    if include_replication:
        patterns += [
            "artifacts/runs/replication_v1.1/records.jsonl",
            "artifacts/runs/replication_v1.1/failures.jsonl",
            "artifacts/runs/replication_v1.1/run_meta.json",
            "artifacts/runs/replication_v1.1/tables/*",
            "artifacts/analysis/replication_v1.1/*.csv",
            "artifacts/analysis/replication_v1.1/*.json",
            "figures/replication/*.png",
        ]
    files: set[Path] = set()
    for pattern in patterns:
        files.update(p for p in ROOT.glob(pattern) if p.is_file())
    return sorted(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--allow-without-replication", action="store_true")
    args = ap.parse_args()
    manifest_path = ROOT / "artifacts/FINAL_MANIFEST.json"
    include_rep = (ROOT / "artifacts/runs/replication_v1.1/records.jsonl").exists() or not args.allow_without_replication
    files = collect(include_rep)
    current = {str(p.relative_to(ROOT)).replace("\\", "/"): {"sha256": digest(p), "bytes": p.stat().st_size} for p in files}
    if args.verify:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
        missing = sorted(set(old) - set(current))
        extra = sorted(set(current) - set(old))
        changed = sorted(k for k in set(old) & set(current) if old[k]["sha256"] != current[k]["sha256"])
        if missing or extra or changed:
            raise SystemExit(f"manifest mismatch: missing={missing} extra={extra} changed={changed}")
        print(f"manifest OK: {len(old)} files, {sum(v['bytes'] for v in old.values())} bytes")
        return
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "SHA-256",
        "note": "Final deliverables and formal raw/derived tables. Invalid v1.0 attempt, debug partial analysis and smoke runs are deliberately excluded but retained in the workspace for audit.",
        "file_count": len(current),
        "total_bytes": sum(v["bytes"] for v in current.values()),
        "files": current,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}: {len(current)} files, {manifest['total_bytes']} bytes")


if __name__ == "__main__":
    main()
