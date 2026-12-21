"""Record cryptographic hashes of the protocol and executable configuration."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    files = [
        "configs/primary.json",
        "report/PROTOCOL.md",
        "scripts/select_cases.py",
        "src/ppf_icp/geometry.py",
        "src/ppf_icp/icp.py",
        "src/ppf_icp/metrics.py",
        "src/ppf_icp/io_tless.py",
        "src/ppf_icp/ppf.py",
        "src/ppf_icp/ply.py",
        "src/ppf_icp/pipeline.py",
    ]
    manifest = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Hashes recorded before formal PPF/ICP result computation.",
        "files": {f: sha256_file(root / f) for f in files},
    }
    out = root / "configs" / "FREEZE_MANIFEST.json"
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old["files"] != manifest["files"]:
            raise RuntimeError("Frozen files changed; refusing to overwrite manifest invisibly")
    else:
        out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
