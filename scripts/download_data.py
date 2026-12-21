"""Fetch the three official T-LESS archives into data/raw (reproducibility helper)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", default="https://hf-mirror.com/datasets/bop-benchmark/tless/resolve/main")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "configs/primary.json").read_text())
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg["expected_sha256"].items():
        dest = raw / name
        if dest.exists():
            h = sha256_file(dest)
            if h == expected:
                print("already present, hash ok:", name)
                continue
            raise RuntimeError(f"existing {dest} does not match expected hash")
        url = f"{args.mirror}/{name}"
        print("download", url, flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
            while True:
                chunk = r.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        h = sha256_file(dest)
        if h != expected:
            raise RuntimeError(f"hash mismatch for {name}: {h} != {expected}")
        print("ok:", name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
