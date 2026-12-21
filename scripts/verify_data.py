"""Verify official archives, extracted file counts, and record provenance."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg = json.loads((ROOT / "configs/primary.json").read_text())
    raw = ROOT / "data/raw"
    out = {"verified_utc": datetime.now(timezone.utc).isoformat(), "archives": {}}
    for name, expected in cfg["expected_sha256"].items():
        p = raw / name
        got = sha256(p)
        assert got == expected, f"hash mismatch {name}: {got} != {expected}"
        with ZipFile(p) as z:
            bad = z.testzip()
            if bad is not None:
                raise RuntimeError(f"CRC failure in {name}: {bad}")
            n_entries = len(z.namelist())
        out["archives"][name] = {
            "sha256": got, "sha256_expected_official": expected, "bytes": p.stat().st_size,
            "zip_entries": n_entries, "crc_check": "ok",
        }
    root = ROOT / "data/tless/test_primesense"
    counts = {
        "scene_directories": len([p for p in root.iterdir() if p.is_dir()]),
        "rgb_png": len(list(root.glob("*/rgb/*.png"))),
        "depth_png": len(list(root.glob("*/depth/*.png"))),
        "mask_all_png": len(list(root.glob("*/mask/*.png"))),
        "mask_visib_png": len(list(root.glob("*/mask_visib/*.png"))),
        "scene_gt_json": len(list(root.glob("*/scene_gt.json"))),
        "scene_gt_info_json": len(list(root.glob("*/scene_gt_info.json"))),
        "scene_camera_json": len(list(root.glob("*/scene_camera.json"))),
    }
    assert counts["rgb_png"] == counts["depth_png"] == 1000
    assert counts["scene_gt_json"] == 20
    models = {}
    for sub in ["models_cad", "models_eval", "models_reconst"]:
        models[sub] = len(list((ROOT / "data/tless" / sub).glob("obj_*.ply")))
    assert all(v == 30 for v in models.values())
    out["extracted_counts"] = counts
    out["model_counts"] = models
    out["license"] = "T-LESS BOP archive, CC BY 4.0 per BOP dataset page; cite Hodan et al. WACV 2017 and BOP ECCV 2018."
    out["official_source"] = "https://bop.felk.cvut.cz/datasets/ (archives fetched from hf-mirror.com/datasets/bop-benchmark/tless)"
    (ROOT / "data/DATA_MANIFEST.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
