"""Extract verified archives into the layout used by the study (after download_data.py)."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    raw, dest = ROOT / "data/raw", ROOT / "data/tless"
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(raw / "tless_base.zip") as z:
        for member in z.infolist():
            rel = Path(member.filename)
            # The base archive has a top-level tless/ directory; the other two
            # archives unpack directly into the dataset root.
            parts = rel.parts[1:] if rel.parts and rel.parts[0] == "tless" else rel.parts
            if not parts:
                continue
            target = dest.joinpath(*parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open("wb") as out:
                    while chunk := src.read(8 * 1024 * 1024):
                        out.write(chunk)
    for name in ["tless_models.zip", "tless_test_primesense_bop19.zip"]:
        with ZipFile(raw / name) as z:
            z.extractall(dest)
    print("extracted into", dest)


if __name__ == "__main__":
    main()
