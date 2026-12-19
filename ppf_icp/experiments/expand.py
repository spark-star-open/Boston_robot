"""Prospectively list unused frames and additional instances on existing frames."""

import hashlib
import os
from pathlib import Path

from holdout import retain
from sampling import OUT, ROOT, read


def eligible():
    for scene in range(2, 21):
        folder = ROOT / f"test_primesense/{scene:06}"
        gt = read(folder / "scene_gt.json")
        info = read(folder / "scene_gt_info.json")
        for depth in sorted((folder / "depth").glob("*.png")):
            i = int(depth.stem)
            for j, item in enumerate(info[str(i)]):
                if item["visib_fract"] < 0.1:
                    continue
                yield {
                    "key": f"{scene:02}_{i:04}_{j:02}",
                    "s": scene,
                    "i": i,
                    "j": j,
                    "o": gt[str(i)][j]["obj_id"],
                    "v": item["visib_fract"],
                    "valid_fraction": item["px_count_valid"]
                    / max(1, item["px_count_all"]),
                }


def main():
    old = read(OUT / "splits.json")
    used = old["dev"] + old["test"]
    for name in ("confirm", "holdout"):
        used.extend(read(OUT / name / "splits.json")["test"])
    keys = {r["key"] for r in used}
    frames = {(r["s"], r["i"]) for r in used}
    panels = {"fresh": [], "expand": []}
    for r in eligible():
        if r["s"] <= 3:
            if (r["s"], r["i"]) not in frames:
                panels["fresh"].append(r)
        elif r["key"] not in keys:
            panels["expand"].append(r)
    summary = {}
    for name, rows in panels.items():
        added = {r["key"] for r in rows}
        assert len(added) == len(rows) and not keys.intersection(added)
        keys.update(added)
        dest = OUT / name / "splits.json"
        retain(dest, {"test": rows})
        summary[name] = {
            "n": len(rows),
            "frames": len({(r["s"], r["i"]) for r in rows}),
            "objects": len({r["o"] for r in rows}),
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
    print(summary, flush=True)
    retain(Path(os.getenv("NEXT_ROOT", "results/research2")) / "panels.json", summary)


if __name__ == "__main__":
    main()
