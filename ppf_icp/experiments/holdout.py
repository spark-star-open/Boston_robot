"""Lock a prospective test of pre-ICP verification on unused images of known scenes."""

import hashlib
import random

from report import read_lock
from sampling import OUT, ROOT, read, write


def choose(used):
    # Use every unused eligible image, then sample one eligible instance uniformly.
    rng = random.Random(261214)
    rows = []
    for scene in range(4, 21):
        folder = ROOT / f"test_primesense/{scene:06}"
        gt = read(folder / "scene_gt.json")
        info = read(folder / "scene_gt_info.json")
        eligible = {}
        for depth in sorted((folder / "depth").glob("*.png")):
            i = int(depth.stem)
            if (scene, i) in used:
                continue
            labels = [
                j for j, entry in enumerate(info[str(i)]) if entry["visib_fract"] >= 0.1
            ]
            if labels:
                eligible[i] = labels
        for i in sorted(eligible):
            j = rng.choice(eligible[i])
            item = info[str(i)][j]
            rows.append(
                {
                    "key": f"{scene:02}_{i:04}_{j:02}",
                    "i": i,
                    "s": scene,
                    "j": j,
                    "o": gt[str(i)][j]["obj_id"],
                    "v": item["visib_fract"],
                    "valid_fraction": item["px_count_valid"]
                    / max(1, item["px_count_all"]),
                }
            )
    assert len({(r["s"], r["i"]) for r in rows}) == len(rows) > 0
    return rows


def retain(path, item):
    if path.exists():
        if read(path) != item:
            raise ValueError(f"Conflicting plan at {path}")
    else:
        write(path, item)


if __name__ == "__main__":
    lock = read_lock(OUT / "primary/locked.json")
    planned = read(OUT / "splits.json")
    confirm = read(OUT / "confirm/splits.json")["test"]
    used = {(r["s"], r["i"]) for r in planned["test"] + confirm + planned["dev"]}
    out = OUT / "holdout"
    rows = choose(used)
    retain(out / "splits.json", {"test": rows})
    lock["frozen_from"] = lock["split_hash"]
    lock["split_hash"] = hashlib.sha256((out / "splits.json").read_bytes()).hexdigest()
    lock["primary_contrast"] = ["robust_votes_5", "robust_score_5"]
    lock["secondary_contrasts"] = [
        ["zbuf_votes_5", "zbuf_score_5"],
        ["robust_votes_20", "robust_score_5"],
        ["zbuf_votes_20", "zbuf_score_5"],
    ]
    retain(out / "primary/locked.json", lock)
    print(
        "Prospective holdout by image",
        len(rows),
        len({r["o"] for r in rows}),
        len({r["s"] for r in rows}),
        lock["split_hash"],
    )
