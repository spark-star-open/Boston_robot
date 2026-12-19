"""Lock an additional 5-scene confirmation panel without re-fitting weights."""

import hashlib
import random
from collections import Counter

from report import read_lock
from sampling import OUT, ROOT, read, write


def panel():
    rng = random.Random(261212)
    rows = []
    for s in range(16, 21):
        folder = ROOT / f"test_primesense/{s:06}"
        gt, info = (read(folder / f"scene_gt{suffix}.json") for suffix in ("", "_info"))
        pool = []
        for file in sorted((folder / "depth").glob("*.png")):
            i = int(file.stem)
            for j, obj in enumerate(gt[str(i)]):
                item = info[str(i)][j]
                if item["visib_fract"] >= 0.1:
                    pool.append(
                        {
                            "key": f"{s:02}_{i:04}_{j:02}",
                            "s": s,
                            "i": i,
                            "j": j,
                            "o": obj["obj_id"],
                            "v": item["visib_fract"],
                            "valid_fraction": item["px_count_valid"]
                            / max(1, item["px_count_all"]),
                        }
                    )
        rows.extend(rng.sample(pool, 80))
    return rows


if __name__ == "__main__":
    old = read(OUT / "splits.json")
    lock = read_lock(OUT / "primary/locked.json")
    rows = panel()
    assert not {x["s"] for x in rows} & {x["s"] for r in old.values() for x in r}
    target = OUT / "confirm"
    splits = old | {"test": rows}
    if (target / "splits.json").exists():
        assert read(target / "splits.json") == splits
    else:
        write(target / "splits.json", splits)
    lock["frozen_from"] = lock["split_hash"]
    lock["split_hash"] = hashlib.sha256(
        (target / "splits.json").read_bytes()
    ).hexdigest()
    if (target / "primary/locked.json").exists():
        assert read(target / "primary/locked.json") == lock
    else:
        write(target / "primary/locked.json", lock)
    print(Counter(r["o"] for r in rows))
