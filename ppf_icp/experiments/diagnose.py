"""PPF recall, diversity, training cost and development-only selection."""

import argparse
import csv

import numpy as np
from evaluate import coarse, data, proper_pose
from sampling import OUT, frame, read, write
from scipy.spatial.distance import pdist


def diagnose(row, config):
    file = coarse(row, config)
    if not file.exists():
        return None
    record = read(file)
    assert record["row"] == row
    _, metric, d, *_ = data(row["o"])
    truth = frame(row)[-1]
    poses = [proper_pose(p) for _, p in record["poses"]]
    errors = [metric(p, truth) for p in poses]
    fixes = sum(
        np.linalg.norm(p - q) > 1e-5 for (_, p), q in zip(record["poses"], poses)
    )
    info = {
        "key": row["key"],
        "obj": row["o"],
        "config": config,
        "diameter": d,
        "points": record["n"],
        "count": len(poses),
        "fixes": int(fixes),
        "training_s": record["train"],
        "match_s": record["match"],
    }
    for k in [1, 5, 10, 20]:
        subset = poses[:k]
        best = min(errors[:k], default=None)
        info[f"best{k}"] = best
        info[f"hit{k}"] = int(best is not None and best < 0.1 * d)
        if k > 1:
            info[f"spread{k}"] = (
                float(np.median(pdist([p[:3, 3] for p in subset])))
                if len(subset) > 1
                else None
            )
    return info


def save_csv(file, rows):
    if not rows:
        return
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(config, rows):
    def med(k):
        values = [r[k] for r in rows if r[k] is not None]
        return round(float(np.median(values)), 5) if values else None

    errors = [
        1 if r["best5"] is None else min(1, r["best5"] / r["diameter"]) for r in rows
    ]
    return dict(
        config=config,
        n=len(rows),
        missing=sum(not r["count"] for r in rows),
        objects=len({r["obj"] for r in rows}),
        **{k: sum(r[k] for r in rows) for k in ("hit1", "hit5", "hit10", "hit20")},
        capped_norm5=round(float(np.mean(errors)), 6),
        **{
            k: med(k)
            for k in (
                "best1",
                "best5",
                "best10",
                "best20",
                "spread5",
                "spread10",
                "spread20",
                "points",
                "match_s",
                "training_s",
            )
        },
        corrected=sum(r["fixes"] for r in rows),
        poses=sum(r["count"] for r in rows),
    )


def choice(summary):
    # Primary criterion: recall@5, then normalized capped regret to zero,
    # then match time. Only fully covered development configurations count.
    eligible = [item for item in summary if item["n"] == 100]
    return min(eligible, key=lambda r: (-r["hit5"], r["capped_norm5"], r["match_s"]))


def run(split, configs=None):
    rows = read(OUT / "splits.json")[split]
    if configs is None:
        configs = sorted(
            {
                folder.parent.name.split("_")[1][1:] + "-" + folder.name
                for folder in (OUT / "ppf").glob("o*_m*_r*/*")
                if folder.is_dir()
            }
        )
    groups = {cfg: [] for cfg in configs}
    for r in rows:
        for c in configs:
            file = OUT / "quality" / c / (r["key"] + ".json")
            if file.exists():
                result = read(file)
            else:
                result = diagnose(r, c)
                if not result:
                    continue
                write(file, result)
            groups[c].append(result)
    summary = [summarize(c, rr) for c, rr in groups.items() if rr]
    save_csv(OUT / f"{split}_quality.csv", summary)
    save_csv(OUT / f"{split}_candidates.csv", [x for rr in groups.values() for x in rr])
    print(split, "configs:", len(summary))
    if split == "dev" and any(r["n"] == 100 for r in summary):
        print("Leading fully processed configuration:", choice(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["debug", "dev", "test"], default="dev")
    parser.add_argument("--configs", nargs="+")
    args = parser.parse_args()
    run(args.split, args.configs)
