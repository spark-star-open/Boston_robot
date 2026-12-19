"""Check keys, reference boundaries, threshold and decision parity. Pool unique targets once."""

import csv
from collections import Counter
from hashlib import sha256

import numpy as np
from diagnose import save_csv
from expand import eligible
from robustness import paired_bootstrap
from sampling import OUT, read, write
from stages import PANELS, RUN, inputs

DEST = RUN / "audit"
ARMS = ("B", "C", "D", "P", "E", "F", "G", "O", "Z", "ZD", "H", "I", "Z20", "S10", "W")


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_panel(panel):
    expected = {r["key"]: r for r in inputs(panel)}
    by = {a: {} for a in ARMS}
    for family in ("progress", "cascade"):
        root = RUN / family / panel
        summaries = {
            r["arm"]: r
            for r in table(root / "summary.csv")
            if r.get("subset", "all") == "all"
        }
        assert float(table(root / "continuation.csv")[0]["max_delta"]) <= 1e-8
        seen = Counter()
        for row in table(root / "outcomes.csv"):
            k = row["key"]
            arm = row["arm"]
            assert arm in ARMS
            origin = expected[k]
            assert (
                int(row["scene"]) == origin["s"] and int(row["object"]) == origin["o"]
            )
            assert float(row["visible"]) == origin["v"]
            for field in ("mssd", "oracle"):
                value = row[field]
                assert not value or (np.isfinite(float(value)) and float(value) >= 0.0)
                hit = bool(value) and float(value) < 0.1 * float(row["diameter"])
                assert hit == bool(int(row["hit" if field == "mssd" else "possible"]))
            kept = row["kept"].split("/") if row["kept"] else []
            assert len(kept) == len(set(kept)) == int(row["top"])
            assert not kept or row["rank"] in kept
            assert int(row["hit"]) <= int(row["possible"])
            if k in by[arm]:
                prev = by[arm][k]
                assert all(
                    prev[f] == row[f]
                    for f in ("hit", "possible", "rank", "stage", "kept", "mssd")
                )
            else:
                by[arm][k] = row
            seen[arm] += 1
        for arm, ref in summaries.items():
            assert seen[arm] == len(expected) == int(ref["n"])
            assert sum(int(r["hit"]) for r in by[arm].values()) == int(ref["hits"])
    assert all(set(a) == set(expected) for a in by.values())
    for r in table(RUN / "adaptive" / panel / "decisions.csv"):
        name = {"robust_score_5": "C", "zbuf_score_5": "Z", "robust_votes_5": "B"}.get(
            r["arm"]
        )
        if name:
            base = by[name][r["key"]]
            assert all(r[f] == base[f] for f in ("hit", "mssd", "rank"))
    return by


def sensitivity(groups):
    """Threshold, leave-one-scene-out, and within-solver failure attribution."""
    keys = sorted(groups["C"])
    curves = []
    misses = []
    intervals = []
    for arm, by in groups.items():
        for ratio in (0.05, 0.075, 0.1, 0.125, 0.15, 0.2):
            hits = sum(
                bool(r["mssd"]) and float(r["mssd"]) < ratio * float(r["diameter"])
                for r in by.values()
            )
            curves.append(
                {
                    "arm": arm,
                    "threshold_d": ratio,
                    "hits": hits,
                    "n": len(keys),
                    "recall": hits / len(keys),
                }
            )
        if arm not in ("C", "D", "E", "P", "Z", "ZD", "H", "W"):
            continue
        reference = "G" if arm in ("C", "D", "E", "P") else "Z20"
        for band, lo, hi in (
            ("all", 0.1, 1.01),
            ("severe", 0.1, 0.5),
            ("medium", 0.5, 0.85),
            ("high", 0.85, 1.01),
        ):
            counts = Counter()
            for key in keys:
                item, full = by[key], groups[reference][key]
                if not lo <= float(item["visible"]) < hi:
                    continue
                assert int(item["possible"]) <= int(full["possible"])
                if item["hit"] == "1":
                    reason = "hit"
                elif not int(full["top"]):
                    reason = "empty"
                elif full["possible"] == "0":
                    reason = "unavailable"
                elif item["possible"] == "0":
                    reason = "pruned"
                else:
                    reason = "misranked"
                counts[reason] += 1
            misses.append(
                {
                    "arm": arm,
                    "reference": reference,
                    "group": band,
                    "n": sum(counts.values()),
                    **{
                        k: counts[k]
                        for k in ("hit", "empty", "unavailable", "pruned", "misranked")
                    },
                }
            )
    scene = np.array([int(groups["C"][k]["scene"]) for k in keys])
    for a, b in (
        ("C", "E"),
        ("C", "F"),
        ("D", "E"),
        ("E", "F"),
        ("Z", "H"),
        ("H", "I"),
        ("Z", "I"),
        ("Z", "F"),
    ):
        diff = np.array(
            [int(groups[b][k]["hit"]) - int(groups[a][k]["hit"]) for k in keys]
        )
        for s in np.unique(scene):
            valid = scene != s
            intervals.append(
                {
                    "before": a,
                    "after": b,
                    "excluded_scene": s,
                    "n": int(valid.sum()),
                    "net": int(diff[valid].sum()),
                    "delta_pp": 100 * float(diff[valid].mean()),
                }
            )
    save_csv(DEST / "thresholds.csv", curves)
    save_csv(DEST / "causes.csv", misses)
    save_csv(DEST / "leave_one_scene_out.csv", intervals)


def pool(groups):
    keys = sorted(groups["C"])
    overall = []
    details = []
    pair = []
    for arm in ARMS:
        rows = [groups[arm][k] for k in keys]
        for field in ("scene", "object"):
            for v in sorted({r[field] for r in rows}, key=int):
                subset = [r for r in rows if r[field] == v]
                hits = sum(int(r["hit"]) for r in subset)
                details.append(
                    {
                        "arm": arm,
                        "unit": field,
                        "value": v,
                        "n": len(subset),
                        "hits": hits,
                        "recall": hits / len(subset),
                    }
                )

        def macro(f, arm=arm):
            return np.mean(
                [r["recall"] for r in details if r["arm"] == arm and r["unit"] == f]
            )

        severe = [r for r in rows if float(r["visible"]) < 0.5]
        hits = sum(int(r["hit"]) for r in rows)
        overall.append(
            {
                "arm": arm,
                "n": len(rows),
                "hits": hits,
                "recall": hits / len(rows),
                "macro_scene": macro("scene"),
                "macro_object": macro("object"),
                "severe_hits": sum(int(r["hit"]) for r in severe),
                "severe_n": len(severe),
            }
        )
    for a, b in (
        ("B", "C"),
        ("C", "D"),
        ("C", "P"),
        ("C", "E"),
        ("D", "E"),
        ("E", "F"),
        ("C", "F"),
        ("C", "O"),
        ("C", "Z"),
        ("Z", "ZD"),
        ("Z", "H"),
        ("Z", "I"),
        ("H", "I"),
        ("F", "I"),
        ("G", "F"),
        ("Z20", "I"),
        ("Z", "F"),
    ):
        x = [groups[a][k] for k in keys]
        y = [groups[b][k] for k in keys]
        pair.append(
            paired_bootstrap(x, y)
            | {
                "gained": sum(r["hit"] < s["hit"] for r, s in zip(x, y)),
                "lost": sum(r["hit"] > s["hit"] for r, s in zip(x, y)),
            }
        )
    save_csv(DEST / "all_summary.csv", overall)
    save_csv(DEST / "all_breakdown.csv", details)
    save_csv(DEST / "all_paired.csv", pair)


def main():
    frames = lambda name: {(r["s"], r["i"]) for r in inputs(name)}
    old = set().union(*(frames(p) for p in ("dev", "test", "confirm", "holdout")))
    assert not old & frames("fresh")
    assert frames("expand") <= old
    totals = Counter(r["key"] for p in PANELS for r in inputs(p))
    assert max(totals.values()) == 1
    for p in ("fresh", "expand"):
        assert (
            read(RUN / "panels.json")[p]["sha256"]
            == sha256((OUT / p / "splits.json").read_bytes()).hexdigest()
        )
    split = {}
    groups = {a: {} for a in ARMS}
    for p in PANELS:
        data = check_panel(p)
        split[p] = {
            "instances": len(data["C"]),
            "frames": len(frames(p)),
            "scenes": len({r["s"] for r in inputs(p)}),
        }
        if p not in ("dev", "fresh"):
            for arm, g in data.items():
                groups[arm].update(g)
    assert {r["key"] for r in eligible() if r["s"] >= 4} == set(groups["C"])
    for method in ("learn", "transfer"):
        used = set()
        for panel in ("train", "validation", "test"):
            scenes = {r["scene"] for r in table(RUN / method / panel / "split.csv")}
            assert not scenes & used
            used.update(scenes)
        assert used == set(map(str, range(4, 21)))
    pool(groups)
    sensitivity(groups)
    write(
        DEST / "verified.json",
        {
            "panels": split,
            "instances": len(totals),
            "arms": list(ARMS),
            "pooled": len(groups["C"]),
            "all_eligible_in_4_to_20": True,
        },
    )
    print(split, flush=True)


if __name__ == "__main__":
    main()
