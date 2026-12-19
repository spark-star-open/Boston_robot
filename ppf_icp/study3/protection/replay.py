"""Offline T-LESS candidate preservation with paired scene bootstrap."""

import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "results/reliability"
PREV = ROOT / "results/research2"
OUT = ROOT / "results/study3/protection"
sys.path.insert(0, str(PREV / "new_source.zip/experiments"))
from diversity import pose_distances

sys.path.pop(0)

PANELS = {"test": 480, "confirm": 400, "holdout": 304, "expand": 4901}
# Number of initial-score, potential and diversity seats. First two are requested.
RULES = {"I1P2D1": (1, 2, 1), "I2P2": (2, 2, 0), "I1P3": (1, 3, 0)}
WEIGHTS = (0.6, 0.2, 0.1, 0.1)


def score(pose):
    return float(np.dot(pose["features"], WEIGHTS))


def select(s0, s3, poses, info):
    """Only observable scores and probe poses enter the selection."""
    ordered = sorted(s0, key=lambda i: (-s0[i], i))[:10]
    potential = {i: s3[i] + (s3[i] - s0[i]) for i in ordered}
    ranked = sorted(ordered, key=lambda i: (-potential[i], i))
    choices = {"C": ordered[:5], "P": ranked[:4]}
    for arm, (initial, promising, diverse) in RULES.items():
        keep = ordered[:initial]
        keep += [i for i in ranked if i not in keep][:promising]
        if diverse and len(ordered) > len(keep):
            # Use the same symmetry-aware model distance as the previous study.
            pool = keep + [i for i in ranked if i not in keep]
            dist = pose_distances([poses[i] for i in pool], info)
            nearest = dist[len(keep) :, : len(keep)].min(axis=1)
            keep.append(pool[len(keep) + int(np.argmax(nearest))])
        choices[arm] = keep
    return choices


def evaluate(candidates, kept, diameter):
    kept = sorted(kept)
    pool = [
        (i, stage, candidates[i]["poses"][kind])
        for stage, kind in (("post", "robust"), ("pre", "pre"))
        for i in kept
    ]
    # Ties go to post first, then to the earlier PPF rank.
    out = {
        "kept": "/".join(str(i + 1) for i in kept),
        "rank": "",
        "stage": "",
        "mssd": "",
        "hit": 0,
        "possible": 0,
    }
    if pool:
        idx, stage, winner = max(pool, key=lambda item: score(item[2]))
        threshold = 0.1 * diameter
        out.update(
            rank=idx + 1,
            stage=stage,
            mssd=winner["error"],
            hit=int(winner["error"] < threshold),
            possible=int(any(x["error"] < threshold for _, _, x in pool)),
        )
    return out


def replay():
    info = json.loads((ROOT / "data/tless/models_cad/models_info.json").read_text())
    seen = set()
    with (
        ZipFile(OLD / "measurements.zip") as base,
        ZipFile(PREV / "evidence.zip") as new,
    ):
        for panel, expected in PANELS.items():
            references = {}
            with (PREV / "progress" / panel / "outcomes.csv").open() as file:
                for row in csv.DictReader(file):
                    if row["arm"] in ("C", "P"):
                        refs = references.setdefault(row["key"], {})
                        assert row["arm"] not in refs
                        refs[row["arm"]] = row
            assert len(references) == expected and not (references.keys() & seen)
            seen.update(references)
            prefix = {"expand": "cache/expand/", "test": ""}.get(panel, panel + "/")
            archive = new if panel == "expand" else base
            for key, refs in references.items():
                path = f"{prefix}measure/mesh75-s2r5vox/visible/{key}.json"
                rec = json.loads(archive.read(path))
                probe = json.loads(new.read(f"run/trace3/{key}.json"))
                obj = rec["row"]
                assert obj["key"] == key and obj["s"] == int(refs["P"]["scene"])
                candidates = rec["candidates"]
                s0 = {i: score(c["poses"]["pre"]) for i, c in enumerate(candidates)}
                s3 = {int(i): score(p) for i, p in probe.items()}
                poses = {int(i): p["pose"] for i, p in probe.items()}
                choices = select(s0, s3, poses, info[str(obj["o"])])
                case = {}
                for arm, kept in choices.items():
                    assert (
                        len(kept)
                        == len(set(kept))
                        == min(len(s0), 5 if arm == "C" else 4)
                    )
                    result = evaluate(candidates, kept, rec["diameter"])
                    if arm in refs:
                        for field, value in result.items():
                            assert str(value) == refs[arm][field], (
                                key,
                                arm,
                                field,
                                value,
                                refs[arm][field],
                            )
                    case[arm] = dict(
                        key=key,
                        panel=panel,
                        scene=obj["s"],
                        object=obj["o"],
                        visible=obj["v"],
                        arm=arm,
                        **result,
                    )
                yield case
            print(f"{panel} {expected} C/P matched", flush=True)


def contrast(c, p, new):
    return {
        "gained": int((new & ~p).sum()),
        "lost": int((p & ~new).sum()),
        "rescued_63": int((new & c & ~p).sum()),
        "sacrificed_164": int((~new & p & ~c).sum()),
        "gained_both_miss": int((new & ~c & ~p).sum()),
        "lost_both_hit": int((~new & c & p).sum()),
    }


def summarize(cases):
    scenes = np.array([case["P"]["scene"] for case in cases])
    groups, idx = np.unique(scenes, return_inverse=True)
    assert list(groups) == list(range(4, 21))
    # One vector of draws shared by all arms. Keep original instance weighting.
    draws = np.random.default_rng(20261219).integers(
        len(groups), size=(10000, len(groups))
    )
    sizes = np.bincount(idx)[draws].sum(axis=1)
    hits = {arm: np.array([bool(row[arm]["hit"]) for row in cases]) for arm in cases[0]}
    c, p = hits["C"], hits["P"]
    assert (c.sum(), p.sum(), (c & ~p).sum(), (p & ~c).sum()) == (3697, 3798, 63, 164)
    for arm, success in hits.items():
        diff = success.astype(int) - p.astype(int)
        by_scene = np.bincount(idx, weights=diff)
        boot = 100 * by_scene[draws].sum(axis=1) / sizes
        lo, hi = np.quantile(boot, [0.025, 0.975])
        yield dict(
            arm=arm,
            n=len(cases),
            hits=success.sum(),
            recall=success.mean(),
            possible=sum(row[arm]["possible"] for row in cases),
            **contrast(c, p, success),
            net=diff.sum(),
            delta_pp=100 * diff.mean(),
            low_pp=lo,
            high_pp=hi,
            changed_set=sum(case[arm]["kept"] != case["P"]["kept"] for case in cases),
        )


def save(name, rows):
    rows = list(rows)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cases = list(replay())
    summary = list(summarize(cases))
    save("summary.csv", summary)
    save("outcomes.csv", (row for case in cases for row in case.values()))
    print((OUT / "summary.csv").read_text())
