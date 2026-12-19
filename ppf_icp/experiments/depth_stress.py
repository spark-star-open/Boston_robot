"""Mechanism study. Run the same four finalists with only selected depth evidence."""

import argparse
import multiprocessing as mp

import numpy as np
from diagnose import save_csv
from progressive import choose, readout
from robustness import paired_bootstrap
from sampling import read, write
from stages import PANELS, RUN, Sample, inputs, measurement

EFFECTS = ("rear", "front", "inside", "outside")


def worker(row):
    name = row["key"] + ".json"
    target = RUN / "depth_terms" / name
    if target.exists():
        return
    f = read(RUN / "finish" / name)
    ids = f["finals"]
    trial = read(RUN / "trace3" / name)
    if not ids:
        write(target, {a: {} for a in EFFECTS})
        return
    sample = Sample(row)
    out = {}
    for a in EFFECTS:
        out[a] = {
            str(i): sample.refine(trial[str(i)]["pose"], 17, f["strength"], effect=a)
            for i in ids
        }
    write(target, out)


def report(panel):
    groups = {a: [] for a in ("E", "F", *EFFECTS)}
    changed = {a: [] for a in groups}
    for r in inputs(panel):
        name = r["key"] + ".json"
        rec = measurement(panel, r)
        f = read(RUN / "finish" / name)
        raw = f | read(RUN / "depth_terms" / name)
        for arm, items in groups.items():
            items.append(choose(rec, f["finals"], arm, raw[arm]))
            for i, item in raw[arm].items():
                changed[arm].append(
                    float(
                        np.max(
                            np.abs(np.array(item["pose"]) - np.array(f["E"][i]["pose"]))
                        )
                    )
                )
    dest = RUN / "stress" / panel
    summary = []
    for arm, g in groups.items():
        summary.append(
            {"arm": arm}
            | readout(g)
            | {
                "severe_n": sum(x["visible"] < 0.5 for x in g),
                "severe_hits": sum(x["hit"] for x in g if x["visible"] < 0.5),
                "changed_candidates": sum(d > 1e-8 for d in changed[arm]),
                "candidates": len(changed[arm]),
            }
        )
    save_csv(dest / "summary.csv", summary)
    save_csv(
        dest / "paired.csv",
        [
            paired_bootstrap(groups[a], groups[b])
            for a, b in [
                ("E", "F"),
                ("E", "rear"),
                ("E", "front"),
                ("rear", "F"),
                ("front", "F"),
                ("E", "inside"),
                ("E", "outside"),
            ]
        ],
    )
    save_csv(dest / "outcomes.csv", [x for g in groups.values() for x in g])
    print(panel, {r["arm"]: r["hits"] for r in summary}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panels", nargs="+", choices=PANELS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for panel in args.panels:
            pool.map(worker, sorted(inputs(panel), key=lambda r: r["o"]), chunksize=4)
            report(panel)
