"""Exploratory solver swap and trial-width controls. No further grid tuning."""

import argparse
import multiprocessing as mp

import numpy as np
from diagnose import save_csv
from progressive import choose, readout
from robustness import paired_bootstrap
from sampling import read, write
from stages import (
    PANELS,
    RUN,
    Sample,
    finalists,
    first_stage,
    inputs,
    measurement,
    score,
)

DEST = RUN / "cascade"


def trial(job):
    panel, row, settings = job
    path = RUN / "ztrace" / (row["key"] + ".json")
    if path.exists():
        return
    rec = measurement(panel, row)
    cs = rec["candidates"]
    sample = Sample(row) if cs else None
    pre = [c["poses"]["pre"] for c in cs]
    if sample is None:
        write(
            path,
            {
                "settings": settings,
                "steps3": [],
                "ids": [],
                "wide": [],
                "H": {},
                "I": {},
            },
        )
        return
    trials = [sample.refine(p["pose"], 3, mode="zbuf") for p in pre]

    def pick(ids, k):
        return finalists(
            {i: score(pre[i]) for i in ids},
            {i: score(trials[i]) for i in ids},
            settings["beta"],
            k,
        )

    ids = pick(first_stage(rec, 10, settings["diversity"]), 4)
    wide = pick(range(len(cs)), 2)

    def after(ids, strength):
        return {
            str(i): sample.refine(trials[i]["pose"], 17, strength, "zbuf") for i in ids
        }

    write(
        path,
        {
            "settings": settings,
            "steps3": trials,
            "ids": ids,
            "wide": wide,
            "H": after(ids, 0),
            "I": after(ids, settings["strength"]),
        },
    )


def evaluate(panel, settings):
    groups = {}
    deltas = []
    for row in inputs(panel):
        rec = measurement(panel, row)
        name = row["key"] + ".json"
        z = read(RUN / "ztrace" / name)
        f = read(RUN / "finish" / name)
        if z["settings"] != settings:
            raise ValueError("Parameter drift")
        ids = z["ids"]
        for i in ids:
            cached = rec["candidates"][i]["poses"]["zbuf"]["pose"]
            deltas.append(
                float(
                    np.max(np.abs(np.array(cached) - np.array(z["H"][str(i)]["pose"])))
                )
            )

        def fixed(k, strength, arm, rec=rec):
            return choose(rec, first_stage(rec, k, strength), arm, mode="zbuf")

        for d in [
            fixed(5, 0, "Z"),
            fixed(5, settings["diversity"], "ZD"),
            fixed(20, 0, "Z20"),
            choose(rec, ids, "H", z["H"]),
            choose(rec, ids, "I", z["I"]),
            choose(rec, z["wide"], "W", mode="zbuf"),
            choose(rec, f["finals"], "F", f["F"]),
        ]:
            groups.setdefault(d["arm"], []).append(d)
    if max(deltas, default=0.0) > 1e-8:
        raise ValueError("Unexpected continuation mismatch")
    summary = []
    for k, rows in groups.items():
        row = {"arm": k, "cap": {"Z": 100, "ZD": 100, "Z20": 400, "W": 94}.get(k, 98)}
        summary.append(
            row
            | readout(rows)
            | {
                "severe_hits": sum(x["hit"] for x in rows if x["visible"] < 0.5),
                "severe_n": sum(x["visible"] < 0.5 for x in rows),
            }
        )
    dest = DEST / panel
    save_csv(dest / "summary.csv", summary)
    save_csv(dest / "outcomes.csv", [x for g in groups.values() for x in g])
    save_csv(
        dest / "paired.csv",
        [
            paired_bootstrap(groups[a], groups[b])
            for a, b in [
                ("Z", "H"),
                ("Z", "I"),
                ("Z", "W"),
                ("Z", "ZD"),
                ("H", "I"),
                ("F", "I"),
                ("Z20", "H"),
            ]
        ],
    )
    save_csv(
        dest / "continuation.csv",
        [{"n": len(deltas), "max_delta": max(deltas, default=0.0)}],
    )
    print(
        panel,
        {r["arm"]: r["hits"] for r in summary},
        max(deltas, default=0.0),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panels", nargs="+", choices=PANELS)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    settings = read(RUN / "progress/lock.json")
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for panel in a.panels:
            jobs = [
                (panel, r, settings)
                for r in sorted(inputs(panel), key=lambda x: x["o"])
            ]
            pool.map(trial, jobs, chunksize=6)
            evaluate(panel, settings)
