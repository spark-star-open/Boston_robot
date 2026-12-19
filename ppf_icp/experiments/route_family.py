"""Exploratory PPF density crossover on the original test images only."""

import argparse
import multiprocessing as mp

from density import merge
from diagnose import save_csv
from panel_audit import table
from progressive import choose, readout
from report import load_measure
from robustness import paired_bootstrap
from sampling import read, write
from stages import RUN, Sample, inputs, measurement, prune, score

DEST = RUN / "route"


def trace(row):
    path = RUN / "fine3" / (row["key"] + ".json")
    if path.exists():
        return
    cs = load_measure(row, "mesh50-s2r5vox", "visible", 20)["candidates"]
    if not cs:
        write(path, [])
        return
    sample = Sample(row)
    write(path, [sample.refine(c["poses"]["pre"]["pose"], 3, mode="zbuf") for c in cs])


def evaluate():
    cfg = read(RUN / "progress/lock.json")
    threshold = read(RUN / "adaptive/locked.json")["dev"]["threshold"]
    base = {
        r["key"]: r
        for r in table(RUN / "progress/test/outcomes.csv")
        if r["arm"] == "C"
    }
    controls = {
        r["key"]: r for r in table(RUN / "cascade/test/outcomes.csv") if r["arm"] == "H"
    }
    groups = {}
    for row in inputs("test"):
        key = row["key"]
        name = key + ".json"
        a = measurement("test", row)
        b = load_measure(row, "mesh50-s2r5vox", "visible", 20)
        ta = read(RUN / "ztrace" / name)["steps3"]
        tb = read(RUN / "fine3" / name)
        need = (
            max((score(x["poses"]["pre"]) for x in a["candidates"]), default=0.0)
            < threshold
        )
        for label, recs, trial, full in [
            ("H", [a], ta, False),
            ("dense", [b], tb, False),
            ("union", [a, b], ta + tb, False),
            ("routed", [a, b] if need else [a], ta + tb if need else ta, False),
            ("all40", [a, b], ta + tb, True),
        ]:
            sample = merge(recs, 20 * len(recs))
            assert len(sample["candidates"]) == len(trial)
            ids = (
                list(range(len(trial)))
                if full
                else prune(
                    sample,
                    {str(i): p for i, p in enumerate(trial)},
                    cfg["diversity"],
                    cfg["beta"],
                )
            )
            d = choose(sample, ids, label, mode="zbuf")
            if label == "H":
                assert (
                    d["hit"] == int(controls[key]["hit"])
                    and d["kept"] == controls[key]["kept"]
                )
            groups.setdefault(label, []).append(
                d
                | {
                    "fine": int(
                        label in ("union", "dense", "all40")
                        or label == "routed"
                        and need
                    ),
                    "category": base[key]["category"],
                    "match_s": sample["match"],
                }
            )
    summary = []
    for arm, g in groups.items():
        for subset, rows in [
            ("all", g),
            ("severe", [x for x in g if x["visible"] < 0.5]),
            ("impossible20", [x for x in g if x["category"] == "impossible20"]),
        ]:
            summary.append(
                {"arm": arm, "subset": subset}
                | readout(rows)
                | {
                    "fine": sum(x["fine"] for x in rows),
                    "mean_match_s": sum(x["match_s"] for x in rows) / len(rows),
                }
            )
    save_csv(DEST / "summary.csv", summary)
    save_csv(
        DEST / "paired.csv",
        [paired_bootstrap(groups["H"], rows) for a, rows in groups.items() if a != "H"],
    )
    save_csv(DEST / "outcomes.csv", [r for g in groups.values() for r in g])
    print({r["arm"]: r["hits"] for r in summary if r["subset"] == "all"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(trace, sorted(inputs("test"), key=lambda r: r["o"]), chunksize=4)
    evaluate()
