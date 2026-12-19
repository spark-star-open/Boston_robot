"""Test the sensitivity to the CAD sample, retaining the frozen scoring rule."""

import argparse
import multiprocessing as mp

from diagnose import save_csv
from report import read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, read
from stress import job


def comparison(rows, seeds):
    arms = {}
    for seed in seeds:
        folder = OUT / "stress" if seed == 261211 else OUT / "repeat" / str(seed)
        for r in rows:
            for decision in read(folder / "clean" / (r["key"] + ".json")):
                assert decision["key"] == r["key"]
                arm = str(seed) + "_" + decision["arm"].split("_")[-1]
                arms.setdefault(arm, []).append(decision | {"arm": arm})
    output = OUT / "repeat_results"
    save_csv(output / "summary.csv", [summarize(g) for g in arms.values()])
    save_csv(output / "decisions.csv", [r for g in arms.values() for r in g])
    save_csv(
        output / "contrasts.csv",
        [
            paired_bootstrap(arms[f"{a}_{na}"], arms[f"{b}_{nb}"])
            for a, b, na, nb in [(s, s, 5, 20) for s in seeds]
            + [(seeds[0], s, k, k) for s in seeds[1:] for k in (5, 20)]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[261212, 261213])
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    lock = read_lock(OUT / "primary/locked.json")
    assert lock["config"] == "mesh75-s2r5vox" and lock["mode"] == "robust"
    rows = read(OUT / "splits.json")["test"]
    groups = {}
    for r in rows:
        groups.setdefault(r["o"], []).append(r)
    seeds = list(dict.fromkeys([261211, *args.seeds]))
    if not args.report_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            if not all(
                pool.imap_unordered(
                    job,
                    [
                        (o, g, lock["weights"], ("clean",), seed)
                        for seed in seeds
                        for o, g in groups.items()
                    ],
                )
            ):
                raise SystemExit("Reached deadline")
    comparison(rows, seeds)
