"""Secondary PPF density experiments. No changes to the primary configuration."""

import argparse
import csv
from itertools import chain

import numpy as np
from diagnose import save_csv
from report import decision, load_measure, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, read


def common_dev(rows):
    """Compare raw CAD on identical inputs when the slowest step is censored."""
    arms = {f"{model}-s{s}r5raw": {} for model in [75, 50, 25] for s in [1, 2, 4]}
    for item in rows:
        if item["config"] in arms:
            subset = arms[item["config"]]
            assert item["key"] not in subset
            subset[item["key"]] = item
    common = sorted(set.intersection(*(set(g) for g in arms.values())))
    if not common:
        raise ValueError("Empty matched development set")
    result = []
    for cfg, recs in arms.items():
        matched = [recs[key] for key in common]
        result.append(
            {
                "config": cfg,
                "n": len(matched),
                "objects": "/".join(map(str, sorted({int(r["obj"]) for r in matched}))),
                **{
                    f"hit{k}": sum(int(r[f"hit{k}"]) for r in matched)
                    for k in [1, 5, 10, 20]
                },
                "median_match_s": np.median([float(r["match_s"]) for r in matched]),
                "median_train_s": np.median([float(r["training_s"]) for r in matched]),
            }
        )
    return result


def merge(records, k):
    """Combine equal quotas from PPF settings using the very same observation."""
    first = records[0]
    if k % len(records):
        raise ValueError("Quota must be divisible by number of models")
    if not all(
        r["row"] == first["row"]
        and r["diameter"] == first["diameter"]
        and r["n"] == first["n"]
        and r["config"].split("-")[-1] == first["config"].split("-")[-1]
        for r in records
    ):
        raise ValueError("Different observations")
    quotas = [r["candidates"][: k // len(records)] for r in records]
    merged = first | {"candidates": list(chain.from_iterable(quotas))}
    for key in ["match", "init", "verify_init"]:
        merged[key] = sum(r.get(key, 0) for r in records)
    return merged


def compare(strides):
    rows = read(OUT / "splits.json")["test"]
    w = read_lock(OUT / "primary/locked.json")["weights"]
    out = OUT / "density"
    with (OUT / "dev_candidates.csv").open() as f:
        save_csv(out / "matched_dev.csv", common_dev(csv.DictReader(f)))
    arms = {}
    for r in rows:
        for stride in strides:
            a, b = [
                load_measure(r, f"mesh{step}-s{stride}r5vox", "visible", 20)
                for step in [75, 50]
            ]
            for setting, records in [("75", [a]), ("50", [b]), ("mixed", [a, b])]:
                for k in [10, 20] if len(records) > 1 else [5, 10, 20]:
                    sample = merge(records, k)
                    for m in ["robust", "zbuf"]:
                        label = f"{setting}_s{stride}_{m}_{k}"
                        x = decision(sample, [m, "pre"], "joint", w, label, k)
                        arms.setdefault(label, []).append(x)
    save_csv(out / "summary.csv", [summarize(g) for g in arms.values()])
    save_csv(out / "predictions.csv", [r for g in arms.values() for r in g])
    pairs = []
    for name, group in arms.items():
        setting, stride, m, k = name.split("_")
        if setting != "75":
            pairs.append(paired_bootstrap(arms[f"75_{stride}_{m}_{k}"], group))
        if stride == "s1" and 2 in strides:
            pairs.append(paired_bootstrap(arms[f"{setting}_s2_{m}_{k}"], group))
    save_csv(out / "contrasts.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strides", nargs="+", type=int, choices=[1, 2], default=[2, 1]
    )
    compare(list(dict.fromkeys(parser.parse_args().strides)))
