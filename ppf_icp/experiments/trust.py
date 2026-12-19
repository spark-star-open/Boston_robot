"""Does the verification delta identify an ICP degradation? No new fitting."""

import argparse
from time import perf_counter

import numpy as np
from diagnose import save_csv
from evaluate import MODES, OLD, data
from report import decision, load_measure, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, frame, points, read, write

from ppf_icp.verification import Verifier


def enrich(r, config):
    dest = OUT / "traces" / config / (r["key"] + ".json")
    if dest.exists():
        return read(dest)
    record = load_measure(r, config, "native")
    depth, mask, K, _ = frame(r)
    _, _, d, dense, _ = data(r["o"])
    scene = points(depth, mask, K, config.split("-")[1])
    t = perf_counter()
    verify = Verifier(dense, scene, depth, mask, K, d)
    record["verify_init"] = perf_counter() - t
    for c in record["candidates"]:
        for info in c["poses"].values():
            t = perf_counter()
            info["features"] = verify.features(info["pose"])
            info["score_seconds"] = perf_counter() - t
    write(dest, record)
    return record


def classify(group, records, mode, w):
    delta = []
    for rec in records:
        for item in rec["candidates"][:5]:
            pre = item["poses"]["pre"]
            post = item["poses"][mode]
            delta.append(
                (
                    pre["error"],
                    post["error"],
                    np.dot(w, pre["features"]) > np.dot(w, post["features"]),
                    0.1 * rec["diameter"],
                )
            )
    a, b, back, limit = (np.asarray(col, dtype=float) for col in zip(*delta))
    back = back.astype(bool)
    worse = b - a > 1e-6
    better = a - b > 1e-6
    changed = worse | better
    return {
        "method": group,
        "candidate_count": len(a),
        "degraded": int(sum(worse)),
        "better": int(sum(better)),
        "unchanged": int(sum(~changed)),
        "rollback": int(sum(back)),
        "correct_rejections": int(sum(back & worse)),
        "false_rejections": int(sum(back & better)),
        "rescued_hits": int(sum(back & (a < limit) & (b >= limit))),
        "lost_hits": int(sum(back & (a >= limit) & (b < limit))),
        "precision": np.mean(worse[back]) if back.any() else None,
        "sensitivity": np.mean(back[worse]) if worse.any() else None,
        "accuracy_non_tied": np.mean((back == worse)[changed])
        if changed.any()
        else None,
        "median_delta_mm": np.median(b - a),
    }


def run(split):
    lock = read_lock(OUT / "primary/locked.json")
    w, cfg = lock["weights"], lock["config"]
    rows = read(OUT / "splits.json")[split]
    out = OUT / "trust" / split
    analyses = []
    final = {}
    contrasts = []
    for label, config, kind in [
        ("original", OLD, "native"),
        ("resampled", cfg, "native"),
        ("controlled", cfg, "visible"),
    ]:
        records = [
            enrich(r, config)
            if kind == "native"
            else load_measure(r, config, "visible", 20)
            for r in rows
        ]
        for mode in ["native"] if kind == "native" else MODES:
            analyses.append(classify(label + "_" + mode, records, mode, w))
            for k in [5] if kind == "native" else [5, 20]:
                for suffix, modes in [("post", [mode]), ("both", [mode, "pre"])]:
                    key = f"{label}_{mode}_{k}_{suffix}"
                    final[key] = [
                        decision(
                            rec | {"candidates": rec["candidates"][:k]},
                            modes,
                            "joint",
                            w,
                            key,
                            k,
                        )
                        for rec in records
                    ]
                contrasts.append(paired_bootstrap(final[key[:-4] + "post"], final[key]))
    for a, b in [("full", "normal"), ("normal", "zbuf"), ("zbuf", "robust")]:
        for k in [5, 20]:
            contrasts.append(
                paired_bootstrap(
                    final[f"controlled_{a}_{k}_both"], final[f"controlled_{b}_{k}_both"]
                )
            )
    save_csv(out / "classification.csv", analyses)
    save_csv(out / "summary.csv", [summarize(rr) for rr in final.values()])
    save_csv(out / "predictions.csv", [r for rr in final.values() for r in rr])
    save_csv(out / "contrasts.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    run(parser.parse_args().split)
