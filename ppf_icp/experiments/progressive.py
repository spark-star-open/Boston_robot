"""Lock a progressive policy on development instances, then evaluate paired arms."""

import argparse
import hashlib

import numpy as np
from diagnose import save_csv
from holdout import retain
from report import decision
from robustness import paired_bootstrap
from sampling import OUT, read
from stages import PANELS, RUN, WEIGHTS, first_stage, inputs, measurement, prune

DEST = RUN / "progress"
BETAS = (0.0, 0.1, 0.25, 0.5, 1.0)
OCC = (0.5, 1.0)
ARMS = {
    "B": 100,
    "C": 100,
    "D": 100,
    "P": 98,
    "E": 98,
    "F": 98,
    "O": 100,
    "G": 400,
    "Z": 100,
    "Z20": 400,
    "S10": 200,
}


def choose(rec, ids, arm, refined=None, mode="robust"):
    chosen = sorted(ids)
    cs = rec["candidates"]
    if len(set(chosen)) != len(chosen) or any(i < 0 or i >= len(cs) for i in chosen):
        raise ValueError("Invalid candidate set")
    pool = []
    for i in chosen:
        p = cs[i]["poses"]
        final = p[mode] if refined is None else refined[str(i)]
        pool.append({"poses": {"post": final, "pre": p["pre"]}})
    result = decision(
        rec | {"candidates": pool}, ["post", "pre"], "joint", WEIGHTS, arm, len(chosen)
    )
    if result["rank"] is not None:
        result["rank"] = chosen[result["rank"] - 1] + 1
    # Component timers do not represent end-to-end latency. See live trial.
    result.pop("seconds")
    return result | {"kept": "/".join(str(i + 1) for i in chosen)}


def readout(rows):
    return {
        "n": len(rows),
        "hits": sum(x["hit"] for x in rows),
        "recall": float(np.mean([x["hit"] for x in rows])),
        "oracle_hits": sum(x["possible"] for x in rows),
        "capped_loss": float(np.mean([x["loss"] for x in rows])),
    }


def tune(phase):
    strength = read(RUN / "diversity/lock.json")["strength"]
    beta = 0.0 if phase == "beta" else read(DEST / "beta.json")["beta"]
    by = {k: [] for k in (BETAS if phase == "beta" else OCC)}
    for r in inputs("dev"):
        rec = measurement("dev", r)
        name = r["key"] + ".json"
        probes = read(RUN / "trace3" / name)
        grid = {}
        if phase == "occlusion":
            grid = read(RUN / "grid" / name)
            if grid["beta"] != beta or grid["diversity"] != strength:
                raise ValueError("Changed grid parameters")
        for x, group in by.items():
            ids = prune(rec, probes, strength, x if phase == "beta" else beta)
            group.append(
                choose(rec, ids, "grid", None if phase == "beta" else grid[str(x)])
            )
    table = [{"param": k} | readout(rows) for k, rows in by.items()]
    best = min(table, key=lambda r: (-r["hits"], r["capped_loss"], r["param"]))["param"]
    cfg = {
        "diversity": strength,
        "beta": best if phase == "beta" else beta,
        "weights": list(WEIGHTS),
        "trials": 10,
        "finalists": 4,
        "steps": [3, 17],
        "split": "dev",
        "criterion": "max hits, min capped loss, min parameter",
        "split_hash": hashlib.sha256((OUT / "splits.json").read_bytes()).hexdigest(),
    }
    if phase == "occlusion":
        cfg["strength"] = best
    retain(DEST / ("beta.json" if phase == "beta" else "lock.json"), cfg)
    save_csv(DEST / (phase + "_grid.csv"), table)
    print(phase, best, table)


def breakdown(c, g):
    if not g["top"]:
        return "empty"
    if c["hit"]:
        return "hit"
    if not g["possible"]:
        return "impossible20"
    return "wrong" if c["possible"] else "filtered"


def assess(panel, row, cfg, solo):
    rec = measurement(panel, row)
    name = row["key"] + ".json"
    probes = read(RUN / "trace3" / name)
    final = read(RUN / "finish" / name)
    n = len(rec["candidates"])
    first = first_stage(rec, 5, 0)
    e = prune(rec, probes, cfg["diversity"], cfg["beta"])
    if (
        e != final["finals"]
        or first != final["score5"]
        or any(cfg[k] != final[k] for k in ("beta", "diversity", "strength"))
    ):
        raise ValueError("Mismatched finish")
    checks = []
    for i in e:
        cached = rec["candidates"][i]["poses"]["robust"]
        diff = np.max(
            np.abs(np.array(cached["pose"]) - np.array(final["E"][str(i)]["pose"]))
        )
        checks.append(float(diff))
    c = choose(rec, first, "C")
    g = choose(rec, range(n), "G")
    rows = [
        choose(rec, range(min(5, n)), "B"),
        c,
        choose(rec, first_stage(rec, 5, cfg["diversity"]), "D"),
        choose(rec, prune(rec, probes, 0, cfg["beta"]), "P"),
        choose(rec, e, "E", final["E"]),
        choose(rec, e, "F", final["F"]),
        g,
        choose(rec, first, "Z", mode="zbuf"),
        choose(rec, range(n), "Z20", mode="zbuf"),
        choose(rec, first_stage(rec, 10, 0), "S10"),
    ]
    if solo:
        out = read(RUN / "solo" / name)
        if out["strength"] != cfg["strength"] or out["score5"] != first:
            raise ValueError("Mismatched solo")
        rows.append(choose(rec, first, "O", out["O"]))
    return [
        r | {"category": breakdown(c, g), "iteration_cap": ARMS[r["arm"]]} for r in rows
    ], checks


def evaluate(panel, solo):
    cfg = read(DEST / "lock.json")
    if (
        cfg["weights"] != list(WEIGHTS)
        or cfg["split_hash"]
        != hashlib.sha256((OUT / "splits.json").read_bytes()).hexdigest()
    ):
        raise ValueError("The base panel or weights have changed")
    if panel in ("fresh", "expand") and (
        read(RUN / "panels.json")[panel]["sha256"]
        != hashlib.sha256((OUT / panel / "splits.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Expanded panel has changed")
    by = {}
    checks = []
    for item in inputs(panel):
        rows, diffs = assess(panel, item, cfg, solo)
        for x in rows:
            by.setdefault(x["arm"], []).append(x)
        checks.extend(diffs)
    if max(checks, default=0.0) > 1e-8:
        raise ValueError("3+17 disagrees with the cached 20-step solve")
    summary = []
    paired = []
    for arm, rows in by.items():
        for subset, keep in [
            ("all", lambda r: True),
            ("severe", lambda r: r["visible"] < 0.5),
            ("medium", lambda r: 0.5 <= r["visible"] < 0.85),
            ("high", lambda r: r["visible"] >= 0.85),
        ]:
            group = [x for x in rows if keep(x)]
            if group:
                summary.append(
                    {"panel": panel, "arm": arm, "subset": subset, "cap": ARMS[arm]}
                    | readout(group)
                )
    for a, b in [("C", k) for k in by if k != "C"] + [
        ("D", "E"),
        ("P", "E"),
        ("E", "F"),
        ("G", "E"),
        ("Z", "E"),
    ]:
        x, y = by[a], by[b]
        paired.append(
            paired_bootstrap(x, y)
            | {
                "gained": sum(m["hit"] < n["hit"] for m, n in zip(x, y)),
                "lost": sum(m["hit"] > n["hit"] for m, n in zip(x, y)),
            }
        )
    categories = []
    for k, group in by.items():
        for cat in ("empty", "impossible20", "filtered", "wrong", "hit"):
            subset = [x for x in group if x["category"] == cat]
            categories.append(
                {
                    "arm": k,
                    "category": cat,
                    "n": len(subset),
                    "pool": sum(x["possible"] for x in subset),
                    "hits": sum(x["hit"] for x in subset),
                }
            )
    dest = DEST / panel
    save_csv(dest / "summary.csv", summary)
    save_csv(dest / "paired.csv", paired)
    save_csv(dest / "recovery.csv", categories)
    save_csv(dest / "outcomes.csv", [x for group in by.values() for x in group])
    save_csv(
        dest / "continuation.csv",
        [
            {
                "n": len(checks),
                "max_delta": max(checks, default=0.0),
                "above_1e_minus8": sum(x > 1e-8 for x in checks),
            }
        ],
    )
    print(
        panel,
        {k: sum(x["hit"] for x in v) for k, v in by.items()},
        len(checks),
        max(checks, default=0.0),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tune", choices=["beta", "occlusion"])
    p.add_argument("--panels", nargs="+", choices=PANELS)
    p.add_argument("--solo", action="store_true")
    a = p.parse_args()
    if a.tune:
        tune(a.tune)
    for panel in a.panels or []:
        evaluate(panel, a.solo)
