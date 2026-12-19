"""Dev-locked, instance-level ICP solver routing, using only pre-ICP scores.

The same gate serves votes5 and score5. Both fixed solvers are replayed for
paired comparisons. At inference a single solver runs for every kept pose.
"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from diagnose import save_csv
from report import FEATURES, read_lock, summarize
from robustness import paired_bootstrap
from sampling import OUT, read, write
from shortlist import indices, pick

DEST = Path(os.environ.get("NEXT_ROOT", "run")) / "adaptive"
POLICIES = ("votes", "score")
SOLVERS = ("robust", "zbuf")
PANELS = ("dev", "test", "confirm", "holdout", "fresh", "expand")


def initial_quality(selected_pre_features, weights):
    """Maximum pre-ICP joint score among shortlisted hypotheses, or None."""
    return max((float(np.dot(f, weights)) for f in selected_pre_features), default=None)


def route(quality, threshold):
    if quality is None:
        return None
    return "zbuf" if quality >= threshold else "robust"


def replay(rec, weights, policy):
    """Compute the gate input without labels, then audit the two possible outputs."""
    candidates = rec["candidates"]
    features = [c["poses"]["pre"]["features"] for c in candidates]
    chosen = indices(features, weights, 5, policy)
    quality = initial_quality([features[i] for i in chosen], weights)
    options = {}
    for solver in SOLVERS:
        result = pick(rec, weights, solver, 5, policy)
        limit = rec["diameter"] * 0.1
        changes = [
            (c["pre"]["error"], c[solver]["error"])
            for c in (candidates[i]["poses"] for i in chosen)
        ]
        options[solver] = result | {
            "quality": quality,
            "solver": solver if chosen else None,
            "degraded": sum(b - a > 1e-6 for a, b in changes),
            "improved": sum(a - b > 1e-6 for a, b in changes),
            "lost": sum(a < limit <= b for a, b in changes),
            "gained": sum(b < limit <= a for a, b in changes),
        }
    return options


def select(options, threshold):
    quality = options["robust"]["quality"]
    # Both empty outputs are identical when no candidate was available.
    return options[route(quality, threshold) or "robust"]


def fit(groups):
    """One shared threshold. Require both branches to have support in each arm."""
    grid = []
    for step in range(1, 20):
        threshold = step / 20
        row = {"threshold": threshold, "hits": 0, "degraded": 0, "loss": 0.0}
        eligible = True
        for policy, options in groups.items():
            decisions = [select(o, threshold) for o in options]
            for solver in SOLVERS:
                n = sum(d["solver"] == solver for d in decisions)
                row[f"{policy}_{solver}"] = n
                eligible &= n >= 10
            hits = sum(d["hit"] for d in decisions)
            row[f"{policy}_hits"] = hits
            row["hits"] += hits
            row["degraded"] += sum(d["degraded"] for d in decisions)
            row["loss"] += sum(d["loss"] for d in decisions)
        row["eligible"] = int(eligible)
        grid.append(row)
    best = min(
        (r for r in grid if r["eligible"]),
        key=lambda r: (-r["hits"], r["degraded"], r["loss"], -r["threshold"]),
    )
    return best, grid


def load(panel, primary):
    if panel not in PANELS:
        raise ValueError(f"Unsupported panel: {panel}")
    root = OUT if panel in ("dev", "test") else OUT / panel
    rows = read(root / "splits.json")["dev" if panel == "dev" else "test"]
    if not rows or len(rows) != len({r["key"] for r in rows}):
        raise ValueError(f"Missing or duplicate instances in {panel}")
    if panel == "dev" and (len(rows) != 100 or {r["s"] for r in rows} != {1, 2, 3}):
        raise ValueError("Expected the original 100 development instances")
    cfg = primary["config"]
    groups = {p: [] for p in POLICIES}
    for row in rows:
        path = root / "measure" / cfg / "visible" / (row["key"] + ".json")
        rec = read(path)
        if rec["row"] != row or rec["config"] != cfg or rec["limit"] < 20:
            raise ValueError(f"Mismatched or incomplete record: {path}")
        rec["candidates"] = rec["candidates"][:20]
        for policy in POLICIES:
            groups[policy].append(replay(rec, primary["weights"], policy))
    return groups


def grid_hash():
    return hashlib.sha256((DEST / "dev_grid.csv").read_bytes()).hexdigest()


def freeze():
    if (DEST / "locked.json").exists():
        raise FileExistsError("Reuse the existing lock with --panel")
    primary = read_lock(OUT / "primary/locked.json")
    if primary["config"] != "mesh75-s2r5vox" or tuple(primary["features"]) != FEATURES:
        raise ValueError("Unexpected pre-ICP configuration")
    groups = load("dev", primary)
    best, grid = fit(groups)
    save_csv(DEST / "dev_grid.csv", grid)
    lock = {
        "primary": primary,
        "dev": best,
        "source": "dev 100 only (scenes 1-3), one shared threshold",
        "rule": "zbuf iff max pre joint score among selected candidates >= threshold",
        "grid": "0.05 through 0.95 step 0.05, min 10 routed per solver per policy",
        "optimization": "max summed hits across votes5 and score5, then fewest raw candidate degradations, then min capped normalized loss, then larger threshold",
        "grid_hash": grid_hash(),
    }
    write(DEST / "locked.json", lock)
    print("Frozen", best)


def complement(options):
    """Union of final solver successes vs a looser all-candidates ceiling."""
    both = sum(o["robust"]["hit"] and o["zbuf"]["hit"] for o in options)
    only = {s: sum(o[s]["hit"] for o in options) - both for s in SOLVERS}
    oracle = both + sum(only.values())
    return {
        "n": len(options),
        "both": both,
        "robust_only": only["robust"],
        "zbuf_only": only["zbuf"],
        "neither": len(options) - oracle,
        "solver_oracle_hits": oracle,
        "solver_oracle_recall": oracle / len(options),
        "candidate_oracle_hits": sum(
            max(o[s]["possible"] for s in SOLVERS) for o in options
        ),
    }


def summary(rows):
    refined = sum(r["refined"] for r in rows)
    degraded = sum(r["degraded"] for r in rows)
    return summarize(rows) | {
        "n_robust": sum(r["solver"] == "robust" for r in rows),
        "n_zbuf": sum(r["solver"] == "zbuf" for r in rows),
        "n_empty": sum(r["solver"] is None for r in rows),
        "refined": refined,
        "degraded": degraded,
        "degradation_rate": degraded / refined if refined else None,
        "improved": sum(r["improved"] for r in rows),
        "lost_candidates": sum(r["lost"] for r in rows),
        "gained_candidates": sum(r["gained"] for r in rows),
        "retained_pre": sum(r["stage"] == "pre" for r in rows),
        "mean_s": float(np.mean([r["seconds"] for r in rows])),
    }


def contrast(before, after):
    """Cluster bootstrap for recall. Direction is after minus before."""
    if any(
        a["selected_ppf_ranks"] != b["selected_ppf_ranks"]
        for a, b in zip(before, after)
    ):
        raise ValueError("Candidate pools differ")
    return paired_bootstrap(before, after) | {
        "gains": sum(a["hit"] < b["hit"] for a, b in zip(before, after)),
        "losses": sum(a["hit"] > b["hit"] for a, b in zip(before, after)),
    }


def run_panel(panel):
    lock = read(DEST / "locked.json")
    primary = read_lock(OUT / "primary/locked.json")
    if primary != lock["primary"] or grid_hash() != lock["grid_hash"]:
        raise ValueError("Frozen inputs changed")
    threshold = lock["dev"]["threshold"]
    dest = DEST / panel
    summaries, contrasts, oracles, decisions = [], [], [], []
    for policy, options in load(panel, primary).items():
        arms = {s: [o[s] for o in options] for s in SOLVERS}
        arms["adaptive"] = [
            select(o, threshold) | {"arm": f"adaptive_{policy}_5"} for o in options
        ]
        oracle = complement(options)
        oracles.append({"policy": policy, **oracle})
        for rows in arms.values():
            decisions.extend(rows)
            stats = summary(rows)
            stats["solver_oracle_gap"] = oracle["solver_oracle_hits"] - stats["hits"]
            summaries.append(stats)
        for a, b in (("robust", "zbuf"), ("robust", "adaptive"), ("zbuf", "adaptive")):
            contrasts.append(contrast(arms[a], arms[b]))
    save_csv(dest / "decisions.csv", decisions)
    save_csv(dest / "summary.csv", summaries)
    save_csv(dest / "contrasts.csv", contrasts)
    save_csv(dest / "oracle.csv", oracles)
    print(panel, [(s["arm"], s["hits"], s["n"]) for s in summaries])
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--freeze", action="store_true")
    op.add_argument("--panel", nargs="+", choices=PANELS)
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        for name in args.panel:
            run_panel(name)
