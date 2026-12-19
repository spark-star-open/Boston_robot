"""Freeze a pre-ICP ranker on disjoint scenes and evaluate the locked model."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import sklearn
from diagnose import save_csv
from diversity import pose_distances
from report import decision, summarize
from robustness import paired_bootstrap
from sampling import OUT, model_info, read, write
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEST = Path(os.getenv("NEXT_ROOT", "results/research2")) / "learn"
CONFIG = "mesh75-s2r5vox"
W = [0.6, 0.2, 0.1, 0.1]
SEED = 261213
SCENES = {
    "train": range(4, 13),
    "validation": range(13, 16),
    "test": range(16, 21),
    "fresh": range(2, 4),
}
NAMES = [
    "geometry",
    "iou",
    "depth",
    "coverage",
    "log_votes",
    "relative_votes",
    "rank",
    "log_points",
    "nearest",
    "mean_distance",
    "neighbors_0.2",
    "n_candidates",
]


def features(poses, pre, votes, points, info):
    """Only observable data are passed across this boundary, in PPF order."""
    n = len(poses)
    if not n:
        return np.empty((0, len(NAMES)))
    d = pose_distances(poses, info)
    votes = np.asarray(votes, float)
    density = (d < 0.2).sum(axis=1) - 1
    np.fill_diagonal(d, np.inf)
    nearest = d.min(axis=1) if n > 1 else np.zeros(n)
    np.fill_diagonal(d, 0)
    x = np.column_stack(
        (
            pre,
            np.log1p(votes),
            votes / max(votes.max(), 1),
            np.arange(1, n + 1),
            np.full(n, np.log1p(points)),
            nearest,
            d.sum(axis=1) / max(n - 1, 1),
            density,
            np.full(n, n),
        )
    )
    if x.shape != (n, len(NAMES)) or not np.isfinite(x).all():
        raise ValueError("Invalid ranker features")
    return x


def shortlist(scores, k=5):
    return sorted(np.argsort(-np.asarray(scores, float), kind="stable")[:k].tolist())


def load(panel, sources=None):
    if sources is None:
        sources = ["fresh"] if panel == "fresh" else ["", "confirm", "holdout"]
    seen = set()
    records = []
    for name in sources:
        root = OUT / name
        for row in read(root / "splits.json")["test"]:
            if row["s"] not in SCENES[panel]:
                continue
            key = row["key"]
            if key != f"{row['s']:02}_{row['i']:04}_{row['j']:02}" or key in seen:
                raise ValueError(f"Duplicate/bad key {key}")
            seen.add(key)
            rec = read(root / "measure" / CONFIG / "visible" / f"{key}.json")
            if (
                rec["row"] != row
                or rec["config"] != CONFIG
                or rec["limit"] != 20
                or len(rec["candidates"]) > 20
            ):
                raise ValueError(f"Bad record {key}")
            records.append(rec)
    if {r["row"]["s"] for r in records} != set(SCENES[panel]):
        raise ValueError("Incomplete panel")
    return records


def dataset(panel, sources=None, output=None):
    records = load(panel, sources)
    dest = DEST if output is None else output
    xs, ys, rows = [], [], []
    for r in records:
        c = r["candidates"]
        pre = [p["poses"]["pre"] for p in c]
        xs.append(
            features(
                [p["pose"] for p in pre],
                [p["features"] for p in pre],
                [p["votes"] for p in c],
                r["n"],
                model_info()[str(r["row"]["o"])],
            )
        )
        ys.extend(int(p["poses"]["robust"]["error"] < 0.1 * r["diameter"]) for p in c)
        rows.append(
            {
                "panel": panel,
                "key": r["row"]["key"],
                "scene": r["row"]["s"],
                "image": r["row"]["i"],
                "candidates": len(c),
            }
        )
    save_csv(dest / panel / "split.csv", rows)
    x, y = np.vstack(xs), np.array(ys)
    print(
        panel,
        len(rows),
        len({(r["scene"], r["image"]) for r in rows}),
        len(y),
        y.sum(),
        flush=True,
    )
    return records, x, y


def choose(r, idx, arm):
    sub = r | {"candidates": [r["candidates"][i] for i in idx]}
    d = decision(sub, ["robust", "pre"], "joint", W, arm, 20 if arm == "all20" else 5)
    if d["rank"] is not None:
        d["rank"] = idx[d["rank"] - 1] + 1
    d.pop("seconds")  # Cache omits ranker overhead. Do not report runtime here.
    return d | {"selected": "/".join(str(i + 1) for i in idx)}


def evaluate(panel, data, models, output=None):
    records, x, y = data
    probs = {name: m.predict_proba(x)[:, 1] for name, m in models.items()}
    dest = (DEST if output is None else output) / panel
    metrics = [
        {
            "model": name,
            "n": len(y),
            "positives": int(y.sum()),
            "roc_auc": roc_auc_score(y, p),
            "ap": average_precision_score(y, p),
            "brier": None if name == "pair" else brier_score_loss(y, p),
        }
        for name, p in probs.items()
    ]
    save_csv(dest / "candidate_metrics.csv", metrics)
    groups = {name: [] for name in ["joint5", "all20", *models]}
    raw = []
    offset = 0
    for r in records:
        count = len(r["candidates"])
        span = slice(offset, offset + count)
        groups["joint5"].append(choose(r, shortlist(x[span, :4] @ W), "joint5"))
        groups["all20"].append(choose(r, list(range(count)), "all20"))
        for name, p in probs.items():
            groups[name].append(choose(r, shortlist(p[span]), name))
        for i in range(count):
            raw.append(
                {"key": r["row"]["key"], "rank": i + 1, "post_hit": y[offset + i]}
                | {name: p[offset + i] for name, p in probs.items()}
            )
        offset += count
    assert offset == len(y)
    tables = []
    for group in groups.values():
        row = summarize([r | {"seconds": 0} for r in group])
        row.pop("median_s")
        row["post_hits_retained"] = sum(
            any(
                rec["candidates"][int(i) - 1]["poses"]["robust"]["error"]
                < 0.1 * rec["diameter"]
                for i in d["selected"].split("/")
                if i
            )
            for rec, d in zip(records, group)
        )
        tables.append(row)
    pairs = []
    for ref in ["joint5", "all20"]:
        for name in models:
            a, b = groups[ref], groups[name]
            pairs.append(
                paired_bootstrap(a, b)
                | {
                    "gained": sum(x0["hit"] < x1["hit"] for x0, x1 in zip(a, b)),
                    "lost": sum(x0["hit"] > x1["hit"] for x0, x1 in zip(a, b)),
                }
            )
    save_csv(dest / "summary.csv", tables)
    save_csv(dest / "paired.csv", pairs)
    save_csv(dest / "predictions.csv", [d for g in groups.values() for d in g])
    save_csv(dest / "candidate_probabilities.csv", raw)
    return tables


def winner(rows):
    return min(rows, key=lambda r: (-r["hits"], r["mean_capped_loss"], r["arm"]))["arm"]


def freeze():
    if (DEST / "lock.json").exists():
        raise FileExistsError(
            "Existing lock. Set NEXT_ROOT to a new output folder for a new fit."
        )
    _, x, y = dataset("train")
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "forest": RandomForestClassifier(
            n_estimators=160, min_samples_leaf=10, random_state=SEED, n_jobs=1
        ),
        "hist": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=SEED,
        ).set_params(early_stopping=False),
    }
    for m in models.values():
        m.fit(x, y)
    table = evaluate("validation", dataset("validation"), models)
    name = winner([r for r in table if r["arm"] in models])
    path = DEST / "ranker.joblib"
    joblib.dump(models[name], path, compress=3)
    lock = {
        "model": name,
        "features": NAMES,
        "seed": SEED,
        "config": CONFIG,
        "weights": W,
        "target": "robust MSSD < 0.1 diameter",
        "criterion": "most validation hits, then least mean capped loss, then name",
        "scenes": {k: list(v) for k, v in SCENES.items()},
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "sklearn": sklearn.__version__,
        "train_sha256": sha256(x.tobytes() + y.tobytes()).hexdigest(),
        "split_sha256": {
            k: sha256((DEST / k / "split.csv").read_bytes()).hexdigest()
            for k in ["train", "validation"]
        },
    }
    write(DEST / "lock.json", lock)
    print("Frozen", name, flush=True)


def load_frozen():
    """Only load trusted local joblib files."""
    lock = read(DEST / "lock.json")
    path = DEST / "ranker.joblib"
    if (
        lock["features"] != NAMES
        or lock["weights"] != W
        or lock["config"] != CONFIG
        or lock["scenes"] != {k: list(v) for k, v in SCENES.items()}
        or sha256(path.read_bytes()).hexdigest() != lock["sha256"]
        or lock["sklearn"] != sklearn.__version__
    ):
        raise ValueError("Model or protocol mismatch")
    return lock["model"], joblib.load(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for opt in ("freeze", "test", "fresh"):
        group.add_argument("--" + opt, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        name, model = load_frozen()
        panel = "fresh" if args.fresh else "test"
        print(evaluate(panel, dataset(panel), {name: model}))
