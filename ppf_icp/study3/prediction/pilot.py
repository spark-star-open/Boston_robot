"""Scene-held-out prediction of robust ICP success from the first three steps."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "study3/prediction"
SEED = 7301
DRAWS = 10000
WEIGHTS = (0.6, 0.2, 0.1, 0.1)
BASE = ["s0", "s3"]
RANK = BASE + ["rank_change"]
MOTION = ["s1", "s2"] + [f"{f}{i}" for f in ("rot", "trans", "rmse") for i in (1, 2, 3)]


def score(pose):
    return float(np.dot(pose["features"], WEIGHTS))


def early_records(path):
    data = {}
    if path:
        with path.open() as fp:
            for row in csv.DictReader(fp):
                pair = (row["key"], int(row["rank"]))
                if pair in data:
                    raise ValueError(f"Duplicate trajectory {pair}")
                data[pair] = row
    return data


def ordered(rows, feature):
    return sorted(rows, key=lambda r: (-r[feature], r["rank"]))


def collect(early):
    split = json.loads((ROOT / "reliability/splits.json").read_text())["test"]
    examples = []
    with (
        ZipFile(ROOT / "reliability/measurements.zip") as full,
        ZipFile(ROOT / "research2/evidence.zip") as probes,
    ):
        for case in split:
            key = case["key"]
            rec = json.loads(full.read(f"measure/mesh75-s2r5vox/visible/{key}.json"))
            if (
                rec["row"] != case
                or rec["limit"] != 20
                or rec["config"] != "mesh75-s2r5vox"
            ):
                raise ValueError(key)
            trace = json.loads(probes.read(f"run/trace3/{key}.json"))
            poses = [c["poses"] for c in rec["candidates"]]
            initial = [score(c["pre"]) for c in poses]
            trials = []
            for i in np.argsort(-np.array(initial), kind="stable")[:10].tolist():
                s0, s3 = initial[i], score(trace[str(i)])
                end = poses[i]["robust"]
                threshold = 0.1 * rec["diameter"]
                item = {
                    "key": key,
                    "scene": case["s"],
                    "rank": i + 1,
                    "s0": s0,
                    "s3": s3,
                    "delta": s3 - s0,
                    "slope": (s3 - s0) / 3,
                    "potential": s3 + (s3 - s0),
                    "s20": score(end),
                    "error20": end["error"],
                    "error0": poses[i]["pre"]["error"],
                    "threshold": threshold,
                    "hit": int(end["error"] < threshold),
                }
                if early is not None:
                    trajectory = early[key, i + 1]
                    item["abs_s3_diff"] = abs(float(trajectory["s3"]) - s3)
                    if not item["abs_s3_diff"] <= 1e-8:
                        raise ValueError(
                            f"S3 mismatch {key} {i + 1} {item['abs_s3_diff']}"
                        )
                    item.update({k: float(trajectory[k]) for k in MOTION})
                trials.append(item)
            for pos, item in enumerate(ordered(trials, "s3"), 1):
                item["rank3"] = pos
            for pos, item in enumerate(trials, 1):
                item["rank_change"] = pos - item["rank3"]
            examples.extend(trials)
    return split, examples


def crossfit(x, y, scenes):
    """All preprocessing and coefficients are fitted on other scenes."""
    out = np.full(len(y), np.nan)
    for scene in np.unique(scenes):
        test = scenes == scene
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, tol=1e-9)
        )
        clf.fit(x[~test], y[~test])
        out[test] = clf.predict_proba(x[test])[:, 1]
    if not np.isfinite(out).all():
        raise ValueError("Incomplete cross-fit")
    return out


def auc_draws(y, scores, scene_id, weights):
    """Exact weighted AUC from scene-pair concordance counts, ties get 1/2."""
    m = weights.shape[1]
    pos = [scores[(scene_id == i) & (y == 1)] for i in range(m)]
    neg = [np.sort(scores[(scene_id == i) & (y == 0)]) for i in range(m)]
    concord = np.array(
        [
            [
                (np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).sum()
                / 2
                for n in neg
            ]
            for p in pos
        ]
    )
    den = (weights @ list(map(len, pos))) * (weights @ list(map(len, neg)))
    if not den.all():
        raise ValueError("AUC undefined in a draw")
    return np.sum((weights @ concord) * weights, axis=1) / den


def select(group, method):
    top = ordered(group, method)[:4]
    return {
        "ordered4": "/".join(str(r["rank"]) for r in top),
        "top1": top[0]["hit"] if top else 0,
        "top4": max((r["hit"] for r in top), default=0),
    }


def final_choice(group, ordered4):
    """After promotion only, compare 20-step and initial scores as in arm P."""
    kept = set(ordered4.split("/"))
    pool = [r for r in group if str(r["rank"]) in kept]
    if not pool:
        return {"rank": "", "stage": "", "mssd": "", "final": 0}
    options = [(r, step) for step in ("20", "0") for r in pool]
    r, step = max(
        options,
        key=lambda pair: (pair[0]["s" + pair[1]], pair[1] == "20", -pair[0]["rank"]),
    )
    error = r["error" + step]
    return {
        "rank": r["rank"],
        "stage": "post" if step == "20" else "pre",
        "mssd": error,
        "final": int(error < r["threshold"]),
    }


def write(name, records):
    with (OUT / name).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def run(early_path=None):
    split, rows = collect(early_records(early_path) if early_path else None)
    bykey = {case["key"]: [] for case in split}
    for r in rows:
        bykey[r["key"]].append(r)
    if len(bykey) != 480 or len(rows) != 4112:
        raise ValueError("Unexpected panel")
    scenes = np.array([c["s"] for c in split])
    groups, idx = np.unique(scenes, return_inverse=True)
    candidate_scenes = np.array([r["scene"] for r in rows])
    y = np.array([r["hit"] for r in rows])
    models = {
        "lr3": ["s3"],
        "lr03": BASE,
        "lr_delta": BASE + ["delta", "slope"],
        "lr_rank": RANK,
        "lr_all": RANK + ["delta", "slope"],
    }
    if early_path:
        models.update(lr_path=RANK + ["s1", "s2"], lr_motion=RANK + MOTION)
    for name, features in models.items():
        x = np.array([[r[k] for k in features] for r in rows])
        for r, v in zip(rows, crossfit(x, y, candidate_scenes), strict=True):
            r[name] = v
    with (ROOT / "research2/progress/test/outcomes.csv").open() as fp:
        reference = {r["key"]: r for r in csv.DictReader(fp) if r["arm"] == "P"}
    weights = np.random.default_rng(SEED).multinomial(
        len(groups), np.ones(len(groups)) / len(groups), DRAWS
    )
    stats, draws, cases = {}, {}, []
    for name in ["s0", "s3", "potential", *models]:
        scores = np.array([r[name] for r in rows])
        stats[name] = {"auc": roc_auc_score(y, scores)}
        draws[name] = {
            "auc": auc_draws(
                y, scores, np.searchsorted(groups, candidate_scenes), weights
            )
        }
        picks = [
            dict(key=k, method=name, **select(group, name))
            for k, group in bykey.items()
        ]
        for p in picks:
            p.update(final_choice(bykey[p["key"]], p["ordered4"]))
        cases.extend(picks)
        if name == "potential":
            for p in picks:
                ref = reference[p["key"]]
                if (
                    set(p["ordered4"].split("/")) != set(ref["kept"].split("/"))
                    or str(p["rank"]) != ref["rank"]
                    or p["stage"] != ref["stage"]
                    or p["final"] != int(ref["hit"])
                    or str(p["mssd"]) != ref["mssd"]
                ):
                    raise ValueError(f"Legacy shortlist mismatch {p['key']}")
        for metric in ["top1", "top4", "final"]:
            hits = np.array([p[metric] for p in picks])
            stats[name][metric] = int(hits.sum())
            draws[name][metric] = (weights @ np.bincount(idx, weights=hits)) / (
                weights @ np.bincount(idx)
            )
    paired = []
    for name, metrics in stats.items():
        for base in ("s0", "s3", "potential", "lr03", "lr_rank", "lr_path"):
            if name == base or base not in stats:
                continue
            for metric, value in metrics.items():
                lo, hi = np.quantile(
                    draws[name][metric] - draws[base][metric], [0.025, 0.975]
                )
                paired.append(
                    {
                        "method": name,
                        "baseline": base,
                        "metric": metric,
                        "diff": (value - stats[base][metric])
                        / (1 if metric == "auc" else len(split)),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    meta = {
        "n": len(split),
        "empty": sum(not g for g in bykey.values()),
        "n_candidates": len(rows),
        "positives": int(y.sum()),
        "oracle": sum(any(r["hit"] for r in g) for g in bykey.values()),
        "scenes": groups.tolist(),
        "features": models,
        "bootstrap_seed": SEED,
        "draws": DRAWS,
        "max_s3_diff": max(r["abs_s3_diff"] for r in rows) if early_path else None,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    write("summary.csv", [dict(method=k, **v) for k, v in stats.items()])
    write("paired.csv", paired)
    write("candidates.csv", rows)
    write("cases.csv", cases)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)
    print((OUT / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--early", type=Path, help="Optional per-step records from budget experiment"
    )
    run(parser.parse_args().early)
