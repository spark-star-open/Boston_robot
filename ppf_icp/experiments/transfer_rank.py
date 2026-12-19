"""Can extra training instances or within-instance comparisons improve the shortlist?"""

from hashlib import sha256

import joblib
import numpy as np
from learn_rank import dataset, evaluate, load_frozen, winner
from sampling import write
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from stages import RUN

DEST = RUN / "transfer"


def pair_data(records, x, y):
    """Equal total training weight per informative instance, both directions."""
    blocks = []
    weights = []
    start = 0
    for rec in records:
        n = len(rec["candidates"])
        features = x[start : start + n]
        labels = y[start : start + n]
        pos = features[labels == 1]
        neg = features[labels == 0]
        start += n
        if not len(pos) or not len(neg):
            continue
        diff = (pos[:, None, :] - neg[None, :, :]).reshape(-1, x.shape[1])
        blocks.append(diff)
        weights.extend([1.0 / len(diff)] * len(diff))
    if start != len(y) or not blocks:
        raise ValueError("Invalid training records")
    pairs = np.vstack(blocks)
    return (
        np.vstack([pairs, -pairs]),
        np.repeat([1, 0], len(pairs)),
        np.tile(weights, 2),
    )


def run():
    _, frozen = load_frozen()
    sources = ["", "confirm", "holdout", "expand"]
    records, x, y = dataset("train", sources, DEST)
    point = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
    delta, label, weights = pair_data(records, x, y)
    pair = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(fit_intercept=False, max_iter=1000),
    )
    pair.fit(delta, label, logisticregression__sample_weight=weights)
    # Pairwise sigmoid is a ranking transformation, not a calibrated posterior.
    models = {"expanded": point, "pair": pair}
    validation = dataset("validation", sources, DEST)
    rows = evaluate("validation", validation, models, DEST)
    name = winner([r for r in rows if r["arm"] in models])
    path = DEST / "selected.joblib"
    joblib.dump(models[name], path, compress=3)
    write(
        DEST / "selection.json",
        {
            "selected": name,
            "train_instances": len(records),
            "train_candidates": len(y),
            "ordered_pairs": len(label),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "train_scenes": list(range(4, 13)),
            "validation_scenes": [13, 14, 15],
            "test_scenes": [16, 17, 18, 19, 20],
            "test_source": "expand only",
        },
    )
    test = dataset("test", ["expand"], DEST)
    result = evaluate("test", test, {"frozen": frozen, name: models[name]}, DEST)
    print(name, {r["arm"]: r["hits"] for r in result})


if __name__ == "__main__":
    run()
