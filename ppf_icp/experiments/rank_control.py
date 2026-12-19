"""Can the known CAD identity explain a reversal between two ICP solvers?

A secondary, exploratory check. No candidate or frame from a test scene is used
to choose its solver. The primary comparison uses a fixed shortlist of five. The secondary
comparison selects a solver before the first three trial steps.
"""

from collections import Counter, defaultdict

from diagnose import save_csv
from panel_audit import table
from robustness import paired_bootstrap
from stages import RUN

DEST = RUN / "control"


def fit(examples):
    # No tunable threshold. Select the solver with more previous hits on that
    # object, using the train-wide winner for ties and previously unseen IDs.
    votes = Counter()
    for obj, r, z in examples:
        votes[obj] += z - r
    fallback = "Z" if sum(votes.values()) > 0 else "C"
    return {
        o: "Z" if d > 0 else "C" if d < 0 else fallback for o, d in votes.items()
    }, fallback


def cross_validate(records, train, test):
    if set(train).intersection(test):
        raise ValueError("Shared scenes between train and evaluation")
    train_rows = [
        (x["C"]["object"], int(x["C"]["hit"]), int(x["Z"]["hit"]))
        for x in records
        if x["C"]["scene"] in train
    ]
    if not train_rows:
        raise ValueError("Empty training set")
    route, fallback = fit(train_rows)
    results = []
    for case in records:
        scene = case["C"]["scene"]
        if scene not in test:
            continue
        obj = case["C"]["object"]
        arm = route.get(obj, fallback)
        results.append(
            {
                "key": case["C"]["key"],
                "scene": scene,
                "object": obj,
                "route": arm,
                "known": int(obj in route),
                "fallback": fallback,
                "by_object": int(case[arm]["hit"]),
                **{s: int(r["hit"]) for s, r in case.items()},
            }
        )
    return results


def summarize(rows, label):
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys)) > 0
    summary = []
    pairs = []
    for arm in ("C", "Z", "adaptive", "by_object"):
        hits = sum(r[arm] for r in rows)
        summary.append(
            {
                "split": label,
                "arm": arm,
                "hits": hits,
                "n": len(rows),
                "recall": hits / len(rows),
                "known": sum(r["known"] for r in rows),
                "routed_z": sum(r["route"] == "Z" for r in rows),
            }
        )
        if arm != "by_object":
            a = [r | {"arm": arm, "hit": r[arm]} for r in rows]
            b = [r | {"arm": "by_object", "hit": r["by_object"]} for r in rows]
            pairs.append({"split": label} | paired_bootstrap(a, b))
    save_csv(DEST / (label + ".csv"), rows)
    print(label, {r["arm"]: r["hits"] for r in summary}, len(rows), summary[0]["known"])
    return summary, pairs


def staged_control():
    """Fit one solver per object using only past scenes, before any trial step."""
    from sampling import write

    summary = []
    paired = []
    for left, right in (("E", "H"), ("F", "I")):
        records = defaultdict(dict)
        for panel in ("test", "confirm", "holdout", "expand"):
            for sub, arm, alias in [("progress", left, "C"), ("cascade", right, "Z")]:
                for r in table(RUN / sub / panel / "outcomes.csv"):
                    if r["arm"] != arm:
                        continue
                    records[r["key"]][alias] = {
                        "key": r["key"],
                        "scene": int(r["scene"]),
                        "object": int(r["object"]),
                        "hit": int(r["hit"]),
                    }
        rows = list(records.values())
        assert len(rows) == 6085 and all(len(r) == 2 for r in rows)
        mapping, fallback = fit(
            (x["C"]["object"], x["C"]["hit"], x["Z"]["hit"])
            for x in rows
            if 4 <= x["C"]["scene"] <= 12
        )
        aliases = {"C": left, "Z": right}
        tag = left + right
        write(
            DEST / f"model_{tag}.json",
            {
                "training_scenes": list(range(4, 13)),
                "fallback": aliases[fallback],
                "arms": {str(k): aliases[v] for k, v in mapping.items()},
            },
        )
        scenes = set(range(4, 21))
        for split, g in [
            ("held_out", cross_validate(rows, range(4, 13), range(16, 21))),
            (
                "leave_scene_out",
                [
                    x
                    for s in sorted(scenes)
                    for x in cross_validate(rows, scenes - {s}, {s})
                ],
            ),
        ]:
            evidence = [
                {
                    "key": x["key"],
                    "scene": x["scene"],
                    "object": x["object"],
                    "known": x["known"],
                    "route": aliases[x["route"]],
                    left: x["C"],
                    right: x["Z"],
                    "by_object": x["by_object"],
                }
                for x in g
            ]
            save_csv(DEST / f"{tag}_{split}.csv", evidence)
            for arm in (left, right, "by_object"):
                summary.append(
                    {
                        "arms": tag,
                        "split": split,
                        "arm": arm,
                        "n": len(g),
                        "hits": sum(r[arm] for r in evidence),
                        "known": sum(r["known"] for r in evidence),
                    }
                )
                if arm != "by_object":
                    a = [r | {"arm": arm, "hit": r[arm]} for r in evidence]
                    b = [
                        r | {"arm": "by_object", "hit": r["by_object"]}
                        for r in evidence
                    ]
                    paired.append(
                        {"arms": tag, "split": split} | paired_bootstrap(a, b)
                    )
    save_csv(DEST / "staged_summary.csv", summary)
    save_csv(DEST / "staged_pairs.csv", paired)


def run():
    records = defaultdict(dict)
    labels = {
        "robust_score_5": "C",
        "zbuf_score_5": "Z",
        "adaptive_score_5": "adaptive",
    }
    for panel in ("test", "confirm", "holdout", "expand"):
        for r in table(RUN / "adaptive" / panel / "decisions.csv"):
            if r["arm"] in labels:
                k = labels[r["arm"]]
                assert k not in records[r["key"]]
                records[r["key"]][k] = r | {
                    "scene": int(r["scene"]),
                    "object": int(r["object"]),
                }
    rows = list(records.values())
    assert len(rows) == 6085
    for row in rows:
        assert (
            len(row) == 3 and len({v["selected_ppf_ranks"] for v in row.values()}) == 1
        )
    grouped = cross_validate(rows, range(4, 13), range(16, 21))
    a, b = summarize(grouped, "held_out")
    scenes = set(range(4, 21))
    loso = [
        r
        for scene in sorted(scenes)
        for r in cross_validate(rows, scenes - {scene}, {scene})
    ]
    assert len(loso) == len(rows)
    c, d = summarize(loso, "leave_scene_out")
    save_csv(DEST / "summary.csv", a + c)
    save_csv(DEST / "pairs.csv", b + d)


if __name__ == "__main__":
    run()
    staged_control()
