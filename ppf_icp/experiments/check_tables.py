"""Reconcile all summary rows and the overlapping arms from archived measurements."""

import csv
from collections import defaultdict

import numpy as np
from sampling import OUT, read, write


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(summary, details, keys):
    groups = defaultdict(dict)
    for item in table(details):
        g = groups[item["arm"]]
        assert item["key"] not in g
        if "diameter" in item:
            passed = (
                bool(item["mssd"])
                and float(item["mssd"]) < float(item["diameter"]) * 0.1
            )
            assert int(item["hit"]) == int(passed)
        g[item["key"]] = item
    stats = table(summary)
    assert set(groups) == {x["arm"] for x in stats}
    for row in stats:
        data = groups[row["arm"]]
        assert set(data) == keys and int(row["n"]) == len(data)
        hits = sum(int(x["hit"]) for x in data.values())
        assert hits == int(row["hits"]) and np.isclose(
            hits / len(data), float(row["recall"])
        )
        valid = [x for x in data.values() if x["mssd"]]
        assert len(valid) == int(row["pred"])
        assert np.isclose(
            np.median([float(x["mssd"]) for x in valid]), float(row["median_mssd"])
        )
        assert sum(int(x["possible"]) for x in data.values()) == int(row["oracle_hits"])
    return groups


def equal(a, b):
    assert set(a) == set(b)
    for k, r in a.items():
        assert all(
            r[f] == b[k][f]
            for f in ("rank", "stage", "mssd", "hit", "possible", "regret")
        )


def run():
    logs = {}
    images = set()
    for code, root in [
        ("test", OUT),
        ("confirm", OUT / "confirm"),
        ("holdout", OUT / "holdout"),
    ]:
        rows = read(root / "splits.json")["test"]
        keys = {r["key"] for r in rows}
        image = {(r["s"], r["i"]) for r in rows}
        assert len(rows) == len(keys) and not image & images
        images.update(image)
        shortlist = root / "shortlist/test"
        s = check(shortlist / "summary.csv", shortlist / "decisions.csv", keys)
        comp = root / "components"
        c = check(comp / "summary.csv", comp / "decisions.csv", keys)
        equal(s["robust_score_5"], c["joint"])
        n = len(s) + len(c)
        if code != "holdout":
            main = root / "primary/test"
            m = check(main / "summary.csv", main / "predictions.csv", keys)
            k = check(main / "k_summary.csv", main / "k_decisions.csv", keys)
            trust = root / "trust/test"
            t = check(trust / "summary.csv", trust / "predictions.csv", keys)
            extra = root / "penalties"
            p = check(extra / "summary.csv", extra / "predictions.csv", keys)
            n += len(m) + len(k) + len(t) + len(p)
            equal(m["G"], s["robust_votes_5"])
            for count in [1, 5, 10, 20]:
                equal(k[f"rollback{count}"], s[f"robust_votes_{count}"])
            for mode in ["robust", "zbuf"]:
                for count in [5, 20]:
                    arm = f"{mode}_{count}"
                    equal(t[f"controlled_{arm}_both"], p[arm])
                    equal(s[f"{mode}_votes_{count}"], p[arm])
            if code == "test":
                extra = OUT / "density"
                d = check(extra / "summary.csv", extra / "predictions.csv", keys)
                n += len(d)
                for mode in ["robust", "zbuf"]:
                    for count in [5, 10, 20]:
                        equal(d[f"75_s2_{mode}_{count}"], s[f"{mode}_votes_{count}"])
        logs[code] = {"images": len(image), "instances": len(keys), "arms_checked": n}
    write(OUT / "table_checks.json", logs)
    print(logs)


if __name__ == "__main__":
    run()
