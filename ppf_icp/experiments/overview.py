"""Assemble the offline Chinese results viewer from measured CSVs."""

import csv
import json
from pathlib import Path

from sampling import OUT


def table(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build():
    payload = {}
    for key, root in [("test", ""), ("confirm", "confirm/"), ("holdout", "holdout/")]:
        data = {}
        for target, path in [
            ("short", "shortlist/test/summary"),
            ("diff", "shortlist/test/contrasts"),
            ("main", "primary/test/summary"),
            ("interval", "primary/test/scene_bootstrap"),
            ("trust", "trust/test/summary"),
            ("icp", "primary/test/icp"),
            ("kernel", "penalties/summary"),
        ]:
            if key != "holdout" or target in ("short", "diff"):
                data[target] = table(root + path + ".csv")
        payload[key] = data
    payload["slices"] = [
        r
        for r in table("subgroups.csv")
        if r["arm"]
        in (
            "robust_votes_5",
            "robust_score_5",
            "robust_votes_20",
            "zbuf_votes_5",
            "zbuf_score_5",
            "zbuf_votes_20",
        )
    ]
    page = Path(__file__).with_name("overview.html").read_text(encoding="utf-8")
    page = page.replace(
        "/*RESULT_DATA*/",
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
            "</", "<\\/"
        ),
    )
    (OUT / "REPORT.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build()
