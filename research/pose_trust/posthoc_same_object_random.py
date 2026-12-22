#!/usr/bin/env python3
"""Post-review exploratory sensitivity: same scene+object output-conditioned random baseline.

NOT pre-registered. Added after the Codex result audit to test whether the main
risk reduction is explained by preferring easy objects. Read-only; writes JSON.
"""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path
from confidence import FROZEN_TAU

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "research" / "pose_trust" / "eval"


def main():
    rows = [r for r in csv.DictReader((E / "panel_C_scores.csv").open()) if r["panel"] != "dev"]
    st = defaultdict(lambda: [0, 0, 0, 0, 0])  # n, outputs, correct outputs, accepted, accepted correct
    for r in rows:
        k = (int(r["scene"]), int(r["object"])); v = st[k]; v[0] += 1
        if r["output"] == "1":
            v[1] += 1; v[2] += int(r["hit"])
            if float(r["score_final"]) >= FROZEN_TAU:
                v[3] += 1; v[4] += int(r["hit"])
    A = sum(v[3] for v in st.values()); AC = sum(v[4] for v in st.values()); risk = 1 - AC / A
    expected = sum(v[3] * v[2] / v[1] for v in st.values() if v[1] > 0)
    random = 1 - expected / A
    out = {"status": "post_hoc_not_preregistered", "tau": FROZEN_TAU, "groups": len(st),
           "accepted": A, "accepted_correct": AC, "observed_risk": risk,
           "random_same_scene_same_object_risk": random, "delta_pp": 100 * (random - risk)}
    (E / "posthoc_same_object_random.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
