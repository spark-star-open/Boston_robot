import csv, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
M = ROOT / "research/pose_trust/manifest"


def test_manifest_counts_and_fingerprint():
    counts = json.loads((M / "sources.json").read_text())["counts"]
    assert counts["annotated"] == 6900
    assert counts["eligible_visib_ge_0_1"] == 6666
    assert counts["base_union"] == 6390
    assert counts["after_base"] == 276
    assert counts["after_history"] == 252
    assert counts["after_imp2d3d"] == 236
    assert counts["after_xuzhenpeng_primary"] == 201
    assert counts["after_xuzhenpeng_replication"] == 158
    assert counts["after_xiyuxsh_init"] == 158
    keys = (M / "residual_158_keys.txt").read_bytes().decode("ascii").splitlines()
    assert len(keys) == 158
    assert hashlib.sha256("".join(k + "\n" for k in sorted(keys)).encode("ascii")).hexdigest() == counts["residual_fingerprint"] == "bc931cbc0e711ded1f2230a5ced82b55ef2ff5922dbf3d8e29b8f03aa0590ea5"


def test_residual_manifest_and_exclusions_are_consistent():
    rows = list(csv.DictReader((M / "residual_158.csv").open()))
    exclusions = list(csv.DictReader((M / "exclusions.csv").open()))
    assert len(rows) == 158 and len(exclusions) == 6900
    assert len({r["key"] for r in exclusions}) == 6900
    assert {r["key"] for r in rows} == {r["key"] for r in exclusions if r["residual"] == "1"}
    bykey = {e["key"]: e for e in exclusions}
    assert all(bykey[r["key"]]["eligible_visib_ge_0_1"] == "1" for r in rows)
    assert all(float(r["visib_fract"]) >= 0.1 for r in rows)
    # No residual key may be in any prior source.
    for r in rows:
        e = bykey[r["key"]]
        assert all(e[f] == "0" for f in ["in_base","in_history","in_imp2d3d","in_xuzhenpeng_primary","in_xuzhenpeng_replication","in_xiyuxsh_init"])


def test_residual_composition():
    rows = list(csv.DictReader((M / "residual_158.csv").open()))
    from collections import Counter
    assert Counter(r["scene"] for r in rows) == {"1": 76, "2": 12, "3": 70}
    assert len({(r["scene"], r["image"]) for r in rows}) == 83
    assert sum(r["high_visibility"] == "1" for r in rows) == 132
