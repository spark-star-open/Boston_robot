#!/usr/bin/env python3
"""Reconstruct the pre-registered split/exclusion manifest.

Rules and expected counts are frozen in protocol.md §1.1.  The source branches
are read with ``git show`` so this script never checks out or modifies them.

Usage:
    python research/pose_trust/audit_splits.py            # audit only
    python research/pose_trust/audit_splits.py --write-manifest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PPF = ROOT / "ppf_icp"
RESEARCH = ROOT / "research" / "pose_trust"
MANIFEST = RESEARCH / "manifest"
REL = PPF / "results" / "reliability"
R2 = PPF / "results" / "research2"
EXPECTED = {
    "annotated": 6900,
    "eligible_visib_ge_0_1": 6666,
    "base_union": 6390,
    "after_base": 276,
    "after_history": 252,
    "after_imp2d3d": 236,
    "after_xuzhenpeng_primary": 201,
    "after_xuzhenpeng_replication": 158,
    "after_xiyuxsh_init": 158,
    "new_from_history": 24,
    "new_from_imp2d3d": 16,
    "new_from_primary": 35,
    "new_from_replication": 43,
    "new_from_init": 0,
}
EXPECTED_FINGERPRINT = "bc931cbc0e711ded1f2230a5ced82b55ef2ff5922dbf3d8e29b8f03aa0590ea5"
SRC_BRANCHES = {
    "imp2d3d": ("origin/yiliawang/tless-ppf-icp", "results/tless_ppf_icp_eval.json"),
    "xuzhenpeng_primary": ("origin/xuzhenpeng/tless-ppf-icp-diagnostics", "artifacts/selection/primary_cases.csv"),
    "xuzhenpeng_replication": ("origin/xuzhenpeng/tless-ppf-icp-diagnostics", "artifacts/selection/replication_cases.csv"),
    "xiyuxsh_init": ("origin/icp-initialization-robustness", "icp-initialization/sample/manifest.csv"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_bytes(ref: str, path: str) -> bytes:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"])
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"cannot read {ref}:{path}; run: git fetch origin yiliawang/tless-ppf-icp "
            "xuzhenpeng/tless-ppf-icp-diagnostics icp-initialization-robustness"
        ) from exc


def git_ref_sha(ref: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", ref], text=True).strip()


def key_of(s: int, i: int, j: int) -> str:
    return f"{s:02d}_{i:04d}_{j:02d}"


def load_annotations():
    """Every annotated instance in local T-LESS PrimeSense test, including invisible."""
    meta = {}
    for s in range(1, 21):
        base = PPF / "data/tless/test_primesense" / f"{s:06d}"
        gt = json.loads((base / "scene_gt.json").read_text())
        info = json.loads((base / "scene_gt_info.json").read_text())
        for image, rows in gt.items():
            i = int(image)
            for j, row in enumerate(rows):
                it = info[image][j]
                v = float(it.get("visib_fract", 0.0))
                valid = float(it.get("px_count_valid", 0)) / max(1, int(it.get("px_count_all", 0)))
                meta[key_of(s, i, j)] = {
                    "key": key_of(s, i, j), "scene": s, "image": i, "instance": j,
                    "object": int(row["obj_id"]), "visib_fract": v,
                    "valid_fraction": valid,
                }
    if len(meta) != EXPECTED["annotated"]:
        raise AssertionError((len(meta), EXPECTED["annotated"]))
    return meta


def load_base_sources():
    sets = {}
    for relpath in ("splits.json", "study/confirm/splits.json", "study/holdout/splits.json"):
        p = REL / relpath
        d = json.loads(p.read_text())
        for split, rows in d.items():
            sets[f"reliability/{relpath}:{split}"] = {r["key"] for r in rows}
    with zipfile.ZipFile(R2 / "evidence.zip") as z:
        for name in ("cache/fresh/splits.json", "cache/expand/splits.json"):
            for split, rows in json.loads(z.read(name)).items():
                sets[f"research2/evidence.zip:{name}:{split}"] = {r["key"] for r in rows}
    return sets


def load_sources():
    """Return the complete set of prior-experiment keys by source (protocol order)."""
    meta = load_annotations()
    base_sets = load_base_sources()
    base = set().union(*base_sets.values())

    # history: both representations must agree
    hist1 = set()
    d = json.loads((PPF / "results/obj2_cad_icp_screen/scene1_coarser_ppf.json").read_text())
    for fr in d["frames"]:
        hist1.add(key_of(int(fr["scene_id"]), int(fr["image_id"]), int(fr["mask_index"])))
    with zipfile.ZipFile(REL / "measurements.zip") as z:
        hist2 = {r["key"] for r in json.loads(z.read("history/instances.json"))}
    if hist1 != hist2:
        raise AssertionError(f"history sources disagree: {len(hist1 ^ hist2)}")
    history = hist1

    imp = {key_of(int(r["scene"]), int(r["frame"]), int(r["inst"]))
           for r in json.loads(git_bytes(*SRC_BRANCHES["imp2d3d"]))["records"]}

    def xuz_cases(key):
        text = git_bytes(*SRC_BRANCHES[key]).decode("utf-8")
        return {key_of(int(r["scene_id"]), int(r["im_id"]), int(r["gt_id"]))
                for r in csv.DictReader(io.StringIO(text))}

    primary = xuz_cases("xuzhenpeng_primary")
    replication = xuz_cases("xuzhenpeng_replication")
    init_rows = list(csv.DictReader(io.StringIO(git_bytes(*SRC_BRANCHES["xiyuxsh_init"]).decode("utf-8"))))
    init = {key_of(int(r["scene"]), int(r["frame"]), int(r["instance"])) for r in init_rows}

    all_keys = set(meta)
    eligible = {k for k, v in meta.items() if v["visib_fract"] >= 0.1}
    counts = {
        "annotated": len(all_keys), "eligible_visib_ge_0_1": len(eligible),
        "base_union": len(base), "after_base": len(eligible - base),
    }
    residual = eligible - base
    for name, s, short in [("history", history, "history"), ("imp2d3d", imp, "imp2d3d"),
                           ("xuzhenpeng_primary", primary, "primary"),
                           ("xuzhenpeng_replication", replication, "replication"),
                           ("xiyuxsh_init", init, "init")]:
        new = residual & s
        counts[f"new_from_{short}"] = len(new)
        residual = residual - s
        counts[f"after_{name}"] = len(residual)

    fingerprint = sha256_bytes("".join(k + "\n" for k in sorted(residual)).encode("ascii"))
    if counts != {**EXPECTED} or fingerprint != EXPECTED_FINGERPRINT:
        raise AssertionError({"counts": counts, "fingerprint": fingerprint,
                              "expected": EXPECTED, "expected_fp": EXPECTED_FINGERPRINT})
    # Record counts of the residual pool for README/report.
    from collections import Counter
    residual_meta = [meta[k] for k in sorted(residual)]
    counts["residual_scenes"] = dict(sorted(Counter(m["scene"] for m in residual_meta).items()))
    counts["residual_objects"] = dict(sorted(Counter(m["object"] for m in residual_meta).items()))
    counts["residual_images"] = len({(m["scene"], m["image"]) for m in residual_meta})
    counts["residual_high_vis"] = sum(m["visib_fract"] >= 0.85 for m in residual_meta)
    counts["residual_mid_vis"] = sum(0.5 <= m["visib_fract"] < 0.85 for m in residual_meta)
    counts["residual_low_vis"] = sum(m["visib_fract"] < 0.5 for m in residual_meta)
    counts["residual_fingerprint"] = fingerprint
    return meta, {"base_sets": base_sets, "base": base, "history": history, "imp2d3d": imp,
                  "xuzhenpeng_primary": primary, "xuzhenpeng_replication": replication,
                  "xiyuxsh_init": init}, residual, counts


def write_manifest(meta, sources, residual, counts):
    MANIFEST.mkdir(parents=True, exist_ok=True)
    all_keys = sorted(meta)
    base = sources["base"]
    flags = {name: sources[name] for name in ("history", "imp2d3d", "xuzhenpeng_primary", "xuzhenpeng_replication", "xiyuxsh_init")}
    out = MANIFEST / "exclusions.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "scene", "image", "instance", "object", "visib_fract", "valid_fraction",
                    "eligible_visib_ge_0_1", "in_base", "in_history", "in_imp2d3d",
                    "in_xuzhenpeng_primary", "in_xuzhenpeng_replication", "in_xiyuxsh_init",
                    "residual", "first_exclusion"])
        for k in all_keys:
            m = meta[k]
            if m["visib_fract"] < 0.1:
                first = "visib_fract<0.1"
            elif k in base:
                first = "base_panels"
            elif k in flags["history"]:
                first = "history"
            elif k in flags["imp2d3d"]:
                first = "imp2d3d"
            elif k in flags["xuzhenpeng_primary"]:
                first = "xuzhenpeng_primary"
            elif k in flags["xuzhenpeng_replication"]:
                first = "xuzhenpeng_replication"
            elif k in flags["xiyuxsh_init"]:
                first = "xiyuxsh_init"
            else:
                first = "residual_158"
            w.writerow([k, m["scene"], m["image"], m["instance"], m["object"],
                        f"{m['visib_fract']:.17g}", f"{m['valid_fraction']:.17g}",
                        int(m["visib_fract"] >= 0.1), int(k in base),
                        *(int(k in flags[n]) for n in ("history", "imp2d3d", "xuzhenpeng_primary", "xuzhenpeng_replication", "xiyuxsh_init")),
                        int(k in residual), first])
    res = MANIFEST / "residual_158.csv"
    with res.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "scene", "image", "instance", "object", "visib_fract", "valid_fraction", "high_visibility"])
        for k in sorted(residual):
            m = meta[k]
            w.writerow([k, m["scene"], m["image"], m["instance"], m["object"],
                        f"{m['visib_fract']:.17g}", f"{m['valid_fraction']:.17g}",
                        int(m["visib_fract"] >= 0.85)])
    (MANIFEST / "residual_158_keys.txt").write_text("".join(k + "\n" for k in sorted(residual)), encoding="ascii")

    # sources.json with hashes of every actual input used
    src_counts = {name: len(s) for name, s in sources.items() if name != "base_sets"}
    src_records = []
    for name, rows in sources["base_sets"].items():
        src_records.append({"name": name, "count": len(rows), "kind": "main/research2 split"})
    for name in ("history", "imp2d3d", "xuzhenpeng_primary", "xuzhenpeng_replication", "xiyuxsh_init"):
        p = {"name": name, "count": len(sources[name]), "kind": "prior experiment"}
        if name == "imp2d3d":
            p |= {"git_ref": SRC_BRANCHES[name][0], "git_path": SRC_BRANCHES[name][1], "git_blob": git_ref_sha_maybe(f"{SRC_BRANCHES[name][0]}:{SRC_BRANCHES[name][1]}")}
        elif name in ("xuzhenpeng_primary", "xuzhenpeng_replication", "xiyuxsh_init"):
            p |= {"git_ref": SRC_BRANCHES[name][0], "git_path": SRC_BRANCHES[name][1], "git_blob": git_ref_sha_maybe(f"{SRC_BRANCHES[name][0]}:{SRC_BRANCHES[name][1]}")}
        elif name == "history":
            p |= {"files": ["ppf_icp/results/obj2_cad_icp_screen/scene1_coarser_ppf.json", "ppf_icp/results/reliability/measurements.zip:history/instances.json"]}
        src_records.append(p)
    doc = {
        "protocol_version": "v1.2",
        "generated_note": "pre-evaluation manifest; generated by audit_splits.py",
        "base_main": "bcb7f67e9eb2ab54cf7b04686261e3ae3ba5f69b",
        "tless_root": "ppf_icp/data/tless/test_primesense",
        "all_annotated": counts["annotated"], "eligible_visib_ge_0_1": counts["eligible_visib_ge_0_1"],
        "counts": counts,
        "sources": src_records,
        "input_hashes": {
            "ppf_icp/results/reliability/measurements.zip": {"sha256": sha256_file(REL / "measurements.zip"), "bytes": (REL / "measurements.zip").stat().st_size},
            "ppf_icp/results/research2/evidence.zip": {"sha256": sha256_file(R2 / "evidence.zip"), "bytes": (R2 / "evidence.zip").stat().st_size},
        },
        "fingerprint_rule": "sorted ASCII key + LF per key; SHA-256",
        "residual_158_fingerprint": counts["residual_fingerprint"],
        "source_git_commits": {name: git_ref_sha(ref) for name, (ref, _) in SRC_BRANCHES.items()},
    }
    (MANIFEST / "sources.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return out, res


def git_ref_sha_maybe(revision):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", revision], text=True).strip()
    except subprocess.CalledProcessError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()
    meta, sources, residual, counts = load_sources()
    print(json.dumps(counts, indent=2, ensure_ascii=False))
    if args.write_manifest:
        write_manifest(meta, sources, residual, counts)
        print("wrote manifest to", MANIFEST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
