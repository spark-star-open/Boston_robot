#!/usr/bin/env python3
"""Replay the fixed Research2 C pipeline from the pre-existing caches.

Reads:
  * ppf_icp/results/reliability/measurements.zip
  * ppf_icp/results/research2/evidence.zip
Writes (only when --write is given):
  * research/pose_trust/eval/panel_C_scores.csv
  * research/pose_trust/eval/replay_summary.json

No original results are modified.  The script stops on the first mismatch
between reconstructed choices/scores and archived C outcomes (protocol §4).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from confidence import FROZEN_TAU, WEIGHTS, choose_from_kept, observable_signals, weighted_score

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research" / "pose_trust"
REL = ROOT / "ppf_icp/results/reliability"
R2 = ROOT / "ppf_icp/results/research2"
PANELS = ("dev", "test", "confirm", "holdout", "expand")
MEASURE_PREFIX = {"dev": "measure/", "test": "measure/", "confirm": "confirm/measure/",
                  "holdout": "holdout/measure/", "expand": "cache/expand/measure/"}
EXPECTED_EVAL = {"test": (480, 465, 230), "confirm": (400, 390, 233),
                 "holdout": (304, 300, 197), "expand": (4901, 4809, 3037)}
EXPECTED_PHASES = {"test": (448, 17, 15), "confirm": (362, 28, 10),
                   "holdout": (296, 4, 4), "expand": (4604, 205, 92)}
DEV_EXPECTED = (100, 99, 52, 93, 6, 1)


def _csv(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


def _measure(zrel, z2, panel, key):
    prefix = MEASURE_PREFIX[panel]
    base = f"{prefix}mesh75-s2r5vox/visible/{key}.json"
    if panel == "expand":
        return json.loads(z2.read(base))
    return json.loads(zrel.read(base))


def build(verbose=True):
    zrel = zipfile.ZipFile(REL / "measurements.zip")
    z2 = zipfile.ZipFile(R2 / "evidence.zip")
    rows = []
    mismatches = []
    counts = {}
    for panel in PANELS:
        outcomes = _csv(z2, f"run/progress/{panel}/outcomes.csv")
        C = sorted((r for r in outcomes if r["arm"] == "C"), key=lambda r: r["key"])
        B = {r["key"]: r for r in outcomes if r["arm"] == "B"}
        if len({r["key"] for r in C}) != len(C):
            raise AssertionError(f"duplicate C rows in {panel}")
        panel_counts = {"n": len(C), "outputs": 0, "hits": 0, "post": 0, "pre": 0, "empty": 0,
                        "scores_reconstructed": 0}
        for row in C:
            key = row["key"]
            rec = _measure(zrel, z2, panel, key)
            cand = rec["candidates"]
            kept = [int(x) - 1 for x in row["kept"].split("/") if x]
            if row["rank"]:
                panel_counts["outputs"] += 1
                panel_counts["hits"] += int(row["hit"])
                # The archived kept list must be stable arg-sort top-5 of initial scores.
                s0 = np.array([weighted_score(c["poses"]["pre"]["features"]) for c in cand])
                expected_kept = sorted(np.argsort(-s0, kind="stable")[:5].tolist())
                if kept != expected_kept:
                    mismatches.append((panel, key, "kept", kept, expected_kept))
                chosen = choose_from_kept(cand, kept)
                exp_stage = "post" if chosen["stage"] == "post" else "pre"
                if row["stage"] != exp_stage or int(row["rank"]) != chosen["rank0"] + 1:
                    mismatches.append((panel, key, "choice", chosen, row["stage"], row["rank"]))
                pose = cand[chosen["rank0"]]["poses"]["robust" if exp_stage == "post" else "pre"]
                if abs(float(pose["error"]) - float(row["mssd"])) > 1e-9:
                    mismatches.append((panel, key, "mssd", pose["error"], row["mssd"]))
                if int(float(pose["error"]) < 0.1 * float(row["diameter"])) != int(row["hit"]):
                    mismatches.append((panel, key, "hit", pose["error"], row["hit"]))
                panel_counts[exp_stage] += 1
                panel_counts["scores_reconstructed"] += 1
                sig = observable_signals(cand, kept)
                b = B.get(key)
                agree = None
                if b is not None and b["rank"]:
                    agree = int(b["rank"] == row["rank"] and b["stage"] == row["stage"])
                rows.append({
                    "key": key, "panel": panel, "scene": int(row["scene"]),
                    "object": int(row["object"]), "visibility": float(row["visible"]),
                    "valid_fraction": float(row["valid"]), "diameter": float(row["diameter"]),
                    "output": 1, "rank": int(row["rank"]), "stage": row["stage"],
                    "mssd": float(row["mssd"]), "hit": int(row["hit"]),
                    "score_final": sig["score_final"],
                    "initial_best": sig["initial_best"], "initial_margin": sig["initial_margin"],
                    "final_margin": sig["final_margin"], "rule_agreement": agree,
                    "n_candidates": sig["n_candidates"], "kept": row["kept"],
                })
            else:
                panel_counts["empty"] += 1
                if cand:
                    mismatches.append((panel, key, "empty-but-candidates", len(cand)))
                rows.append({
                    "key": key, "panel": panel, "scene": int(row["scene"]),
                    "object": int(row["object"]), "visibility": float(row["visible"]),
                    "valid_fraction": float(row["valid"]), "diameter": float(row["diameter"]),
                    "output": 0, "rank": "", "stage": "", "mssd": "",
                    "hit": int(row["hit"]), "score_final": "",
                    "initial_best": "", "initial_margin": "", "final_margin": "",
                    "rule_agreement": "", "n_candidates": len(cand), "kept": "",
                })
        counts[panel] = panel_counts
        if panel in EXPECTED_EVAL:
            exp = EXPECTED_EVAL[panel]
            if (panel_counts["n"], panel_counts["outputs"], panel_counts["hits"]) != exp:
                raise AssertionError(f"{panel}: {panel_counts} != {exp}")
    # Detailed phase/empty assertions (the total 5710 post + 254 pre + 121 empty is the protocol check).
    for panel, exp in EXPECTED_PHASES.items():
        got = (counts[panel]["post"], counts[panel]["pre"], counts[panel]["empty"])
        if got != exp:
            raise AssertionError((panel, got, exp))
    dd = counts["dev"]
    if (dd["n"], dd["outputs"], dd["hits"], dd["post"], dd["pre"], dd["empty"]) != DEV_EXPECTED:
        raise AssertionError(("dev", dd, DEV_EXPECTED))
    if sum(counts[p]["post"] for p in EXPECTED_EVAL) != 5710 or sum(counts[p]["pre"] for p in EXPECTED_EVAL) != 254 or sum(counts[p]["empty"] for p in EXPECTED_EVAL) != 121:
        raise AssertionError("phase totals not 5710/254/121")
    if mismatches:
        raise AssertionError(f"{len(mismatches)} replay mismatches; first: {mismatches[:3]}")
    evalrows = [r for r in rows if r["panel"] != "dev"]
    devrows = [r for r in rows if r["panel"] == "dev"]
    dev_scores = [float(r["score_final"]) for r in devrows if r["output"]]
    median = float(np.median(dev_scores))
    if not math.isclose(median, FROZEN_TAU, rel_tol=0, abs_tol=1e-15):
        raise AssertionError((median, FROZEN_TAU))
    summary = {
        "protocol_version": "v1.2", "panels": counts,
        "eval_n": len(evalrows), "eval_outputs": sum(r["output"] for r in evalrows),
        "eval_hits": sum(r["hit"] for r in evalrows),
        "eval_post": sum(1 for r in evalrows if r["stage"] == "post"),
        "eval_pre": sum(1 for r in evalrows if r["stage"] == "pre"),
        "eval_empty": sum(1 for r in evalrows if not r["output"]),
        "dev_n": len(devrows), "dev_outputs": sum(r["output"] for r in devrows),
        "dev_hits": sum(r["hit"] for r in devrows),
        "dev_median_final_score": median, "frozen_tau": FROZEN_TAU,
        "mismatches": len(mismatches),
        "input_sha256": {
            "measurements.zip": hashlib.sha256((REL / "measurements.zip").read_bytes()).hexdigest(),
            "evidence.zip": hashlib.sha256((R2 / "evidence.zip").read_bytes()).hexdigest(),
        },
    }
    if verbose:
        print(json.dumps(summary, indent=2))
    return rows, summary


def write(rows, summary):
    out = RESEARCH / "eval"
    out.mkdir(parents=True, exist_ok=True)
    fields = ["key", "panel", "scene", "object", "visibility", "valid_fraction", "diameter",
              "output", "rank", "stage", "mssd", "hit", "score_final", "initial_best",
              "initial_margin", "final_margin", "rule_agreement", "n_candidates", "kept"]
    with (out / "panel_C_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rows, summary = build()
    if args.write:
        write(rows, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
