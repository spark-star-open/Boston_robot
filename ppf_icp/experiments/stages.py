"""Cached 3-step probes and independent 17-step continuations for T-LESS."""

import argparse
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from diversity import select_diverse
from evaluate import data
from sampling import OUT, frame, model_info, points, read, write

from ppf_icp.registration import _cloud
from ppf_icp.verification import Verifier
from ppf_icp.visibility import refine_visible

RUN = Path(os.getenv("NEXT_ROOT", "results/research2"))
CFG = "mesh75-s2r5vox"
WEIGHTS = (0.6, 0.2, 0.1, 0.1)
PANELS = ("dev", "test", "confirm", "holdout", "fresh", "expand")


def folder(panel):
    if panel not in PANELS:
        raise ValueError(panel)
    return OUT if panel in ("test", "dev") else OUT / panel


def inputs(panel):
    return read(folder(panel) / "splits.json")["dev" if panel == "dev" else "test"]


def measurement(panel, row):
    rec = read(folder(panel) / "measure" / CFG / "visible" / (row["key"] + ".json"))
    if (
        rec["row"] != row
        or rec["config"] != CFG
        or rec["limit"] != 20
        or len(rec["candidates"]) > 20
    ):
        raise ValueError(f"Bad measurement {row['key']}")
    return rec


def score(p):
    return float(np.dot(p["features"], WEIGHTS))


def first_stage(rec, k, strength):
    pre = [x["poses"]["pre"] for x in rec["candidates"]]
    return sorted(
        select_diverse(
            [p["pose"] for p in pre],
            [score(p) for p in pre],
            model_info()[str(rec["row"]["o"])],
            k,
            strength,
        )
    )


def finalists(initial, probe, beta, k=4):
    if initial.keys() != probe.keys() or k < 1 or not np.isfinite(beta) or beta < 0:
        raise ValueError("Need matching ranks, positive k and finite nonnegative beta")

    def order(i):
        return (-(probe[i] + beta * (probe[i] - initial[i])), i)

    return sorted(sorted(initial, key=order)[:k])


def prune(rec, trace, strength, beta):
    first = first_stage(rec, 10, strength)
    init = {i: score(rec["candidates"][i]["poses"]["pre"]) for i in first}
    trial = {i: score(trace[str(i)]) for i in first}
    return finalists(init, trial, beta)


class Sample:
    def __init__(self, row):
        _, self.metric, self.diameter, self.dense, self.normals = data(row["o"])
        self.depth, self.mask, self.K, self.truth = frame(row)
        self.scene = points(self.depth, self.mask, self.K, "s2r5vox")
        self.sn = np.asarray(_cloud(self.scene, 5.0, 30, scene=True).normals).copy()
        self.check = Verifier(
            self.dense, self.scene, self.depth, self.mask, self.K, self.diameter
        )

    def refine(self, initial, steps, occ=0.0, mode="robust", effect="both"):
        args = (
            self.dense[:4000],
            self.normals[:4000],
            self.scene,
            self.sn,
            np.asarray(initial),
            self.K,
            self.depth.shape,
            mode,
        )
        start = perf_counter()
        if occ:
            from ppf_icp.occlusion import refine_occluded

            p = refine_occluded(
                *args,
                depth=self.depth,
                mask=self.mask,
                diameter=self.diameter,
                iterations=steps,
                start_iteration=20 - steps,
                strength=occ,
                effect=effect,
            )
        else:
            p = refine_visible(*args, iterations=steps)
        elapsed = perf_counter() - start
        start = perf_counter()
        f = self.check.features(p)
        scoring = perf_counter() - start
        return {
            "pose": p.tolist(),
            "features": f,
            "seconds": elapsed,
            "score_seconds": scoring,
            "error": self.metric(p, self.truth),
            "translation": float(np.linalg.norm(p[:3, 3] - self.truth[:3, 3])),
        }


def process(job):
    panel, row, phase, strength, beta, levels = job
    name = row["key"] + ".json"
    target = RUN / phase / name
    if target.exists():
        existing = read(target)
        if phase == "trace3":
            cached = measurement(panel, row)
            required = set(first_stage(cached, 10, 0)) | set(
                first_stage(cached, 10, strength)
            )
            if set(existing) != set(map(str, required)):
                raise ValueError(f"Incompatible probe ranks {target}")
        elif (
            existing["diversity"] != strength
            or existing["beta"] != beta
            or (phase != "grid" and existing["strength"] != levels[0])
        ):
            raise ValueError(f"Incompatible cached stage {target}")
        return
    rec = measurement(panel, row)
    cs = rec["candidates"]
    sample = Sample(row) if cs else None
    if phase == "trace3":
        ranks = set(first_stage(rec, 10, 0)) | set(first_stage(rec, 10, strength))
        if sample is None:
            write(target, {})
            return
        probes = {
            str(i): sample.refine(cs[i]["poses"]["pre"]["pose"], 3)
            for i in sorted(ranks)
        }
        write(target, probes)
        return
    probes = read(RUN / "trace3" / name)
    finals = prune(rec, probes, strength, beta)
    sub = first_stage(rec, 5, 0)
    out = {"beta": beta, "diversity": strength, "finals": finals, "score5": sub}

    def run(ids, start, s):
        if sample is None:
            return {}
        return {
            str(i): sample.refine(
                probes[str(i)]["pose"] if start else cs[i]["poses"]["pre"]["pose"],
                20 - start,
                s,
            )
            for i in ids
        }

    if phase == "finish":
        out["E"] = run(finals, 3, 0)
        out["F"] = run(finals, 3, levels[0])
        out["strength"] = levels[0]
    elif phase == "solo":
        out["O"] = run(sub, 0, levels[0])
        out["strength"] = levels[0]
    elif phase == "grid":
        if panel != "dev":
            raise ValueError("Development only")
        for s in levels:
            out[str(s)] = run(finals, 3, s)
    else:
        raise ValueError(phase)
    write(target, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["trace3", "grid", "finish", "solo"])
    parser.add_argument("panels", choices=PANELS, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    strength = read(RUN / "diversity/lock.json")["strength"]
    beta = 0 if a.phase == "trace3" else read(RUN / "progress/beta.json")["beta"]
    levels = (
        [0.5, 1.0]
        if a.phase in ("trace3", "grid")
        else [read(RUN / "progress/lock.json")["strength"]]
    )
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for panel in a.panels:
            rows = sorted(inputs(panel), key=lambda r: r["o"])
            jobs = [(panel, r, a.phase, strength, beta, levels) for r in rows]
            t = perf_counter()
            for n, _ in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
                if n % 50 == 0 or n == len(jobs):
                    print(
                        panel,
                        a.phase,
                        n,
                        len(jobs),
                        round(perf_counter() - t, 2),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
