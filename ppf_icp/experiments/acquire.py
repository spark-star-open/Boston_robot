"""Bounded parallel PPF training jobs with append-only logs and safe restart."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from sampling import OUT, acquire, read

BASIC = [(4, "raw")]
DENSE = [(s, method) for method in ("raw", "sor", "vox") for s in (4, 2, 1)]
GRID = {5: DENSE, 3: DENSE[:3], 10: DENSE[:3]}


def run(job, deadline, timeout):
    name, o, step, radius, profile = job
    tag = f"{name}_m{step}_r{radius}_o{o}_{profile}"
    remaining = deadline - time.time()
    if remaining < 5:
        return "deadline"
    start = time.time()
    log = OUT / "log" / (tag + ".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    print(time.ctime(), tag, "start", flush=True)
    with log.open("a") as file:
        try:
            p = subprocess.run(
                [sys.executable, "-u", __file__, "--child", *map(str, job)],
                check=False,
                stdout=file,
                stderr=subprocess.STDOUT,
                timeout=min(timeout, remaining),
            )
            status = str(p.returncode)
        except subprocess.TimeoutExpired:
            status = "timeout"
    print(time.ctime(), tag, status, round(time.time() - start, 1), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", nargs=5)
    parser.add_argument(
        "--deadline", type=float, default=float(os.getenv("DEADLINE", "inf"))
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--split", choices=["test", "dev", "debug"], default="dev")
    parser.add_argument("--objects", type=int, nargs="+")
    parser.add_argument("--steps", nargs="+", default=["75"])
    parser.add_argument("--radii", nargs="+", type=int, default=[5])
    parser.add_argument("--profile", default="grid")
    args = parser.parse_args()
    splits = read(OUT / "splits.json")
    if args.child:
        name, o, step, radius, profile = args.child
        options = {"base": BASIC, "grid": GRID[int(radius)], "dense": DENSE}
        settings = (
            options[profile]
            if profile in options
            else [(int(x[0]), x[1:]) for x in profile.split(",")]
        )
        acquire(splits[name], int(o), step, int(radius), settings)
        return
    objects = args.objects or sorted({row["o"] for row in splits[args.split]})
    jobs = [
        (args.split, o, m, r, args.profile)
        for m in args.steps
        for r in args.radii
        for o in objects
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        states = list(pool.map(lambda job: run(job, args.deadline, args.timeout), jobs))
    if any(state != "0" for state in states):
        sys.exit(1)


if __name__ == "__main__":
    main()
