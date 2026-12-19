"""A per-candidate trail for every case flipped between Joint5 and the combined method."""

from diagnose import save_csv
from panel_audit import table
from sampling import read
from stages import RUN, first_stage, inputs, measurement, score


def collect():
    cfg = read(RUN / "progress/lock.json")
    raw = table(RUN / "progress/test/outcomes.csv")
    groups = {a: {r["key"]: r for r in raw if r["arm"] == a} for a in ("C", "E", "F")}
    summaries = []
    records = []
    for row in sorted(inputs("test"), key=lambda r: r["key"]):
        key = row["key"]
        c, e, f = (groups[a][key] for a in ("C", "E", "F"))
        if c["hit"] == f["hit"]:
            continue
        rec = measurement("test", row)
        trace = read(RUN / "trace3" / (key + ".json"))
        result = read(RUN / "finish" / (key + ".json"))
        trial = first_stage(rec, 10, cfg["diversity"])
        ids = result["finals"]
        w = cfg["beta"]
        summaries.append(
            {
                "key": key,
                "object": row["o"],
                "visibility": row["v"],
                "threshold": 0.1 * rec["diameter"],
                "category": c["category"],
                "change": "gained" if c["hit"] == "0" else "lost",
                "C_rank": c["rank"],
                "E_rank": e["rank"],
                "F_rank": f["rank"],
                "C_error": c["mssd"],
                "E_error": e["mssd"],
                "F_error": f["mssd"],
                "C_stage": c["stage"],
                "E_stage": e["stage"],
                "F_stage": f["stage"],
            }
        )
        for i, item in enumerate(rec["candidates"]):
            p = item["poses"]["pre"]
            q = trace[str(i)] if i in trial else None
            z = result["F"][str(i)] if i in ids else None
            records.append(
                {
                    "key": key,
                    "rank": i + 1,
                    "votes": item["votes"],
                    "C_kept": int(str(i + 1) in c["kept"].split("/")),
                    "trial": int(i in trial),
                    "kept": int(i in ids),
                    "s0": score(p),
                    "s3": score(q) if q else None,
                    "potential": score(q) + w * (score(q) - score(p)) if q else None,
                    "s20": score(z) if z else None,
                    "mssd0": p["error"],
                    "mssd3": q["error"] if q else None,
                    "mssd20": z["error"] if z else None,
                    "rollback": int(str(i + 1) == f["rank"] and f["stage"] == "pre"),
                }
            )
    save_csv(RUN / "progress/test/flips.csv", summaries)
    save_csv(RUN / "progress/test/trails.csv", records)
    return summaries, records


if __name__ == "__main__":
    collect()
