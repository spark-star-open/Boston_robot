"""Export a self-contained analysis page, chart table and paired comparisons."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ["raw","median","surface"]


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report(source, sample):
    with (source/"trials.csv").open() as f:
        rows=list(csv.DictReader(f))
    poses=np.load(source/"poses.npz")["camera_from_model"]
    assert len(poses)==len(rows)
    cases=json.loads((sample/"cases.json").read_text(encoding="utf8"))
    records={c["case"]:c for c in cases}
    pairs=defaultdict(dict)
    cells=defaultdict(list)
    for i,r in enumerate(rows):
        a,b=int(r["start_deg"]),int(r["start_mm"])
        key=(r["case"],int(r["direction"]),a,b,r["mask"])
        assert r["method"] not in pairs[key]
        pairs[key][r["method"]]=i
        cells[(r["mask"],a,b,r["method"])].append(r)
    summary=[]
    for (mask,a,b,m),group in sorted(cells.items()):
        summary.append(dict(mask=mask,start_deg=a,start_mm=b,method=m,n=len(group),
          rejected=sum(1-int(r["fitted"]) for r in group),
          pass_5=sum(int(r["pass_5"]) for r in group),
          pass_10=sum(int(r["pass_10"]) for r in group)))
    write_csv(source/"grid.csv",summary)
    # The browser needs only small integer flags for the full grid.
    blocks=[]
    detail={}
    for (tag,rep,a,b,mask),ix in pairs.items():
        assert set(ix)==set(METHODS)
        seq=[ix[k] for k in METHODS]
        flags=[-1 if not int(rows[i]["fitted"]) else int(rows[i]["pass_10"])+int(rows[i]["pass_5"]) for i in seq]
        blocks.append([records[tag]["obj"],int(records[tag]["group"]=="clear"),a,b,int(mask=="wide"),*flags])
        # One representative direction per view at the two test offsets for the 3D inspector.
        if rep==0 and a==5 and b in (10,20):
            with np.load(sample/(tag+".npz")) as pack:
                item=detail.setdefault(tag,dict(gt=pack["truth"][:3].round(7).tolist(),
                     obs=[pack[k].round(2).tolist() for k in ("clean","wide")],meta=records[tag]))
            results=[]
            for j in seq:
                r=rows[j]
                results.append([int(r["kept"]),*[round(float(r[k]),3) if int(r["fitted"]) else None
                    for k in ("final_deg","final_mm")],poses[j,1].round(7).tolist() if int(r["fitted"]) else None])
            item[mask+str(b)]=[poses[seq[0],0].round(7).tolist(),results]
    models={str(x["meta"]["obj"]):None for x in detail.values()}
    for obj in models:
        models[obj]=np.load(sample/f"cad{obj}.npy")[::3].round(2).tolist()
    template=(ROOT/"viewer.html.in").read_text(encoding="utf8")
    data=json.dumps(dict(grid=blocks,details=detail,models=models),separators=(",",":"),allow_nan=False)
    (source/"index.html").write_text(template.replace("/*DATA*/",data),encoding="utf8")
    print(f"{len(rows)} trials, {len(detail)} observations, {len(summary)} cells")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=ROOT/"rerun")
    p.add_argument("--sample",type=Path,default=ROOT/"sample")
    cfg=p.parse_args()
    report(cfg.results,cfg.sample)
