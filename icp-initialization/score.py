"""Audit the trial log and evaluate full BOP model vertices for objects without annotated symmetries."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def write(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def score(folder, sample, dataset):
    cases={r["case"]:r for r in json.loads((sample/"cases.json").read_text(encoding="utf8"))}
    if dataset:
        import trimesh
        base=dataset/"models_eval"
        meta=json.loads((base/"models_info.json").read_text(encoding="utf8"))
        for obj in {r["obj"] for r in cases.values()}:
            data=meta[str(obj)]
            if data.get("symmetries_discrete") or data.get("symmetries_continuous"):
                raise ValueError("Identity-only scoring requires no annotated symmetries")
            assert all(abs(r["diameter_mm"]-data["diameter"])<1e-6 for r in cases.values() if r["obj"]==obj)
            mesh=trimesh.load_mesh(base/f"obj_{obj:06}.ply",process=False)
            np.save(sample/f"eval{obj}.npy",np.asarray(mesh.vertices))
    points={k:np.load(sample/f"eval{k}.npy") for k in {r["obj"] for r in cases.values()}}
    truth={}
    for tag in cases:
        with np.load(sample/(tag+".npz")) as d:
            truth[tag]=d["truth"][:3]
    T=np.load(folder/"poses.npz")["camera_from_model"]
    with (folder/"trials.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert T.shape==(len(rows),2,3,4)
    seen=set()
    starts={}
    groups=defaultdict(list)
    scored=[]
    for i,r in enumerate(rows):
        obs=r["case"]
        key=(obs,r["direction"],r["start_deg"],r["start_mm"])
        unique=key+(r["mask"],r["method"])
        assert unique not in seen
        seen.add(unique)
        init,est=T[i]
        assert np.array_equal(starts.setdefault(key,init),init)
        gt=truth[obs]
        assert abs(np.linalg.norm(init[:,3]-gt[:,3])-int(r["start_mm"]))<1e-5
        assert abs((np.trace(init[:,:3]@gt[:,:3].T)-1)/2-np.cos(np.deg2rad(int(r["start_deg"]))))<1e-5
        valid=bool(int(r["fitted"]))
        assert valid==(int(r["kept"])>=30)
        assert valid==bool(np.isfinite(est).all())
        add=mssd=None
        if valid:
            assert abs(np.linalg.det(est[:,:3])-1)<1e-5
            assert abs(float(r["final_mm"])-np.linalg.norm(est[:,3]-gt[:,3]))<1e-5
            for v in (5,10):
                assert int(r[f"pass_{v}"])==int(max(float(r["final_deg"]),float(r["final_mm"]))<=v)
            delta=est-gt
            diff=points[int(r["obj"])]@delta[:,:3].T+delta[:,3]
            err=np.sqrt(np.einsum("ij,ij->i",diff,diff))
            add=float(err.mean())
            mssd=float(err.max())
        limit=cases[obs]["diameter_mm"]*.1
        item=dict(**r,add_mm=add,mssd_mm=mssd,pass_add=int(valid and add<limit),
                  pass_mssd=int(valid and mssd<limit))
        scored.append(item)
        groups[(r["mask"],r["start_deg"],r["start_mm"],r["method"])].append(item)
    assert len(rows)==len(starts)*6==len({r["case"] for r in rows})*438
    summary=[]
    for (mask,a,b,m),g in groups.items():
        counts={k:sum(int(y[k]) for y in g) for k in ("pass_5","pass_10","pass_add","pass_mssd")}
        summary.append(dict(mask=mask,start_deg=a,start_mm=b,method=m,n=len(g),
                            rejected=sum(1-int(y["fitted"]) for y in g),**counts))
    write(folder/"scored.csv",scored)
    write(folder/"summary.csv",summary)
    print(f"{len(rows)} distinct trials, {len(starts)} paired starts, {len(summary)} conditions.")
    for row in summary:
        if row["start_deg"]=="5" and row["start_mm"] in ("10","20"):
            print(*row.values())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,help="Regenerate eval vertices from the original models_eval directory")
    p.add_argument("--sample",type=Path,default=ROOT/"sample")
    p.add_argument("--results",type=Path,default=ROOT/"rerun")
    a=p.parse_args()
    score(a.results,a.sample,a.dataset)
