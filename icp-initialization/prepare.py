"""Prepare a small, deterministic study set directly from BOP T-LESS files."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import trimesh

ROOT = Path(__file__).resolve().parent
SCENES = {18: (3,7,19), 21: (8,10,13), 22: (8,10,14)}


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def prepare(base, out):
    out.mkdir(parents=True, exist_ok=True)
    catalog = read(base / "models_cad/models_info.json")
    records = []
    for obj, scenes in SCENES.items():
        meta = catalog[str(obj)]
        assert not (meta.get("symmetries_discrete") or meta.get("symmetries_continuous"))
        mesh = trimesh.load_mesh(base / "models_cad" / f"obj_{obj:06}.ply", process=False)
        model, _ = trimesh.sample.sample_surface(mesh, 4096, seed=3400+obj)
        np.save(out / f"cad{obj}.npy", model)
        for scene in scenes:
            path = base / "test_primesense" / f"{scene:06}"
            info = read(path / "scene_gt_info.json")
            truth = read(path / "scene_gt.json")
            cameras = read(path / "scene_camera.json")
            pools = {"partial": [], "clear": []}
            for f in sorted(truth, key=int):
                for idx, ann in enumerate(truth[f]):
                    v = info[f][idx]["visib_fract"]
                    if ann["obj_id"] == obj and v >= .4:
                        pools["clear" if v >= .8 else "partial"].append((f, idx, v))
            for group, pool in pools.items():
                if len(pool) < 2:
                    raise ValueError(f"Not enough cases for {obj}/{scene}/{group}")
                # Select the 1/4 and 3/4 positions in frame order, without seeing results.
                for pos in (len(pool)//4, 3*len(pool)//4):
                    f, idx, v = pool[pos]
                    tag = f"o{obj}_s{scene:02}_f{int(f):04}_i{idx:02}"
                    gt = truth[f][idx]
                    T = np.eye(4)
                    T[:3,:3] = np.reshape(gt["cam_R_m2c"], (3,3))
                    T[:3,3] = gt["cam_t_m2c"]
                    K = np.reshape(cameras[f]["cam_K"], (3,3))
                    z = np.asarray(Image.open(path / "depth" / f"{int(f):06}.png"), float)
                    z *= cameras[f]["depth_scale"]
                    mask = Image.open(path / "mask_visib" / f"{int(f):06}_{idx:06}.png").convert("L")
                    # 7x7 square expansion adds up to 3 pixels along each image axis.
                    y,x = np.where((np.asarray(mask.filter(ImageFilter.MaxFilter(7))) > 0) & (z > 0))
                    rays = np.column_stack([x,y,np.ones(len(y))]) @ np.linalg.inv(K).T
                    pts = rays * z[y,x,None]
                    clean = (np.asarray(mask)[y,x] > 0)
                    if clean.sum() < 100:
                        raise ValueError(f"Too few depth pixels for {tag}")
                    # Shared random priorities keep draws comparable between the masks.
                    order = np.random.default_rng(9700+len(records)).permutation(len(pts))
                    normal = pts[order[clean[order]][:512]]
                    wide = pts[order[:512]]
                    np.savez_compressed(out / f"{tag}.npz", clean=normal, wide=wide, truth=T, K=K)
                    records.append(dict(case=tag, obj=obj, scene=scene, frame=int(f), instance=idx,
                        visibility=v, group=group, diameter_mm=meta["diameter"],
                        added_fraction=1-float(clean[order[:512]].mean())))
    (out / "cases.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    print(len(records),"instances prepared")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path,help="T-LESS directory containing models_cad and test_primesense")
    parser.add_argument("--out",type=Path,default=ROOT/"sample")
    a=parser.parse_args()
    prepare(a.dataset,a.out)
