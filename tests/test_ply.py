import json
from pathlib import Path

import numpy as np

from ppf_icp.ply import read_ply_vertices

ROOT = Path(__file__).resolve().parents[1]


def test_binary_eval_ply_is_finite_and_inside_official_bounds():
    for oid in (1, 2, 3, 10, 30):
        pts = read_ply_vertices(ROOT / f"data/tless/models_eval/obj_{oid:06d}.ply")
        info = json.loads((ROOT / "data/tless/models_cad/models_info.json").read_text())[str(oid)]
        lo = np.array([info[k] for k in ("min_x", "min_y", "min_z")])
        hi = lo + np.array([info[k] for k in ("size_x", "size_y", "size_z")])
        assert pts.shape[1] == 3 and len(pts) > 1000
        assert np.isfinite(pts).all()
        assert (pts.min(axis=0) >= lo - 1.0).all()
        assert (pts.max(axis=0) <= hi + 1.0).all()


def test_ascii_cad_vertices_and_normals_match_info():
    pts = read_ply_vertices(
        ROOT / "data/tless/models_cad/obj_000010.ply", ("x", "y", "z", "nx", "ny", "nz")
    )
    info = json.loads((ROOT / "data/tless/models_cad/models_info.json").read_text())["10"]
    lo = np.array([info[k] for k in ("min_x", "min_y", "min_z")])
    hi = lo + np.array([info[k] for k in ("size_x", "size_y", "size_z")])
    assert np.isfinite(pts).all()
    np.testing.assert_allclose(pts[:, :3].min(0), lo, atol=2e-3)
    np.testing.assert_allclose(pts[:, :3].max(0), hi, atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(pts[:, 3:], axis=1), 1.0, atol=1e-4)
