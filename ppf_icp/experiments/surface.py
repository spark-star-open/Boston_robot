"""Deterministic area-weighted CAD samples, independent of vertex density."""

import numpy as np


def sample_surface(mesh, count=20000, *, seed=261211):
    vertices = np.asarray(mesh.vertices)
    triangles = vertices[np.asarray(mesh.triangles)]
    a, b, c = np.moveaxis(triangles, 1, 0)
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(area), size=count, p=area / area.sum())
    u, v = rng.random((2, count, 1))
    u = np.sqrt(u)
    xyz = (1 - u) * a[idx] + u * ((1 - v) * b[idx] + v * c[idx])
    return xyz, cross[idx] / area[idx, None]
