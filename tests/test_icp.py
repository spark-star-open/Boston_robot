import numpy as np

from ppf_icp.geometry import as_homogeneous, rotation_about_axis, split_homogeneous, transform_points
from ppf_icp.icp import kabsch, run_icp


def test_kabsch_recovers_exact_rigid_transform():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(40, 3))
    R = rotation_about_axis(np.array([0.2, 0.5, -0.3]), 0.8)
    t = np.array([4.0, -7.0, 12.0])
    T = as_homogeneous(R, t)
    recovered = kabsch(src, transform_points(src, T))
    np.testing.assert_allclose(recovered, T, atol=1e-10)


def test_plain_icp_improves_a_small_rigid_perturbation():
    rng = np.random.default_rng(1)
    theta, phi = np.linspace(0, 2 * np.pi, 80, endpoint=False), np.linspace(-1, 1, 40)
    th, ph = np.meshgrid(theta, phi)
    th, ph = th.ravel(), ph.ravel()
    # An asymmetric ellipsoidal shell: enough geometric constraints in 6D.
    pts = np.column_stack([
        20 * np.cos(ph) * np.cos(th),
        16 * np.cos(ph) * np.sin(th),
        12 * np.sin(ph),
    ])
    T_true = as_homogeneous(rotation_about_axis(np.array([0.0, 1.0, 0.0]), 0.3), [3, 5, 700])
    observed = transform_points(pts, T_true)
    T0 = as_homogeneous(rotation_about_axis(np.array([0.0, 1.0, 0.0]), 0.05), [6, 2, 705])
    res = run_icp(pts, observed, T0, variant="plain", max_iter=30)
    d0 = np.linalg.norm(transform_points(pts, T0) - observed, axis=1).mean()
    df = np.linalg.norm(transform_points(pts, res.poses[-1]) - observed, axis=1).mean()
    assert df < d0 * 0.05
    assert res.poses.shape == (res.steps + 1, 4, 4)
    assert len(res.rms_mm) == len(res.poses)
    assert np.isfinite(res.rms_mm).all() and res.rms_mm[-1] <= res.rms_mm[0] + 1e-8


def test_trimmed_icp_runs_and_improves_residual():
    rng = np.random.default_rng(2)
    pts = rng.normal(size=(150, 3)) * np.array([20, 10, 8])
    T_true = as_homogeneous(rotation_about_axis(np.array([0, 0, 1.0]), 0.2), [0, 0, 600])
    observed = transform_points(pts, T_true)
    T0 = as_homogeneous(rotation_about_axis(np.array([0, 0, 1.0]), 0.06), [2, -2, 605])
    res = run_icp(pts, observed, T0, variant="trimmed", max_iter=25, trim_fraction=0.7)
    assert res.variant == "trimmed"
    assert res.trim_rms_mm[-1] < res.trim_rms_mm[0]
    assert np.isfinite(res.poses).all()
