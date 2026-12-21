import numpy as np

from ppf_icp.geometry import (
    as_homogeneous,
    invert_homogeneous,
    is_valid_rotation,
    project_points,
    relative_pose_error,
    rotation_about_axis,
    transform_points,
)


def test_rotation_about_axis():
    R = rotation_about_axis(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    assert is_valid_rotation(R)
    np.testing.assert_allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)


def test_inverse_and_relative_error():
    R = rotation_about_axis(np.array([1.0, 2.0, 3.0]), 0.4)
    T = as_homogeneous(R, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(invert_homogeneous(T) @ T, np.eye(4), atol=1e-12)
    re, te = relative_pose_error(T, T)
    assert abs(re) < 1e-10 and te < 1e-10


def test_projection_uses_pinhole_intrinsics():
    K = np.array([[100.0, 0, 50.0], [0, 120.0, 40.0], [0, 0, 1.0]])
    pts = np.array([[10.0, -6.0, 200.0], [0.0, 0.0, 100.0]])
    uv = project_points(pts, K, np.eye(4))
    np.testing.assert_allclose(uv, [[55.0, 36.4], [50.0, 40.0]])
