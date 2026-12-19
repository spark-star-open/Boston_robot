import numpy as np
import pytest

from ppf_icp.geometry import depth_to_points, transform_points


def test_backprojection_applies_bop_scale_and_intrinsics():
    depth = np.array([[100, 0], [200, 300]], dtype=np.uint16)
    K = np.array([[2, 0, 1], [0, 4, 0], [0, 0, 1]])
    points = depth_to_points(depth, K, depth_scale=0.5)
    np.testing.assert_allclose(points, [[-25, 0, 50], [-50, 25, 100], [0, 37.5, 150]])


def test_stride_depth_filtering_and_invalid_values():
    depth = np.array([[0, 200, 50], [30, 40, 50], [np.nan, 2, 100]])
    points = depth_to_points(depth, np.eye(3), stride=2, min_depth=25, max_depth=75)
    np.testing.assert_allclose(points, [[100, 0, 50]])
    assert depth_to_points(np.zeros((2, 2)), np.eye(3)).shape == (0, 3)


def test_transform_uses_model_to_camera_pose():
    pose = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]])
    np.testing.assert_allclose(transform_points([[1, 2, 3]], pose), [[8, 21, 33]])


@pytest.mark.parametrize("kwargs", [{"stride": 0}, {"depth_scale": 0}, {"min_depth": -1}, {"max_depth": -1}])
def test_invalid_depth_parameters(kwargs):
    with pytest.raises(ValueError):
        depth_to_points(np.ones((2, 2)), np.eye(3), **kwargs)


def test_invalid_camera_and_pose():
    with pytest.raises(ValueError, match="invertible"):
        depth_to_points(np.ones((1, 1)), np.diag([0, 1, 1]))
    with pytest.raises(ValueError, match="final row"):
        transform_points([[0, 0, 0]], np.zeros((4, 4)))
