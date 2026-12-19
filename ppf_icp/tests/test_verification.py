import numpy as np
import pytest

from ppf_icp.geometry import depth_to_points, transform_points
from ppf_icp.verification import Verifier, project_depth

K = np.array([[100, 0, 5], [0, 100, 5], [0, 0, 1]])
SHAPE = (11, 11)


def test_depth_projects_model_to_camera_and_keeps_nearest_positive_hit():
    pose = np.eye(4)
    pose[2, 3] = 100
    points = np.array([[2, 4, 100], [1, 2, 0], [0, 0, -101], [0, 0, -100], [6, 0, 0]])
    expected = np.zeros(SHAPE)
    expected[7, 6] = 100
    for order in (points, points[::-1]):
        np.testing.assert_array_equal(project_depth(order, pose, K, SHAPE), expected)


def test_depth_footprint_fills_small_gaps_and_suppresses_rear_bleed():
    model = [[-1, 0, 100], [1, 0, 100], [0, 0, 200]]
    expected = np.zeros(SHAPE)
    expected[5, 4:7] = 100
    for points in (model, model[:2]):
        np.testing.assert_array_equal(
            project_depth(points, np.eye(4), K, SHAPE), expected
        )


def test_exact_alignment_supports_all_scores_and_misalignment_lowers_them():
    pose = np.array([[0, -1, 0, 1], [1, 0, 0, -1], [0, 0, 1, 100], [0, 0, 0, 1]])
    model = np.array([[x, y, 0] for x in range(3) for y in range(4)])
    depth = np.zeros(SHAPE)
    depth[4:7, 3:7] = 100
    verifier = Verifier(model, transform_points(model, pose), depth, depth > 0, K, 50)
    assert verifier.features(pose) == pytest.approx((1, 1, 1, 1))
    moved = pose.copy()
    moved[2, 3] += 20
    match, iou, precision, coverage = verifier.features(moved)
    assert match == coverage == 0
    assert precision < 0.001 and iou > 0
    moved[0, 3] = 200
    assert verifier.features(moved) == (0, 0, 0, 0)


def test_occlusion_is_allowed_but_front_conflict_penalizes_depth_precision():
    # Four target pixels, two projected. A third projection falls outside the
    # mask. That pixel can represent a closer occluder or distant background.
    depth = np.zeros(SHAPE)
    depth[5, 2:6] = 100
    mask = depth > 0
    scene = depth_to_points(depth, K)
    model = [[-1, 0, 100], [0, 0, 100], [1, 0, 100]]
    for background_z, expected in [(75, 1), (125, 2 / 3), (0, 1), (np.nan, 1)]:
        depth[5, 6] = background_z
        verifier = Verifier(model, scene, depth, mask, K, 50)
        _, iou, precision, coverage = verifier.features(np.eye(4))
        assert (iou, precision, coverage) == pytest.approx((2 / 5, expected, 0.5))


def test_no_depth_or_scene_does_not_invent_support():
    mask = np.zeros(SHAPE, dtype=bool)
    mask[5, 5] = True
    scene = np.empty((0, 3))
    model = [[0, 0, 100]]
    verifier = Verifier(model, scene, np.zeros(SHAPE), mask, K, 50)
    assert verifier.features(np.eye(4)) == (0, 1, 0, 0)
    with pytest.raises(ValueError, match="shape"):
        Verifier(model, scene, np.zeros(SHAPE), mask[:-1], K, 50)
