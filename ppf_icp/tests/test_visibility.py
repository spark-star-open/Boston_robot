import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ppf_icp.visibility import _zbuffer, refine_visible

K = np.array([[600, 0, 180], [0, 600, 120], [0, 0, 1]])
SHAPE = (240, 360)
POSE = np.eye(4)
POSE[2, 3] = 600
GRID = np.array([[x, y, 0.0] for x in range(-16, 17, 8) for y in range(-16, 17, 8)])
FRONT = np.tile([0.0, 0.0, -1.0], (len(GRID), 1))
SCENE = GRID + POSE[:3, 3]


@pytest.mark.parametrize(
    "mode", ["full", "normal", "zbuf", "tukey", "anchor", "robust"]
)
def test_rigid_alignment_and_read_only_inputs(mode):
    rng = np.random.default_rng(12)
    model = GRID.copy()
    model[:, 2] = rng.uniform(-2, 2, len(GRID))
    normals = FRONT.copy()
    normals[:, :2] = rng.uniform(-0.9, 0.9, (len(GRID), 2))
    initial = POSE.copy()
    initial[:3, :3] = Rotation.from_rotvec([0.05, -0.03, 0.01]).as_matrix()
    initial[:3, 3] += [0.5, -0.25, 0.7]
    args = (model, normals, model + POSE[:3, 3], normals, initial, K)
    for array in args:
        array.setflags(write=False)
    aligned = refine_visible(*args, SHAPE, mode)
    np.testing.assert_allclose(aligned, POSE, atol=1e-3)


def test_backface_culling_prevents_pull_to_midplane():
    two_layers = np.vstack((GRID, GRID + [0, 0, 4]))
    args = (two_layers, np.vstack((FRONT, -FRONT)), SCENE, FRONT, POSE, K, SHAPE)
    full = refine_visible(*args, "full")
    assert full[2, 3] == pytest.approx(598)
    np.testing.assert_allclose(refine_visible(*args, "normal"), POSE)


def test_zbuffer_filters_occluded_layers_even_if_they_face_the_camera():
    two_layers = np.vstack((GRID, GRID + [0, 0, 4]))
    args = (two_layers, np.vstack((FRONT, FRONT)), SCENE, FRONT, POSE, K, SHAPE)
    assert refine_visible(*args, "normal")[2, 3] == pytest.approx(598)
    np.testing.assert_allclose(refine_visible(*args, "zbuf"), POSE)


def test_zbuffer_respects_image_bounds_and_neighbourhood():
    points = np.array(
        [[1, 0, 606], [0, 0, 600], [8, 0, 606], [200, 0, 600], [0, -121, 600]]
    )
    np.testing.assert_array_equal(_zbuffer(points, K, SHAPE), [1, 2])
    assert not len(_zbuffer(points[3:], K, SHAPE))


def test_robust_plane_fit_rejects_large_depth_outlier():
    scene = SCENE.copy()
    scene[0, 2] += 4
    args = (GRID, FRONT, scene, FRONT, POSE, K, SHAPE)
    assert refine_visible(*args, "zbuf")[2, 3] > 600.1
    np.testing.assert_allclose(refine_visible(*args, "robust"), POSE)


@pytest.mark.parametrize(
    "mode", ["full", "normal", "zbuf", "tukey", "anchor", "robust"]
)
def test_missing_support_keeps_initial_pose(mode):
    for scene, normals in [
        (SCENE + 50, FRONT),
        (SCENE, FRONT * 0),
        (SCENE[:4], FRONT[:4]),
    ]:
        np.testing.assert_array_equal(
            refine_visible(GRID, FRONT, scene, normals, POSE, K, SHAPE, mode), POSE
        )


def test_invalid_parameters():
    args = (GRID, FRONT, SCENE, FRONT, POSE, K, SHAPE)
    with pytest.raises(ValueError, match="mode"):
        refine_visible(*args, "invalid")
    with pytest.raises(ValueError, match="positive"):
        refine_visible(*args, "zbuf", cutoff=0)
    with pytest.raises(ValueError, match="Nx3"):
        refine_visible(GRID, FRONT[:1], SCENE, FRONT, POSE, K, SHAPE, "normal")


def test_isolate_outlier_rejection_and_planar_sliding():
    offset = SCENE + [0.8, 0, 0]
    offset[0, 2] += 4
    args = (GRID, FRONT, offset, FRONT, POSE, K, SHAPE)
    kernel = refine_visible(*args, "tukey")
    anchor = refine_visible(*args, "anchor")
    merged = refine_visible(*args, "robust")
    assert kernel[2, 3] == pytest.approx(600)
    assert kernel[0, 3] == pytest.approx(0)
    assert anchor[2, 3] > 600.1
    assert anchor[0, 3] > 0.7
    np.testing.assert_allclose(merged[:3, 3], [0.8, 0, 600], atol=1e-3)
