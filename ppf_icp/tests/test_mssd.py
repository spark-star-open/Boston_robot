import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ppf_icp.mssd import MSSD


def _pose(rotvec, translation):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    pose[:3, 3] = translation
    return pose


def test_asymmetric_translation_and_max_over_all_vertices():
    model = np.array([[0, 0, 0], [5, 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 0]])
    evaluate = MSSD(model, {})
    assert evaluate(_pose([0, 0, 0], [3, 4, 0]), np.eye(4)) == pytest.approx(5)
    assert evaluate(_pose([0, 0, np.pi], [0, 0, 0]), np.eye(4)) == pytest.approx(10)


def test_discrete_symmetry_includes_translation_and_identity_in_model_frame():
    # T-LESS objects 25 and 26 rotate about an axis displaced from the origin.
    symmetry = _pose([0, 0, np.pi], [-14, 0, 0])
    model = np.random.default_rng(12).normal(size=(50, 3))
    truth = _pose([1, 0, -0.5], [6, 2, 800])
    evaluate = MSSD(model, {"symmetries_discrete": [symmetry.ravel().tolist()]})
    assert evaluate(truth, truth) == pytest.approx(0)
    assert evaluate(truth @ symmetry, truth) == pytest.approx(0, abs=1e-10)
    assert MSSD(model, {})(truth @ symmetry, truth) > 10


def test_continuous_grid_matches_brute_force_for_nontrivial_poses():
    rng = np.random.default_rng(42)
    points = rng.uniform(-40, 40, (60, 3))
    offset = np.array([5, 8, 3])
    evaluate = MSSD(
        points, {"symmetries_continuous": [{"axis": [0, 1, 0], "offset": offset}]}
    )
    angles = np.deg2rad(np.arange(0, 360, 0.5))
    rotations = np.zeros((len(angles), 3, 3))
    rotations[:, 0, 0] = rotations[:, 2, 2] = np.cos(angles)
    rotations[:, 0, 2] = np.sin(angles)
    rotations[:, 2, 0] = -np.sin(angles)
    rotations[:, 1, 1] = 1
    variants = (points - offset) @ rotations.transpose(0, 2, 1) + offset
    truth = _pose([-0.7, 1.8, 2.0], [-44, 100, 720])
    targets = variants @ truth[:3, :3].T + truth[:3, 3]
    for _ in range(10):
        pred = _pose(rng.normal(size=3), truth[:3, 3] + rng.normal(size=3) * 10)
        predicted = points @ pred[:3, :3].T + pred[:3, 3]
        expected = np.linalg.norm(targets - predicted, axis=2).max(axis=1).min()
        assert evaluate(pred, truth) == pytest.approx(expected, abs=1e-10)


def test_continuous_half_step_on_flat_model():
    points = np.array([[0, 0, 0], [-3, 0, 0], [0, -3, 0], [3, 0, 0], [0, 3, 0]])
    evaluate = MSSD(
        points, {"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]}
    )
    pred = _pose([0, 0, np.deg2rad(72.25)], [0, 0, 0])
    assert evaluate(pred, np.eye(4)) == pytest.approx(6 * np.sin(np.pi / 1440))


def test_invalid_inputs():
    with pytest.raises(ValueError, match="Nx3"):
        MSSD(np.empty((0, 3)), {})
    with pytest.raises(ValueError, match="4x4"):
        MSSD(np.eye(3), {})(np.eye(4), np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="symmetry axis"):
        MSSD(
            np.eye(3),
            {"symmetries_continuous": [{"axis": [0, 0, 0], "offset": [0, 0, 0]}]},
        )
