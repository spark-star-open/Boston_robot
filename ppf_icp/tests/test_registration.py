from types import SimpleNamespace

import numpy as np
import pytest

from ppf_icp import registration


def test_coarse_ppf_sorts_and_preserves_model_to_scene_poses(monkeypatch):
    points = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    pose = np.eye(4)
    pose[0, 3] = 12
    observations = {}

    class Detector:
        def __init__(self, *args):
            observations['params'] = args

        def trainModel(self, model):
            observations['model'] = model

        def match(self, scene, *args):
            observations['scene'] = scene
            return [SimpleNamespace(pose=np.eye(4), numVotes=2),
                    SimpleNamespace(pose=pose, numVotes=9)]

    import cv2
    monkeypatch.setattr(cv2.ppf_match_3d, 'PPF3DDetector', Detector)
    monkeypatch.setattr(registration, '_cloud', lambda *a, **k: SimpleNamespace(normals=np.tile([0, 0, 1], (3, 1))))
    results = registration.coarse_ppf(points, points, max_hypotheses=1)
    assert len(results) == 1
    assert results[0].votes == 9
    np.testing.assert_allclose(results[0].pose, pose)
    assert observations['model'].shape == (3, 6)
    assert observations['scene'].dtype == np.float32


def test_invalid_inputs_fail_before_dependencies():
    with pytest.raises(ValueError, match='Nx3'):
        registration.coarse_ppf(np.empty((0, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError, match='4x4'):
        registration.refine_icp(np.ones((3, 3)), np.ones((3, 3)), np.eye(3))
    with pytest.raises(ValueError, match='positive'):
        registration.refine_icp(np.ones((3, 3)), np.ones((3, 3)), np.eye(4), max_correspondence_distance=0)


def test_icp_identity_on_identical_nonplanar_points():
    rng = np.random.default_rng(3)
    points = rng.uniform(-10, 10, (150, 3))
    result = registration.refine_icp(points, points, np.eye(4), normal_radius=10)
    np.testing.assert_allclose(result.pose, np.eye(4), atol=1e-6)
    assert result.fitness == pytest.approx(1)
    assert result.inlier_rmse < 1e-6
