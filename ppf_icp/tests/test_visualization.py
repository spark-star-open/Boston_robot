import sys
from types import SimpleNamespace

import numpy as np

from ppf_icp.visualization import show_registration


def test_visualization_shows_each_pose_without_modifying_input(monkeypatch):
    calls = []

    class Cloud:
        def paint_uniform_color(self, color):
            self.color = color

        def transform(self, pose):
            self.points = self.points @ pose[:3, :3].T + pose[:3, 3]

    fake = SimpleNamespace(
        geometry=SimpleNamespace(PointCloud=Cloud),
        utility=SimpleNamespace(Vector3dVector=lambda points: np.array(points, copy=True)),
        visualization=SimpleNamespace(draw_geometries=lambda clouds, **kwargs: calls.append((clouds, kwargs))),
    )
    monkeypatch.setitem(sys.modules, "open3d", fake)
    model = np.array([[1., 2., 3.]])
    scene = np.array([[10., 20., 30.]])
    coarse = np.eye(4)
    coarse[0, 3] = 4
    refined = np.eye(4)
    refined[1, 3] = 5

    show_registration(model, scene, coarse, refined)

    assert len(calls) == 3
    np.testing.assert_array_equal(calls[0][0][1].points, [[1, 2, 3]])
    np.testing.assert_array_equal(calls[1][0][1].points, [[5, 2, 3]])
    np.testing.assert_array_equal(calls[2][0][1].points, [[1, 7, 3]])
    np.testing.assert_array_equal(model, [[1, 2, 3]])
    np.testing.assert_array_equal(scene, [[10, 20, 30]])
