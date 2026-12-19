import json

import cv2
import numpy as np
import pytest

from ppf_icp.dataset import BOPDataset


def test_reads_bop_frame_and_preserves_depth_units(tmp_path):
    scene = tmp_path / "test_primesense" / "000001"
    (scene / "depth").mkdir(parents=True)
    (scene / "scene_camera.json").write_text(json.dumps({"5": {"cam_K": [100, 0, 3, 0, 110, 4, 0, 0, 1], "depth_scale": 0.1}}))
    (scene / "scene_gt.json").write_text(json.dumps({"5": [{"obj_id": 7, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [10, 20, 30]}]}))
    assert cv2.imwrite(str(scene / "depth" / "000005.png"), np.array([[0, 1234]], dtype=np.uint16))
    frame = BOPDataset(tmp_path).load_frame(1, 5)
    assert frame.depth.dtype == np.uint16
    assert frame.depth[0, 1] * frame.depth_scale == pytest.approx(123.4)
    np.testing.assert_array_equal(frame.K, [[100, 0, 3], [0, 110, 4], [0, 0, 1]])
    assert frame.ground_truth[0].obj_id == 7
    np.testing.assert_array_equal(frame.ground_truth[0].pose[:3, 3], [10, 20, 30])
    with pytest.raises(KeyError):
        BOPDataset(tmp_path).load_frame(1, 6)


def test_model_path_and_invalid_type(tmp_path):
    path = tmp_path / "models_cad" / "obj_000002.ply"
    path.parent.mkdir()
    path.touch()
    dataset = BOPDataset(tmp_path, model_type="cad")
    assert dataset.model_path(2) == path
    with pytest.raises(FileNotFoundError):
        dataset.model_path(3)
    with pytest.raises(ValueError):
        BOPDataset(tmp_path, model_type="other")
