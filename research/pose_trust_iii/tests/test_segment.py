import numpy as np
import pytest
from segment_masks import bbox_from_mask, mask_quality


def test_bbox_inclusive_and_empty_error():
    m = np.zeros((5, 7), bool); m[1:4, 2:6] = True
    assert bbox_from_mask(m) == [2, 1, 5, 3]
    with pytest.raises(ValueError):
        bbox_from_mask(np.zeros((3, 3), bool))


def test_mask_quality_zero_and_perfect():
    gt = np.zeros((4, 4), bool); gt[1:3, 1:3] = True
    q = mask_quality(gt, gt)
    assert q["pred_area"] == 4 and q["mask_iou"] == 1.0 and q["area_ratio"] == 1.0
    z = mask_quality(np.zeros_like(gt), gt)
    assert z["mask_iou"] == 0.0 and z["mask_recall"] == 0.0 and z["mask_precision"] == 0.0 and z["area_ratio"] == 0.0
