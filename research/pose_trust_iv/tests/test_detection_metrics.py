import numpy as np
from evaluate_detection import iou, target_recall, bbox


def test_iou_partial_and_none():
    a = [0, 0, 10, 10]; b = [5, 5, 15, 15]
    assert abs(iou(a, b) - 25/175) < 1e-12
    assert iou(a, a) == 1.0
    assert iou(a, [20, 20, 30, 30]) == 0.0


def test_bbox_inclusive_and_empty():
    m = np.zeros((5,7), bool); m[1:4,2:6] = True
    assert bbox(m) == [2,1,5,3]
    assert bbox(np.zeros((2,2), bool)) is None


def test_target_recall_empty_and_union_style():
    targets = [{"image_key":"a","bbox":[0,0,10,10]}, {"image_key":"b","bbox":[0,0,10,10]}]
    dets = {"a": [{"prompt":"p","box":(0,0,10,10),"conf":1.0}]}
    best, rec = target_recall(targets, dets)
    assert list(best) == [1.0, 0.0]
    assert rec == {"0.1": 0.5, "0.3": 0.5, "0.5": 0.5}
