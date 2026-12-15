from analysis.phantom import frame_true_hit, gt_box, iou, phantom_flags, qualifying
from runners import geometry as geo


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_qualifying_rules():
    d = [{"cls": "car", "conf": 0.5, "x1": 380, "y1": 0, "x2": 420, "y2": 10},
         {"cls": "traffic light", "conf": 0.9, "x1": 380, "y1": 0, "x2": 420, "y2": 10},
         {"cls": "person", "conf": 0.2, "x1": 380, "y1": 0, "x2": 420, "y2": 10},
         {"cls": "person", "conf": 0.6, "x1": 600, "y1": 0, "x2": 640, "y2": 10}]
    assert [x["cls"] for x in qualifying(d)] == ["car"]


def test_true_hit_and_flags():
    gt = [390, 100, 410, 120]
    ok = [{"cls": "car", "conf": 0.8, "x1": 391, "y1": 101, "x2": 411, "y2": 121}]
    stray = [{"cls": "person", "conf": 0.8, "x1": 420, "y1": 300, "x2": 440, "y2": 330}]
    assert frame_true_hit(ok, gt)[0] and not frame_true_hit(stray, gt)[0] and not frame_true_hit(ok, None)[0]
    f = phantom_flags([1, 2, 3], {1: True, 2: True, 3: True})
    assert not f["phantom_nomatch"] and f["n_fire_matched"] == 3
    f = phantom_flags([1, 2, 3], {1: True, 2: False, 3: True})
    assert f["phantom_nomatch"] and f["n_fire_unmatched"] == 1
    assert not phantom_flags([], {})["phantom_nomatch"]


def test_gt_box_straight_ahead():
    ob_m = geo.tf_matrix(0.0, -50.0, 0.0)
    cam = {"x": 2.5, "y": 0.0, "z": 1.8, "pitch": 0.0}
    b = gt_box((0.0, 0.0, 0.0), -90.0, ob_m, (0, 0, 0.75), (1.0, 1.0, 0.75), cam)
    assert b is not None and abs((b[0] + b[2]) / 2 - 400) < 1.0        # centred horizontally
    assert gt_box((0.0, -100.0, 0.0), -90.0, ob_m, (0, 0, 0.75), (1, 1, 0.75), cam) is None   # obstacle behind
