import csv
import json

from runners.orin import score_seq

# one run, 4 frames at 220 / 140 / 90 / 60 m; the GT box is [0,0,10,10]
DIST = [220, 140, 90, 60]
DETS = {  # frame -> detections [x1, y1, x2, y2, conf, cls]
    "0": [[0, 0, 10, 10, 0.9, 0]],        # hit at 220 m (isolated)
    "1": [[50, 50, 60, 60, 0.9, 0]],      # outside the GT box
    "2": [[0, 0, 10, 10, 0.3, 0]],        # hit at conf 0.25, not at 0.4
    "3": [[0, 0, 10, 10, 0.9, 0]],        # hit
}


def _fixture(tmp_path):
    gt, dets = tmp_path / "gt", tmp_path / "dets"
    (gt / "run1").mkdir(parents=True)
    (dets / "run1").mkdir(parents=True)
    with open(gt / "run1" / "gt_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gt_x1", "gt_y1", "gt_x2", "gt_y2", "dist_cam_surface_m"])
        w.writerows([[0, 0, 10, 10, d] for d in DIST])
    for backend in ("pt32", "trt"):
        json.dump(DETS, open(dets / "run1" / ("m_%s.json" % backend), "w"))
    return str(gt), str(dets)


def test_pooled_recall_counts_bins_and_outside(tmp_path):
    pool, _ = score_seq.score(*_fixture(tmp_path))
    c = pool[("m", "pt32", 0.25, 0.5)]
    assert list(c[:6]) == [2, 2, 0, 1, 1, 1]   # 58-100: 2 of 2; 100-150: 0 of 1 (box missed); 150-221: 1 of 1
    assert (c[6], c[7]) == (4, 1)
    assert pool[("m", "pt32", 0.4, 0.5)][0] == 1                       # conf 0.4 drops the 0.3 detection


def test_first_and_confirmed_distance(tmp_path):
    _, first = score_seq.score(*_fixture(tmp_path))
    row = next(r for r in first if r[:5] == ["run1", "m", "pt32", 0.25, 0.5])
    assert row[5:] == [220.0, None]                                    # isolated first hit; no 3 consecutive hits
