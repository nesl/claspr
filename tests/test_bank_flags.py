import json

from tools import bank_flags as B


def test_row_key_parses_ids():
    assert B.row_key({"id": "a2_L0_step_out_s2_-2"}) == ("a2", "L0", "step_out", 2, -2)


def test_exclude_marks_both_variants(tmp_path):
    rows = [{"id": "a2_L0_step_out_s2_-2"}, {"id": "a2_L0_wait_s2_-2"}, {"id": "a2_L0_wait_s2_-1"}, {"id": "a2_L1_wait_s2_-2"}]
    assert B.flag(rows, str(tmp_path), False, ["L0:2:-2"]) == (0, 2)
    assert [bool(r.get("excluded_confound")) for r in rows] == [True, True, False, False]


def test_belowheight_flags_the_rows_whose_nearest_cue_object_is_too_small(tmp_path):
    import cv2
    import numpy as np
    img = np.full((720, 1280, 3), 120, np.uint8)
    for i in range(4):
        img[400:408, 100 + 150 * i:106 + 150 * i] = (255, 120, 0)
    cv2.imwrite(str(tmp_path / "t.png"), img[:, :, ::-1])
    objects = [{"key": "cones", "box": [100 + 150 * i, 400, 106 + 150 * i, 408], "distance_m": 10.0 + i} for i in range(4)]
    rows = [{"id": "c2_L2_taper_s1_+0", "pilot": "c2", "variant": "taper", "image": "t.png", "group": "hazard", "t_from_onset_s": 0.0, "gt_box": None, "dist_m": None, "objects": objects}]
    B.flag(rows, str(tmp_path), True, [], belowheight=True)
    assert rows[0].get("cue_belowheight") == 1 and not rows[0].get("cue_lowcontrast")


def test_paired_is_one_only_where_every_variant_has_the_frame():
    rows = [{"id": "a2_L1_step_out_s1_-8"}, {"id": "a2_L1_step_out_s1_-5"}, {"id": "a2_L1_wait_s1_-5"}, {"id": "a2_L1_wait_s2_-8"}]
    assert B.mark_paired(rows) == 1
    assert [r["paired"] for r in rows] == [0, 1, 1, 1]
