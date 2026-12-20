import json


from tools import sb_negatives as sn

CAM = {"width": 800, "height": 600, "fov": 60}
ROW = {"cap_idx": "7", "cam_x": "-122.96", "cam_y": "99.59", "cam_z": "1.79", "cam_pitch": "-10", "cam_yaw": "-90",
       "cam_roll": "0", "obs_x": "-122.235", "obs_y": "-122.39", "obs_z": "0.1", "obs_yaw": "0", "obs_bb_cx": "0.03",
       "obs_bb_cy": "0", "obs_bb_cz": "0.74", "obs_ext_x": "2.4", "obs_ext_y": "1.08", "obs_ext_z": "0.74",
       "dist_cam_surface_m": "220.9", "gt_x1": "1", "obs_x2": "2", "gt_visible": "1", "sent_frame_id": "3"}


def test_obstacle_box_is_small_and_in_front_at_220_m():
    r = sn.gt_row(ROW, CAM)
    assert r["geom_visible"] == 1
    assert 3 < r["box_h_px"] < 12 and r["box_h_raw_px"] >= r["box_h_px"]


def test_in_ego_path_follows_the_ego_strip_not_the_lane():
    ego = {"ego_x": "-122.96", "ego_y": "102.09", "ego_z": "0", "ego_yaw": "-90"}
    item = sn.obstacle_item(ROW)
    assert sn.in_ego_path(ego, item) == 1                                    # broadside across the heading line
    assert sn.in_ego_path({**ego, "ego_x": "-130"}, item) == 0              # ego 7 m to the side
    assert sn.in_ego_path({**ego, "ego_y": "-130"}, item) == 0              # obstacle behind the ego


def test_negative_row_blanks_the_obstacle_and_keeps_other_actors():
    cols = [c for c in ROW if c not in ("obs_x2",)]
    r = sn.negative_row(ROW, cols, [{"id": 5}])
    assert r["gt_visible"] == 0 and r["gt_x1"] == "" and r["obs_x"] == "" and r["cap_idx"] == "7"
    assert json.loads(r["actors_json"]) == [{"id": 5}]


def test_actor_csv_rows_use_the_scorer_columns():
    rec = {"id": 9, "x1": 1, "y1": 2, "x2": 3, "y2": 4, "dist_cam_surface_m": 50.0, "lane_id": -1, "in_ego_path": 1}
    (row,) = sn.actor_csv_rows("7", [rec])
    assert list(row) == sn.ACTORS_OUT and row["dist_m"] == 50.0 and row["actor_id"] == 9


def test_sheets_fail_fast_with_a_message_instead_of_an_index_error(tmp_path):
    import types

    import numpy as np
    import pytest
    from PIL import Image
    a = types.SimpleNamespace(out=str(tmp_path))
    with pytest.raises(SystemExit, match="missing or empty"):
        sn.sheets(a)
    (tmp_path / "neg" / "SB_a").mkdir(parents=True)
    (tmp_path / "neg" / "SB_a" / "notes.txt").write_text("x")
    with pytest.raises(SystemExit, match=r"no cap_\*\.png under .*SB_a.*1 of 1 sequences.*notes.txt"):
        sn.sheets(a)
    Image.fromarray(np.zeros((24, 32, 3), np.uint8)).save(str(tmp_path / "neg" / "SB_a" / "cap_00001.png"))
    sn.sheets(a)
    assert (tmp_path / "contact_neg_1.jpg").exists()


def test_sheets_ignore_the_files_next_to_the_sequence_folders(tmp_path):
    import types

    import numpy as np
    from PIL import Image
    neg = tmp_path / "neg"
    (neg / "SB_a").mkdir(parents=True)
    Image.fromarray(np.zeros((24, 32, 3), np.uint8)).save(str(neg / "SB_a" / "cap_00001.png"))
    (neg / "BANK.json").write_text("{}")                                      # the bank file sits in neg/ (flash job 108 failed on it)
    sn.sheets(types.SimpleNamespace(out=str(tmp_path)))
    assert (tmp_path / "contact_neg_1.jpg").exists()
