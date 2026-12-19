import json

import numpy as np

from tools import sb_negatives as sn

CAM = {"width": 800, "height": 600, "fov": 60}
ROW = {"cap_idx": "7", "cam_x": "-122.96", "cam_y": "99.59", "cam_z": "1.79", "cam_pitch": "-10", "cam_yaw": "-90",
       "cam_roll": "0", "obs_x": "-122.235", "obs_y": "-122.39", "obs_z": "0.1", "obs_yaw": "0", "obs_bb_cx": "0.03",
       "obs_bb_cy": "0", "obs_bb_cz": "0.74", "obs_ext_x": "2.4", "obs_ext_y": "1.08", "obs_ext_z": "0.74",
       "dist_cam_surface_m": "220.9", "gt_x1": "1", "obs_x2": "2", "gt_visible": "1", "sent_frame_id": "3"}


def test_obstacle_box_is_small_and_in_front_at_220_m():
    r = sn.gt_row(ROW, CAM, {"ray_visible_frac": 1.0})
    assert r["geom_visible"] == 1 and r["ray_visible"] == 1
    assert 3 < r["box_h_px"] < 12 and r["box_h_raw_px"] >= r["box_h_px"]


def test_sample_points_are_corners_centre_and_face_centres():
    it = sn.obstacle_item(ROW)
    from runners import geometry as geo
    pts = sn.sample_points(geo.bbox_corners_world(it["matrix"], it["bb_loc"], it["bb_ext"]))
    assert pts.shape == (15, 3) and np.allclose(pts[8], pts[:8].mean(axis=0))


def test_negative_row_blanks_the_obstacle_and_keeps_other_actors():
    cols = [c for c in ROW if c not in ("obs_x2",)]
    r = sn.negative_row(ROW, cols, [{"id": 5}])
    assert r["gt_visible"] == 0 and r["gt_x1"] == "" and r["obs_x"] == "" and r["cap_idx"] == "7"
    assert json.loads(r["actors_json"]) == [{"id": 5}]


def test_actor_csv_rows_use_the_scorer_columns():
    rec = {"id": 9, "x1": 1, "y1": 2, "x2": 3, "y2": 4, "dist_cam_surface_m": 50.0, "lane_id": -1, "in_ego_path": 1}
    (row,) = sn.actor_csv_rows("7", [rec])
    assert list(row) == sn.ACTORS_OUT and row["dist_m"] == 50.0 and row["actor_id"] == 9
