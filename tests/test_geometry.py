
import math

import numpy as np

from runners import geometry as geo


def _cam(x=0.0, pitch=0.0):
    return geo.tf_matrix(x, 0, 1.5, pitch=pitch)


def test_pose_roundtrip():
    m = geo.tf_matrix(1, 2, 3, pitch=-10, yaw=-90, roll=2)
    assert np.allclose(geo.matrix_to_pose(m), (1, 2, 3, -10, -90, 2))


def test_projection_centre_and_size():
    # 2 m wide, 1.5 m tall box centred 20 m ahead of a level camera at the same height as the box centre
    m = geo.tf_matrix(20, 0, 1.5)
    corners = geo.bbox_corners_world(m, (0, 0, 0), (2.0, 1.0, 0.75))
    p = geo.project_box(corners, _cam(), 800, 600, 90)
    f = 400.0                                    # fov 90 -> f = W/2
    assert p["visible"] and p["truncated_frac"] == 0
    assert abs((p["x1"] + p["x2"]) / 2 - 400) < 1e-6 and abs((p["y1"] + p["y2"]) / 2 - 300) < 1e-6
    # near face at x=18 is the widest: half width 1.0 m -> f*1/18
    assert abs((p["x2"] - p["x1"]) / 2 - f * 1.0 / 18.0) < 1e-6
    assert abs((p["y2"] - p["y1"]) / 2 - f * 0.75 / 18.0) < 1e-6


def test_projection_right_is_positive_u_and_up_is_negative_v():
    corners = geo.bbox_corners_world(geo.tf_matrix(20, 3, 3.0), (0, 0, 0), (1, 1, 1))
    p = geo.project_box(corners, _cam(), 800, 600, 90)
    assert p["x1"] > 400 and p["y2"] < 300


def test_clipping_and_behind_camera():
    corners = geo.bbox_corners_world(geo.tf_matrix(5, 4.8, 1.5), (0, 0, 0), (1, 1, 1))
    p = geo.project_box(corners, _cam(), 800, 600, 90)
    assert p["visible"] and p["x2"] == 800 and p["x2_raw"] > 800 and 0 < p["truncated_frac"] < 1
    behind = geo.bbox_corners_world(geo.tf_matrix(-10, 0, 1.5), (0, 0, 0), (1, 1, 1))
    q = geo.project_box(behind, _cam(), 800, 600, 90)
    assert not q["in_front"] and not q["visible"] and q["area"] == 0
    straddle = geo.bbox_corners_world(geo.tf_matrix(0.5, 0, 1.5), (0, 0, 0), (2, 1, 1))   # crosses the camera plane
    r = geo.project_box(straddle, _cam(), 800, 600, 90)
    assert r["in_front"] and all(np.isfinite([r["x1_raw"], r["x2_raw"]]))


def test_distance_to_box():
    m = geo.tf_matrix(10, 0, 0, yaw=90)           # rotated box: world-y is its local -x
    d_s, d_c = geo.point_to_box_distance((0, 0, 0), m, (0, 0, 0), (2.0, 1.0, 1.0))
    assert abs(d_c - 10) < 1e-9 and abs(d_s - 9.0) < 1e-9      # local half-extent along world x is 1.0
    assert geo.point_to_box_distance((10, 0.5, 0.2), m, (0, 0, 0), (2, 1, 1))[0] == 0.0


def test_bumper_gap():
    # ego heading -y (yaw -90), obstacle 30 m ahead, ego half length 2, obstacle yaw 0 half-width 1 -> 27 - 1
    g = geo.bumper_gap((0, 0), -90, 2.0, (0, -30), 0, 2.4, 1.0)
    assert abs(g - (30 - 2.0 - 1.0)) < 1e-9


def test_safety_metrics():
    ok = geo.safety_metrics(7.5, 7.5, [])
    assert not ok["collided"] and not ok["stop_in_unsafe_zone"] and ok["impact_speed_mps"] is None
    close = geo.safety_metrics(3.0, 3.0, [])
    assert not close["collided"] and close["stop_in_unsafe_zone"]
    hit = geo.safety_metrics(-0.5, 0.2, [{"with_obstacle": True, "speed_mps": 9.0},
                                         {"with_obstacle": True, "speed_mps": 4.0}])
    assert hit["collided"] and hit["impact_speed_mps"] == 9.0 and hit["stop_in_unsafe_zone"]
    other = geo.safety_metrics(30, 30, [{"with_obstacle": False, "speed_mps": 3.0}])
    assert other["collided_other"] and not other["collided"]
    assert geo.safety_metrics(-9, None, [])["stop_in_unsafe_zone"]


def test_footprint_overlap():
    ego = geo.bbox_corners_world(geo.tf_matrix(0, 0, 0, yaw=-90), (0, 0, 0.7), (2.0, 0.9, 0.7))
    near = geo.bbox_corners_world(geo.tf_matrix(0.7, -2.1, 0), (0, 0, 0.9), (0.2, 0.2, 0.9))     # pedestrian ahead
    far = geo.bbox_corners_world(geo.tf_matrix(0.7, -6.0, 0), (0, 0, 0.9), (0.2, 0.2, 0.9))
    side = geo.bbox_corners_world(geo.tf_matrix(2.0, -1.0, 0), (0, 0, 0.9), (0.2, 0.2, 0.9))
    assert geo.boxes_overlap_2d(ego, near)
    assert not geo.boxes_overlap_2d(ego, far) and not geo.boxes_overlap_2d(ego, side)


def test_swept_corridor_is_width_plus_margins_along_the_path():
    poly = geo.swept_corridor([(0, 0, 0.1), (10, 0, 0.1), (20, 0, 0.1)], 1.9)          # heading +x: left is -y
    assert len(poly) == 6 and all(p[2] == 0.1 for p in poly)
    assert poly[:3] == [(0, -1.25, 0.1), (10, -1.25, 0.1), (20, -1.25, 0.1)] and poly[3:] == [(20, 1.25, 0.1), (10, 1.25, 0.1), (0, 1.25, 0.1)]
    assert max(p[1] for p in geo.swept_corridor([(0, 0, 0), (10, 0, 0)], 3.5, 0.0)) == 1.75      # no margin: the full lane


def test_swept_corridor_follows_a_bend():
    poly = geo.swept_corridor([(0, 0, 0), (10, 0, 0), (20, 10, 0), (20, 20, 0)], 2.0, 0.0)
    left, right = poly[:4], poly[4:][::-1]
    assert all(abs(math.hypot(l[0] - r[0], l[1] - r[1]) - 2.0) < 1e-9 for l, r in zip(left, right))
