import math

from tools import gt3d_export as G


def rec(i, loc, yaw=90.0, bones=None):
    r = {"id": i, "type": "vehicle.x" if bones is None else "walker.y", "loc": loc, "rot": [0.0, yaw, 0.0], "extent": [2.0, 1.0, 1.5], "bbox_loc": [1.0, 0.0, 1.5]}
    if bones:
        r["bones"] = bones
    return r


def test_centre_turns_the_box_offset_by_the_yaw():
    assert all(abs(a - b) < 1e-9 for a, b in zip(G.centre(rec(1, [10.0, 20.0, 0.5])), [10.0, 21.0, 2.0]))      # yaw 90: the 1 m ahead of the origin is +y


def test_still_actors_go_once_per_run_and_moving_ones_per_frame_file():
    frames = [{"level": "L0", "variant": "step_out", "seed": 1, "k": k, "file": "L0_step_out_s1_m0%d.png" % (4 - k),
               "gt3d": [rec(1, [0.0, 0.0, 0.0]), rec(2, [5.0 + k, 0.0, 0.0], bones={"crl_hand__R": [1.0, 2.0, 3.0]})]} for k in range(2)]
    out, bones, edges, vis = G.export(frames)
    assert [a["name"] for a in out["L0_step_out_s1"]] == ["vehicle.x"] and out["L0_step_out_s1"][0]["half"] == [2.0, 1.0, 1.5]
    assert [a["name"] for a in out["L0_step_out_s1_m04"]] == ["walker.y"] and out["L0_step_out_s1_m03"][0]["loc"][0] != out["L0_step_out_s1_m04"][0]["loc"][0]
    assert bones["L0_step_out_s1_m04"] == {"2": {"crl_hand__R": [1.0, 2.0, 3.0]}}


def test_edge_distance_is_positive_outside_the_lane_strip_and_negative_inside():
    road = G.lane_frame({"road_yaw": 0.0, "bus_nose": [0.0, 0.0], "lane_width_m": 3.0})      # forward +x, right +y: the lane is y from -4.5 to -1.5
    assert G.edge_dist_m(road, 5.0, -3.0) == -1.5 and abs(G.edge_dist_m(road, 5.0, 0.0) - 1.5) < 1e-9 and abs(G.edge_dist_m(road, 5.0, -6.0) - 1.5) < 1e-9
    edges = G.lane_edges(road, 0.2)
    assert edges["near_edge"][0] == [-20.0, -1.5, 0.2] and edges["far_edge"][1] == [15.0, -4.5, 0.2] and G.lane_frame({}) is None


def test_a_walker_carries_its_edge_distance_when_the_run_has_a_road_frame():
    frames = [{"level": "L0", "variant": "v", "seed": 1, "k": k, "file": "L0_v_s1_p0%d.png" % k, "gt3d": [rec(1, [0.0, 0.0, 0.0]), rec(2, [5.0 + k, 0.0, 0.0], bones={})]} for k in (0, 1)]
    runs = [{"level": "L0", "variant": "v", "seed": 1, "params": {"road_yaw": 0.0, "bus_nose": [0.0, 0.0], "lane_width_m": 3.0}}]
    out, _, edges, _ = G.export(frames, runs)
    assert abs(out["L0_v_s1_p00"][0]["edge_dist_m"] - 1.5) < 1e-9 and "L0_v_s1" in edges


def test_bones_vis_and_poses_are_exported_per_frame_stem():
    frames = [{"level": "L0", "variant": "v", "seed": 1, "k": k, "file": "L0_v_s1_p0%d.png" % k, "pose": {"camera": [1, 2, 3, 0, 0, 0], "fov": 50.0},
               "gt3d": [dict(rec(2, [5.0 + k, 0.0, 0.0], bones={"crl_hand__R": [1.0, 2.0, 3.0]}), bones_vis={"crl_hand__R": "Vehicles"}, bones_vis_ego={"crl_hand__R": "walker"})]} for k in (0, 1)]
    _, _, _, vis = G.export(frames)
    assert vis["L0_v_s1_p01"] == {"2": {"crl_hand__R": "Vehicles"}, "ego": {"2": {"crl_hand__R": "walker"}}} and G.poses(frames)["L0_v_s1_p00"]["fov"] == 50.0
