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


def test_bones_vis_is_seg_based_and_the_ego_rays_ride_along(tmp_path):
    import numpy as np
    pose = {"camera": [0, 0, 0, 0, 0, 0], "width": 100, "height": 100, "fov": 90.0}        # looks along +x; a point 10 m ahead at y = 0 is pixel (50, 50)
    frames = []
    for k, seen in enumerate((7, 7, 9)):
        ids = np.zeros((100, 100), np.int32)
        ids[48:53, 48:53] = seen
        np.savez(tmp_path / ("L0_v_s1_p0%d.npz" % k), ids=ids)
        frames.append({"level": "L0", "variant": "v", "seed": 1, "k": k, "file": "L0_v_s1_p0%d.png" % k, "pose": pose,
                       "gt3d": [dict(rec(2, [10.0, 0.0, 0.0], bones={"hand": [10.0, 0.0, 0.0], "foot": [10.0, 60.0, 0.0]}), bones_vis_ego={"hand": "Vehicles"})]})
    _, _, _, vis = G.export(frames, seg_dir=str(tmp_path))
    assert vis["L0_v_s1_p00"] == {"2": {"hand": "walker", "foot": "offscreen"}, "ego": {"2": {"hand": "Vehicles"}}}
    assert vis["L0_v_s1_p02"]["2"]["hand"] == "blocked" and G.poses(frames)["L0_v_s1_p00"]["fov"] == 90.0


def test_analytic_visibility_blocks_a_bone_behind_a_vehicle_box_only():
    pose = {"camera": [0, 0, 0, 0, 0, 0], "width": 100, "height": 100, "fov": 90.0}
    car = dict(rec(1, [10.0, 0.0, 0.0]), extent=[2.0, 2.0, 2.0], bbox_loc=[0.0, 0.0, 0.0])
    frame = {"file": "f.png", "pose": pose, "gt3d": [car, rec(2, [20.0, 0.0, 0.0], bones={"behind": [20.0, 0.0, 0.0], "beside": [20.0, 8.0, 0.0], "ahead": [5.0, 0.0, 0.0]})]}
    labels = G.analytic_visibility([frame])["f"]["2"]
    assert labels == {"behind": "blocked", "beside": "walker", "ahead": "walker"}
