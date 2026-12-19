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
    out, bones = G.export(frames)
    assert [a["name"] for a in out["L0_step_out_s1"]] == ["vehicle.x"] and out["L0_step_out_s1"][0]["half"] == [2.0, 1.0, 1.5]
    assert [a["name"] for a in out["L0_step_out_s1_m04"]] == ["walker.y"] and out["L0_step_out_s1_m03"][0]["loc"][0] != out["L0_step_out_s1_m04"][0]["loc"][0]
    assert bones["L0_step_out_s1_m04"] == {"2": {"crl_hand__R": [1.0, 2.0, 3.0]}}
