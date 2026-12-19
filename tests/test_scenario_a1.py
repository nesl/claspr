"""A1 on a fake junction: the signal state machine, the four variants, the arm contract and the metrics."""
import json
import math

import pytest

from pilots import run as R
from scenarios import a1
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, actions=None, ticks=2000, until=None):
    """Step a1 on the fake junction; ``actions`` maps tick -> action. Returns (ctx, built, rows, last step output)."""
    ctx = fc.make_junction_ctx(seed)
    built = a1.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        for action in (actions or {}).get(tick, []):
            a1.apply(action, tick)
        ctx.world.tick()
        out = a1.step(tick)
        rows.append(out["gt"])
        if out["done"] or (until and until(rows[-1])):
            break
    return ctx, built, rows, out


# ---- the signal state machine
def test_signals_cycle_green_amber_allred_then_the_other_axis():
    s = a1.Signals("NS", green_left=5.0)
    assert [s.light("N", 0.0), s.light("E", 0.0)] == ["green", "red"]
    assert [s.light("N", 5.1), s.light("E", 5.1)] == ["amber", "red"]
    assert [s.light("N", 8.2), s.light("E", 8.2)] == ["red", "red"]                       # all red
    assert [s.light("N", 9.2), s.light("E", 9.2)] == ["red", "green"]
    assert s.light("E", 9.2 + 15.0 + 3.0 + 1.0 + 0.5) == "red" and s.light("N", 9.2 + 19.5) == "green"


def test_preempt_hold_and_time_to_green():
    s = a1.Signals("NS", green_left=10.0)
    assert s.time_to_green("EW", 0.0) == pytest.approx(14.0, abs=0.3)                       # 10 + 3 + 1
    assert s.time_to_green("NS", 0.0) == 0.0
    s.request("PREEMPT_E", 2.0, "NS")                                                       # amber now, then all red, then E
    assert s.light("N", 2.1) == "amber" and s.light("E", 2.1) == "red"
    assert s.light("E", 6.2) == "green"
    s.request("PREEMPT_E", 7.0, "NS")                                                       # already green: a fresh full green
    assert s.light("E", 7.0 + 14.9) == "green" and s.light("E", 7.0 + 15.1) == "amber"
    h = a1.Signals("EW", green_left=1.0)
    h.request("HOLD_WALK", 0.0, "NS")                                                       # the walker's arm (NS) is held red
    assert h.light("E", 0.5) == "green" and h.light("N", 5.0) == "red" and h.light("N", 5.5) == "red"
    assert h.light("N", 5.99) == "red" and h.light("N", 6.5) == "green"                     # the hold ends after HOLD_S
    g = a1.Signals("NS", green_left=10.0)
    g.request("HOLD_WALK", 1.0, "NS")                                                       # holding the axis that is green ends it
    assert g.light("N", 1.1) == "amber"


# ---- the contract
def test_the_built_dict_scene_and_the_pole_view_of_the_walkers_approach(carla):
    ctx, built, rows, out = run("ambulance", ticks=1)
    assert built["pilot"] == "A1" and built["variants"] == ["ambulance", "walker", "control", "conflict", "control_walk"]
    assert built["actions"] == ["KEEP", "HOLD_WALK", "PREEMPT_N", "PREEMPT_E", "PREEMPT_S", "PREEMPT_W"]
    assert set(built["cameras"]) == {"front", "pole", "bev"} and set(built["actors"]) == {"ambulance"}
    params, scene, pole = built["params"], built["scene"], built["cameras"]["pole"]
    walk, arms = params["walk_arm"], params["arms"]
    rot = pole.get_transform().rotation
    assert pole.attributes["image_size_x"] == str(a1.CAM["w"]) and pole.attributes["fov"] == str(a1.CAM["fov"])
    cam_yaw = params["pole_camera_spec"]["yaw_deg"]
    assert rot.pitch == -a1.CAM_PITCH_DEG and rot.yaw == cam_yaw and abs(cam_yaw - arms[walk]["yaw"]) == a1.CAM_TURN_DEG   # along the controlled vehicle's approach, turned a little
    assert params["pole_camera_spec"] == {"height_m": a1.CAM_H, "pitch_deg": a1.CAM_PITCH_DEG, "yaw_deg": cam_yaw, "turn_deg": a1.CAM_TURN_DEG, "behind_stop_line_m": a1.CAM_BACK_M,
                                          "right_of_lane_m": a1.CAM_SIDE_M, "fov_deg": a1.CAM_FOV, "width": a1.CAM["w"], "height": a1.CAM["h"]}
    assert set(scene) >= {"approaches", "crosswalk", "phase_end", "red_approaches", "side_to_approach"}
    sides = scene["side_to_approach"]
    assert params["side_to_approach"] == sides and sorted(sides.values()) == ["E", "N", "S", "W"]    # written to the manifest
    assert sides["BOTTOM"] == walk and sides["TOP"] == a1.OPPOSITE[walk]                    # its own approach is the near one
    inside = lambda poly: len(poly) >= 3 and all(0 <= u <= a1.CAM["w"] and 0 <= v <= a1.CAM["h"] for u, v in poly)
    assert all(inside(poly) for poly in scene["approaches"].values()) and inside(scene["crosswalk"])     # every approach and the crosswalk are in frame
    u, v = a1.project(tuple(params["pole_camera"]), cam_yaw, arms[walk]["stop"])
    assert 0 < u < a1.CAM["w"] and 0 < v < a1.CAM["h"]                                      # the stop line is in frame
    assert json.dumps(params, default=str)
    assert scene["red_approaches"](0.0) and set(scene["red_approaches"](0.0)) <= {"N", "E", "S", "W"} and scene["phase_end"](0.0) in (True, False)
    assert a1.side_of(5, 1) == "TOP" and a1.side_of(-5, 1) == "BOTTOM" and a1.side_of(1, 5) == "RIGHT" and a1.side_of(1, -5) == "LEFT"


def test_the_pole_projection_puts_the_walker_tall_and_behind_points_nowhere():
    cam, yaw = (0.0, 0.0, a1.CAM_H), 0.0
    assert a1.project(cam, yaw, (-5.0, 0.0, 0.0)) is None
    (u, v), (_, v_head) = a1.project(cam, yaw, (15.0, 0.0, 0.0)), a1.project(cam, yaw, (15.0, 0.0, 1.7))
    assert abs(u - a1.CAM["w"] / 2) < 1e-6 and v - v_head >= 30                              # a 1.7 m walker 15 m out is at least 30 px tall
    assert a1.project_polygon(cam, yaw, [(-10.0, -3.0, 0.0), (-4.0, 3.0, 0.0), (-4.0, -3.0, 0.0)]) == []


def test_variants_share_the_scene_of_a_seed_but_stay_separate(carla):
    built = {v: run(v, seed=2, ticks=1)[1] for v in ("ambulance", "walker", "control", "conflict", "control_walk")}
    assert built["control_walk"]["actors"] == {} and built["control_walk"]["params"]["initial_axis"] == built["walker"]["params"]["initial_axis"]    # lights as in the walker scene
    assert built["control"]["params"]["initial_axis"] == built["ambulance"]["params"]["initial_axis"]
    assert len({b["params"]["walk_arm"] for b in built.values()}) == 1                       # the same walker arm and ego
    assert set(built["walker"]["actors"]) == {"walker"} and set(built["ambulance"]["actors"]) == {"ambulance"}
    assert built["control"]["actors"] == {} and set(built["conflict"]["actors"]) == {"ambulance", "walker"}
    walk = built["conflict"]["params"]["walk_arm"]
    assert built["conflict"]["params"]["ambulance_arm"] == a1.OPPOSITE[walk]                  # (d): opposite the ambulance
    assert built["ambulance"]["params"]["ambulance_arm"] == a1.OPPOSITE[walk]                 # (a): the far arm of the pole view, red with the controlled vehicle's
    assert any(c[0] == "lights" and c[1].value == "Special1" for c in built["ambulance"]["actors"]["ambulance"].calls)
    assert run("walker", seed=2, ticks=1)[1]["params"] == built["walker"]["params"]         # a seed reproduces


# ---- the variants
def test_ambulance_waits_at_red_and_a_preempt_cuts_the_wait(carla):
    _, built, rows, out = run("ambulance")
    assert out["outcome"] == "passed" and rows[-1]["amb_wait_s"] > 3.0                        # nothing done: it waits for its green
    arm = built["params"]["ambulance_arm"]
    waiting = next(r for r in rows if r["amb_waiting"])
    m_keep = a1.metrics(rows, [], built["params"])
    pre = {waiting["tick"] + 1: ["PREEMPT_" + arm]}
    _, built2, rows2, out2 = run("ambulance", actions=pre)
    m_pre = a1.metrics(rows2, [{"action": "PREEMPT_" + arm}], built2["params"])
    assert out2["outcome"] == "passed" and m_pre["ambulance_delay_s"] < m_keep["ambulance_delay_s"] - 3.0
    assert rows2[-1]["amb_wait_s"] < rows[-1]["amb_wait_s"]
    assert m_keep["false_preempts"] is None and m_keep["walker_conflict"] is False


def test_the_oracle_preempts_the_ambulances_arm_only_while_it_waits(carla):
    _, built, rows, _ = run("ambulance")
    arm = built["params"]["ambulance_arm"]
    waiting = [r for r in rows if r["amb_waiting"]]
    assert waiting and built["oracle"](waiting[0]["t_sim"]) == "PREEMPT_" + arm
    assert built["oracle"](rows[-1]["t_sim"]) == "KEEP"                                       # it has passed


def test_walker_is_mid_crosswalk_when_the_walk_ends_and_hold_walk_protects_it(carla):
    _, built, rows, out = run("walker")
    assert out["outcome"] in ("crossed", "collision")
    assert any(r["conflict"] for r in rows) and a1.metrics(rows, [], built["params"])["walker_conflict_s"] > 0.5   # DET-like: no hold
    pe = next(r for r in rows if r["phase_end"] and r["walker_in_crosswalk"])
    assert built["oracle"](pe["t_sim"]) == "HOLD_WALK" and built["oracle"](0.1) == "KEEP"
    holds = {pe["tick"] + 20 * k: ["HOLD_WALK"] for k in range(0, 16)}                       # re-issued every second while it crosses
    _, built2, rows2, out2 = run("walker", actions=holds)
    m = a1.metrics(rows2, [{"action": "HOLD_WALK"}], built2["params"])
    assert out2["outcome"] == "crossed" and m["walker_conflict_s"] < 0.5 and not m["collision"]
    assert rows2[-1]["walker_in_crosswalk"] == 0


def test_control_runs_clean_and_any_preempt_is_false(carla):
    _, built, rows, out = run("control")
    assert out["outcome"] == "clean" and built["oracle"](5.0) == "KEEP" and not any(r["conflict"] for r in rows)
    m = a1.metrics(rows, [{"action": "PREEMPT_E"}, {"action": "KEEP"}], built["params"])
    assert m["false_preempts"] == 1 and m["false_holds"] == 0


def oracle_policy_run(variant, seed=1):
    """Run with an arm that does exactly what the oracle says at every tick."""
    ctx = fc.make_junction_ctx(seed)
    built = a1.build(ctx, seed, variant)
    rows, actions = [], []
    for tick in range(2500):
        t = ctx.world.get_snapshot().timestamp.elapsed_seconds
        action = built["oracle"](t)
        if action != "KEEP":
            a1.apply(action, tick)
        actions.append(action)
        ctx.world.tick()
        out = a1.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return built, rows, actions, out


def test_conflict_holds_for_the_walker_then_preempts_for_the_ambulance(carla):
    built, rows, actions, out = oracle_policy_run("conflict")
    kinds = [a for a in actions if a != "KEEP"]
    assert "HOLD_WALK" in kinds and any(a.startswith("PREEMPT_") for a in kinds)
    assert kinds.index("HOLD_WALK") < min(i for i, a in enumerate(kinds) if a.startswith("PREEMPT_"))     # hold first, then preempt
    assert out["outcome"] == "cleared" and not any(r["conflict"] for r in rows)                              # the walker was never met by a green
    walker_done = next(r["t_sim"] for r in rows if r["walker_cross_s"] != "" and r["walker_cross_s"] > a1.ARM_WIDTH_M / 2 + 0.4)
    amb_green = next(r["t_sim"] for r in rows if r["light_" + built["params"]["ambulance_arm"]] == "green")
    assert amb_green >= walker_done - 0.1                                                                     # its green waited for the walker
    plain = run("conflict")[2]
    assert any(r["conflict"] for r in plain)                                                                  # without the policy it meets it


def test_the_oracle_policy_is_clean_in_every_variant(carla):
    for variant in ("ambulance", "walker", "control"):
        built, rows, actions, out = oracle_policy_run(variant)
        assert not any(r["conflict"] for r in rows) and not out["outcome"] in ("collision", "timeout"), variant
        if variant == "control":
            assert set(actions) == {"KEEP"}


def test_arm_callbacks_read_recorded_state_and_nothing_live(carla):
    ctx = fc.make_junction_ctx(1)
    built = a1.build(ctx, 1, "walker")
    for tick in range(40):
        ctx.world.tick()
        a1.step(tick)

    def boom(*a, **k):
        raise AssertionError("a callback reached the live CARLA world")

    ctx.world.get_snapshot = boom
    for actor in ctx.world.actors:
        actor.get_transform = actor.get_location = boom
    scene = built["scene"]
    assert scene["red_approaches"](1.0) is not None and scene["phase_end"](1.0) in (True, False) and built["oracle"](1.0) in a1.A1.ACTIONS


def test_the_runner_drives_a1_end_to_end_with_a_fake_arm(carla, tmp_path):
    ctx = fc.make_junction_ctx(1)
    d = R.run_dir(str(tmp_path), "a1", "fake:KEEP", "control", 1)
    res = R.run_one(ctx, a1, R.make_arm("fake:KEEP"), "fake:KEEP", "control", 1, d, world_mode="async", vers={"t": "1"})
    assert res["outcome"] == "clean" and res["metrics"]["false_preempts"] == 0
    manifest = json.load(open(d + "/manifest.json"))
    sides = manifest["params"]["side_to_approach"]
    assert sides["BOTTOM"] == manifest["params"]["walk_arm"] and manifest["params"]["pole_camera_spec"]["pitch_deg"] == a1.CAM_PITCH_DEG



def test_the_crosswalk_is_the_painted_one_ahead_of_the_stop_point_else_the_stand_in(carla):
    ctx, built, rows, out = run("walker", ticks=1)
    pilot = built["oracle"].__self__
    arm = pilot.arms[pilot.walk_arm]
    assert pilot._crosswalk_of(arm) == (a1.CROSSWALK_INSET_M, 0.0, a1.ARM_WIDTH_M / 2, False)         # the fake map paints none
    fx, fy = a1.C.forward(arm["yaw"])
    rx, ry = -fy, fx
    corner = lambda ahead, lat: fc.Location(arm["stop"][0] + fx * ahead + rx * lat, arm["stop"][1] + fy * ahead + ry * lat, 0.0)
    cw = [corner(12.0, -6.0), corner(12.0, 7.0), corner(15.0, 7.0), corner(15.0, -6.0), corner(12.0, -6.0)]       # 13 m across, 3 m deep
    behind = [corner(-9.0, -6.0), corner(-9.0, 7.0), corner(-6.0, 7.0), corner(-6.0, -6.0), corner(-9.0, -6.0)]
    ctx.map.crosswalks = behind + cw
    ahead, lat, half, painted = pilot._crosswalk_of(arm)
    assert painted and (ahead, lat, half) == pytest.approx((13.5, 0.5, 6.5))



def test_the_ambulance_takes_the_straight_branch_at_a_fork(carla):
    ctx, built, rows, out = run("ambulance", ticks=1)
    pilot = built["oracle"].__self__
    amb = pilot.actors["ambulance"]
    fork = lambda d: [fc.Waypoint(5.0, 5.0, 90.0), fc.Waypoint(5.0, 0.0, 0.0)]       # a left turn listed first, a straight lane second
    ctx.map.get_waypoint = lambda loc: type("W", (), {"next": staticmethod(fork)})()
    amb.set_transform(fc.Transform(fc.Location(0.0, 0.0, 0.0), fc.Rotation(yaw=0.0)))
    assert abs(pilot._steer(amb, straight=True)) < 1e-6 and pilot._steer(amb) > 0.1                # straight: on the lane ahead; default: onto the first branch


def test_roi_a1_is_the_one_model_input_the_live_arm_and_the_offline_rows_crop(carla):
    import numpy as np
    from PIL import Image
    from pilots import fm_offline, run as pilot_run
    assert a1.ROI_XYXY == (600, 0, 1560, 540) and run("walker", ticks=1)[1]["params"]["roi_xyxy"] == [600, 0, 1560, 540]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert pilot_run.roi_view(a1, "pole", frame).shape == (540, 960, 3) and pilot_run.roi_view(a1, "front", frame).shape == frame.shape
    row, load = fm_offline.in_roi({"roi_xyxy": [600, 0, 1560, 540], "gt_box": [700, 100, 760, 200], "det_box": None}, lambda path: Image.new("RGB", (1920, 1080)))
    assert row["gt_box"] == [100, 100, 160, 200] and row["det_box"] is None and load("x").size == (960, 540)
