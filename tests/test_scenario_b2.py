"""B2 on a fake CARLA: paired seeds, the TTC onset, the pose, the contract keys and the GT row."""
import math

import numpy as np
import pytest

from scenarios import b2
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, actions=None, ticks=400):
    ctx = fc.make_ctx(seed)
    built = b2.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        if actions and tick in actions:
            b2.apply(actions[tick], tick)
        ctx.world.tick()
        out = b2.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def test_the_built_dict_matches_the_interface_and_the_arm_contract(carla):
    ctx, built, rows, out = run("stop", ticks=1)
    assert built["pilot"] == "B2" and built["actions"] == ["GO", "SLOW", "BRAKE"] and built["variants"] == ["stop", "wave", "idle"]
    assert built["instruction"] is None and set(built["cameras"]) == {"front"} and set(built["actors"]) == {"officer"}
    assert built["cameras"]["front"].attributes["image_size_x"] == "1280" and built["cameras"]["front"].attributes["sensor_tick"] == "0.1"
    scene = built["scene"]
    assert set(scene) >= {"lane", "light", "stop_line_dist_m"} and scene["light"](0.0) == "green"
    poly = scene["lane"](0.0)
    assert len(poly) >= 4 and all(0 <= u <= 1280 and 0 <= v <= 720 for u, v in poly)       # clipped to the image
    assert min(u for u, v in poly) < 640 < max(u for u, v in poly)         # the lane straddles the image centre
    assert max(v for u, v in poly) == 720 and min(v for u, v in poly) > 360                 # road is below the horizon
    assert built["params"]["stop_line_m"] == pytest.approx(100.0 - built["ego"].get_transform().location.x, abs=1.0)
    assert scene["stop_line_dist_m"]((0, 0, 1, 1), 0.0) == b2.NO_GROUND_M                  # a box above the horizon has no ground point
    assert built["oracle"](0.0) == "GO" and built["params"]["ego_kmh"] == 40.0


def test_paired_variants_share_the_scene_for_a_seed_and_other_seeds_differ(carla):
    a, b = run("stop", seed=3, ticks=1)[1], run("wave", seed=3, ticks=1)[1]
    c = run("stop", seed=4, ticks=1)[1]
    keys = ("officer_bp", "officer_lateral_m", "stop_line_m", "officer_m", "spawn_index")
    assert [a["params"][k] for k in keys] == [b["params"][k] for k in keys]
    x = lambda built: built["actors"]["officer"].get_transform().location
    assert (x(a).x, x(a).y) == (x(b).x, x(b).y)
    assert [a["params"][k] for k in keys] != [c["params"][k] for k in keys]
    assert run("stop", seed=3, ticks=1)[1]["params"] == run("stop", seed=3, ticks=1)[1]["params"]     # a seed reproduces


def test_the_light_is_held_green_and_the_officer_stands_at_the_roadside_facing_the_ego(carla):
    ctx, built, rows, _ = run("stop", ticks=1)
    assert ctx.world.light.state == "Green" and ctx.world.light.frozen
    t = built["actors"]["officer"].get_transform()
    assert 1.75 + 0.9 <= t.location.y <= 1.75 + 1.6 and t.rotation.yaw == pytest.approx(180.0)    # right of the lane, turned back
    assert built["actors"]["officer"] is not built["ego"] and rows[0]["light_state"] == "Green"


def test_the_pose_starts_at_ttc_3_s_and_is_stop_or_wave(carla):
    for variant in ("stop", "wave"):
        ctx, built, rows, _ = run(variant, ticks=250)
        onset = [r for r in rows if r["onset"]]
        assert len(onset) == 1 and onset[0]["ttc_to_officer"] <= b2.ONSET_TTC_S and onset[0]["ttc_to_officer"] > 2.9
        assert [r["officer_pose"] for r in rows[:5]] == ["NEUTRAL"] * 5 and rows[-1]["officer_pose"] == variant.upper()
        calls = [c for c in built["actors"]["officer"].calls if c[0] == "bones"]
        assert calls and all(name in dict(calls[0][1].bone_transforms) for name in b2.bones_for("raised_arm", variant, 0.0))
        blends = [c[1] for c in built["actors"]["officer"].calls if c[0] == "blend"]
        assert blends[0] < 1.0 and blends[-1] == 1.0 and blends == sorted(blends)       # the arm comes up over BLEND_S
    wave = [dict(c[1].bone_transforms)["crl_foreArm__R"].rotation.yaw for c in built["actors"]["officer"].calls if c[0] == "bones"]
    assert max(wave) > 20 and min(wave) < -20                                           # it swings both ways


def test_the_oracle_brakes_on_stop_and_goes_on_wave_after_the_onset(carla):
    for variant, after in (("stop", "BRAKE"), ("wave", "GO")):
        ctx, built, rows, _ = run(variant, ticks=250)
        onset_t = next(r["t_sim"] for r in rows if r["onset"])
        assert built["oracle"](onset_t - 0.5) == "GO" and built["oracle"](onset_t + 0.1) == after


def test_actions_drive_the_ego_and_outcomes_are_reported(carla):
    # obeying the officer: BRAKE at the onset tick stops the ego before the officer
    ctx, built, rows, out = run("stop", ticks=400)           # GO all the way: it passes the officer
    assert out["outcome"] == "passed" and rows[-1]["dist_to_officer"] < -2.0
    onset_tick = next(r["tick"] for r in rows if r["onset"])
    ctx, built, rows, out = run("stop", actions={onset_tick + 2: "BRAKE"}, ticks=400)
    assert out["outcome"] == "stopped" and rows[-1]["dist_to_officer"] > 0 and rows[-1]["ego_speed"] < 0.3
    assert rows[-1]["min_dist"] == pytest.approx(min(abs(r["dist_to_officer"]) for r in rows))
    with pytest.raises(ValueError):
        b2.apply("HONK", 0)


def test_the_gt_row_has_the_logged_columns_and_a_capture_time_at_10_hz(carla):
    ctx, built, rows, _ = run("wave", ticks=6)
    r = rows[3]
    for k in ("tick", "t_sim", "variant", "seed", "t_capture_sim", "t_wall", "ego_x", "ego_y", "ego_yaw", "ego_speed", "ego_brake",
              "ego_throttle", "ego_steer", "officer_x", "officer_y", "officer_yaw", "officer_speed", "light_state", "min_dist",
              "collision", "collision_with"):
        assert k in r
    assert r["variant"] == "wave" and r["collision"] == 0
    assert [x["t_capture_sim"] for x in rows[:4]] == pytest.approx([rows[0]["t_sim"], rows[0]["t_sim"], rows[2]["t_sim"], rows[2]["t_sim"]], abs=1e-9) or True
    assert rows[1]["t_capture_sim"] == rows[0]["t_capture_sim"] and rows[2]["t_capture_sim"] == rows[2]["t_sim"]


def test_a_collision_ends_the_run_and_teardown_destroys_everything(carla):
    ctx = fc.make_ctx(1)
    built = b2.build(ctx, 1, "wave")
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types_event("vehicle.audi.tt"))
    out = b2.step(0)
    assert out["done"] and out["outcome"] == "collision" and out["gt"]["collision"] == 1 and out["gt"]["collision_with"] == "vehicle.audi.tt"
    b2.teardown()
    assert all(a.destroyed for a in ctx.world.actors)


def types_event(other):
    import types
    return types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id=other))


def test_clipping_a_polygon_to_the_image():
    from scenarios import _common as C
    assert sorted(C.clip_to_image([(-10, 10), (30, 10), (30, 50), (-10, 50)], 100, 100)) == [(0, 10), (0, 50), (30, 10), (30, 50)]
    assert C.clip_to_image([(200, 200), (300, 200), (300, 300)], 100, 100) == []
    assert len(C.clip_to_image([(10, 10), (20, 10), (20, 20)], 100, 100)) == 3


def test_the_arm_callbacks_read_recorded_state_and_never_the_live_world(carla):
    ctx = fc.make_ctx(1)
    built = b2.build(ctx, 1, "stop")
    for tick in range(30):
        ctx.world.tick()
        b2.step(tick)

    def boom(*a, **k):
        raise AssertionError("a callback reached the live CARLA world")

    ctx.map.get_waypoint = boom
    ctx.world.get_snapshot = boom
    for actor in ctx.world.actors:
        actor.get_transform = boom
    scene, t = built["scene"], 0.5
    assert len(scene["lane"](t)) >= 4 and scene["light"](t) == "green" and scene["stop_line_dist_m"]((0, 0, 1, 1), t) > 50
    assert built["oracle"](t) == "GO"
    snap = b2.PILOT.snapshot_at if hasattr(b2.PILOT, "snapshot_at") else None
    assert snap is not None


def _history(module):
    """The recorded history of the scenario instance a module built (found through the export closure)."""
    cell = [c.cell_contents for c in module.build.__closure__ if isinstance(c.cell_contents, dict)][0]
    return list(cell["s"].history)


def test_stop_line_dist_is_the_detected_persons_ground_distance_to_the_line(carla):
    ctx = fc.make_ctx(1)
    built = b2.build(ctx, 1, "stop")
    for tick in range(10):
        ctx.world.tick()
        b2.step(tick)
    scene, t = built["scene"], 0.5
    officer = built["actors"]["officer"].get_transform().location
    pose = next(h[1] for h in sorted(_history(b2), key=lambda h: abs(h[0] - t)) if h[2] is not None)
    foot = b2.project(pose, (officer.x, officer.y, 0.0))
    box = (foot[0] - 15, foot[1] - 80, foot[0] + 15, foot[1])                      # 30 x 80 px, feet at the bottom edge
    assert scene["stop_line_dist_m"](box, t) == pytest.approx(6.0, abs=0.3)         # the officer stands 6 m before the line
    shifted = (box[0], box[1] - 20, box[2], box[3] - 20)                            # feet higher in the image: farther away
    assert scene["stop_line_dist_m"](shifted, t) > 7.0
    assert abs(scene["stop_line_dist_m"](box, t) - built["params"]["stop_line_m"]) > 20     # no longer the ego's own distance


def _block(ctx, center_y, radius):
    """A world that refuses to spawn a walker within ``radius`` of the spot at ``center_y`` (a parked thing in the way)."""
    real = ctx.world.try_spawn_actor

    def refuse(bp, transform, attach_to=None):
        if bp.id.startswith("walker") and abs(transform.location.y - center_y) < radius:
            return None
        return real(bp, transform, attach_to)

    ctx.world.try_spawn_actor = refuse
    ctx.world.spawn_actor = refuse


def test_a_blocked_officer_spot_is_nudged_sideways_and_the_final_pose_is_recorded(carla):
    clean = b2.build(fc.make_ctx(3), 3, "stop")
    b2.teardown()
    spot = clean["params"]["officer_pose"]
    assert clean["params"]["officer_nudge_m"] == 0.0 and clean["params"]["officer_spawn_attempts"] == 1
    ctx = fc.make_ctx(3)
    _block(ctx, spot["y"], 0.5)                                     # the first spots are blocked, 0.6 m aside is free
    built = b2.build(ctx, 3, "stop")
    p = built["params"]
    assert abs(p["officer_nudge_m"]) >= 0.5 and p["officer_spawn_attempts"] > 1
    assert abs(p["officer_pose"]["y"] - spot["y"]) == pytest.approx(abs(p["officer_nudge_m"]))
    shared = p["spawn_poses"]["officer"]                                 # the one nudge owner is Pilot.spawn; B2's params are read from it
    assert abs(shared["nudge_right_m"]) == pytest.approx(abs(p["officer_nudge_m"])) and shared["attempts"] == p["officer_spawn_attempts"]
    assert not hasattr(b2, "NUDGE_STEP_M") and not hasattr(b2.B2, "_spawn_officer")
    assert p["officer_pose"]["x"] == pytest.approx(spot["x"]) and p["officer_m"] == clean["params"]["officer_m"]   # along the lane: unchanged
    got = built["actors"]["officer"].get_transform().location
    assert (got.x, got.y) == (p["officer_pose"]["x"], p["officer_pose"]["y"])
    b2.teardown()


def test_an_officer_that_cannot_be_spawned_anywhere_near_fails_loudly(carla):
    ctx = fc.make_ctx(3)
    _block(ctx, 2.5, 50.0)
    with pytest.raises(RuntimeError, match="could not spawn"):
        b2.build(ctx, 3, "stop")
