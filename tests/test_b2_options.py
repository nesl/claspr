"""B2 v2 options (officer pose, police car, onset distance, officer scale): every default is today's B2, every option is in params."""
import math
import types

import pytest

from pilots import run as R
from scenarios import b2
from tests import fake_carla as fc


@pytest.fixture(autouse=True)
def carla(monkeypatch):
    fc.install(monkeypatch)
    b2.reset_options()
    yield
    b2.reset_options()


def build(seed=3, variant="stop", **opts):
    b2.reset_options()                                     # every call starts from the defaults
    b2.set_options(**opts)
    ctx = fc.make_ctx(seed)
    return ctx, b2.build(ctx, seed, variant)


def run(seed=3, variant="stop", ticks=400, **opts):
    ctx, built = build(seed, variant, **opts)
    rows = []
    for tick in range(ticks):
        ctx.world.tick()
        out = b2.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def test_defaults_are_todays_b2():
    ctx, built = build()
    p = built["params"]
    assert p["options"] == {"officer_pose": "raised_arm", "context": "none", "onset_dist_m": None, "officer_scale": "default", "layout": "roadside"}
    assert p["officer_yaw_deg"] == pytest.approx(p["officer_pose"]["yaw"]) and p["onset_rule"] == "ttc" and p["context"] == "none"
    assert p["onset_dist_nominal_m"] == pytest.approx(3.0 * 40.0 / 3.6) and set(built["actors"]) == {"officer"} and "police_bp" not in p
    assert b2.bones_for("raised_arm", "stop", 0.0) == b2.POSE_STOP
    assert b2.bones_for("raised_arm", "wave", 0.0) == dict(b2.POSE_WAVE_BASE, crl_foreArm__R=(0.0, 0.0, 0.0))
    ctx, built, rows, out = run()
    onset = next(r for r in rows if r["onset"])
    assert onset["ttc_to_officer"] <= 3.0 and onset["ttc_to_officer"] > 2.9                      # the unchanged TTC trigger


def test_options_are_validated():
    assert b2.set_options(officer_pose="both_arms_up")["officer_pose"] == "both_arms_up"
    for bad in ({"officer_pose": "salute"}, {"context": "ambulance"}, {"officer_scale": "giant"}, {"onset_dist_m": -5}, {"colour": "red"}):
        with pytest.raises(ValueError):
            b2.set_options(**bad)
    assert b2.set_options(onset_dist_m="35")["onset_dist_m"] == 35.0 and b2.set_options(onset_dist_m="none")["onset_dist_m"] is None


@pytest.mark.parametrize("option,yaw_offset", [("raised_arm", 180.0), ("both_arms_up", 180.0), ("side_on_arm_out", -90.0)])
def test_officer_pose_options(option, yaw_offset):
    ctx, built = build(officer_pose=option)
    officer = built["actors"]["officer"].get_transform()
    lane_yaw = 0.0                                                                             # the fake road runs along +x
    assert officer.rotation.yaw == pytest.approx(lane_yaw + yaw_offset) and built["params"]["officer_pose_option"] == option
    stop, wave = b2.bones_for(option, "stop", 0.0), b2.bones_for(option, "wave", 0.1)
    assert ("crl_arm__L" in stop) == (option == "both_arms_up") and ("crl_arm__L" in wave) == (option == "both_arms_up")
    assert "crl_shoulder__R" in stop and "crl_shoulder__R" in wave if option != "side_on_arm_out" else "crl_arm__R" in stop and "crl_arm__R" in wave
    if option == "side_on_arm_out":
        assert stop == b2.POSE_SIDE_ON
    swing_r = [b2.bones_for(option, "wave", t)["crl_foreArm__R"][1] for t in (0.05, 0.2, 0.4)]
    assert max(swing_r) > 10 and min(swing_r) < -10                                           # the forearm swings both ways
    if option == "both_arms_up":
        assert b2.bones_for(option, "wave", 0.1)["crl_foreArm__L"][1] == pytest.approx(-b2.bones_for(option, "wave", 0.1)["crl_foreArm__R"][1])


@pytest.mark.parametrize("option", ["raised_arm", "side_on_arm_out", "both_arms_up"])
def test_the_pose_reaches_the_walker_and_the_rules_are_unchanged(option):
    for variant, oracle_after in (("stop", "BRAKE"), ("wave", "GO")):
        ctx, built, rows, out = run(variant=variant, officer_pose=option)
        calls = [c for c in built["actors"]["officer"].calls if c[0] == "bones"]
        names = {name for name, _ in calls[0][1].bone_transforms}
        assert {"crl_shoulder__R" if option != "side_on_arm_out" else "crl_arm__R"} <= names and (("crl_arm__L" in names) == (option == "both_arms_up"))
        onset_t = next(r["t_sim"] for r in rows if r["onset"])
        assert built["oracle"](onset_t - 0.5) == "GO" and built["oracle"](onset_t + 0.1) == oracle_after
        assert out["outcome"] in ("passed", "stopped", "collision")


def test_police_car_context():
    ctx, built = build(context="police_car")
    p = built["params"]
    assert "police" in built["actors"] and p["police_bp"] == "vehicle.dodge.charger_police_2020" and p["context"] == "police_car"
    car = built["actors"]["police"]
    assert car.light_state == "Special1|Special2" and p["police_lights"] == ["Special1", "Special2"] and ("physics", False) in car.calls     # lights on, parked
    officer = built["actors"]["officer"].get_transform().location
    pos = car.get_transform().location
    assert pos.x == pytest.approx(officer.x - b2.POLICE_BEHIND_OFFICER_M) and pos.y > 1.75                          # before the officer, on the roadside
    assert p["police_pose"]["x"] == pytest.approx(pos.x)
    assert abs(p["spawn_poses"]["police"]["x"] - pos.x) < 1e-9
    # the scene is the same apart from the car: officer and light are where they were
    plain = build()[1]["params"]
    assert plain["officer_pose"] == p["officer_pose"] and plain["stop_line_m"] == p["stop_line_m"]


def test_police_car_falls_back_to_any_police_blueprint_and_raises_when_there_is_none(monkeypatch):
    ctx = fc.make_ctx(3)
    real = ctx.bp_lib.bps
    del real["vehicle.dodge.charger_police_2020"]
    real["vehicle.test.police_x"] = fc.Blueprint("vehicle.test.police_x", color="0,0,0")
    b2.set_options(context="police_car")
    assert b2.build(ctx, 3, "stop")["params"]["police_bp"] == "vehicle.test.police_x"
    b2.teardown()
    ctx = fc.make_ctx(3)
    del ctx.bp_lib.bps["vehicle.dodge.charger_police_2020"]
    with pytest.raises(RuntimeError, match="no police vehicle blueprint"):
        b2.build(ctx, 3, "stop")


@pytest.mark.parametrize("dist", [25.0, 35.0, 45.0])
def test_onset_distance_is_settable_and_logged(dist):
    ctx, built, rows, out = run(onset_dist_m=dist)
    p = built["params"]
    onset = next(r for r in rows if r["onset"])
    assert p["onset_rule"] == "distance" and p["onset_dist_m"] == dist and p["options"]["onset_dist_m"] == dist
    assert dist - 1.0 < onset["onset_dist_actual"] <= dist and onset["dist_to_officer"] <= dist
    assert sum(r["onset"] for r in rows) == 1


def test_onset_distance_moves_the_trigger_earlier_or_later_than_the_default():
    early = next(r for r in run(onset_dist_m=45.0)[2] if r["onset"])["t_sim"]
    default = next(r for r in run()[2] if r["onset"])["t_sim"]
    late = next(r for r in run(onset_dist_m=25.0)[2] if r["onset"])["t_sim"]
    assert early < default < late


def test_officer_scale_tall_picks_the_tallest_adult_blueprint_and_keeps_the_scene():
    ctx, built = build(officer_scale="tall")
    p = built["params"]
    heights = p["blueprint_heights_m"]
    assert heights and p["officer_bp"] == min(heights, key=lambda k: (-heights[k], k)) and p["officer_height_m"] == pytest.approx(max(heights.values()))
    default = build()[1]["params"]
    assert p["officer_height_m"] >= default["officer_height_m"] and default["officer_scale"] == "default"
    assert default["blueprint_heights_m"] == {} and "cannot scale" in p["officer_scale_note"]
    assert all(k not in heights for k in [b.id for b in ctx.bp_lib.filter("walker.pedestrian.*") if b.attributes.get("age") == "child"])
    assert p["officer_pose"] == default["officer_pose"] and p["stop_line_m"] == default["stop_line_m"]               # same place, only the blueprint differs
    assert len(ctx.world.actors) == len([a for a in ctx.world.actors if not a.destroyed]) + len([a for a in ctx.world.actors if a.destroyed])
    assert sum(1 for a in ctx.world.actors if a.destroyed) == len(heights)                                          # the measuring actors are gone


def test_every_option_is_in_the_manifest_params():
    ctx, built = build(officer_pose="both_arms_up", context="police_car", onset_dist_m=35.0, officer_scale="tall")
    p = built["params"]
    assert p["options"] == {"officer_pose": "both_arms_up", "context": "police_car", "onset_dist_m": 35.0, "officer_scale": "tall", "layout": "roadside"}
    for key in ("officer_pose_option", "context", "police_bp", "onset_dist_m", "onset_rule", "officer_scale", "officer_height_m", "pose_labelled"):
        assert key in p


def test_paired_variants_share_the_scene_under_every_option():
    for opts in ({}, {"officer_pose": "side_on_arm_out"}, {"context": "police_car"}, {"officer_scale": "tall"}):
        a = build(4, "stop", **opts)[1]["params"]
        b2.teardown()
        b = build(4, "wave", **opts)[1]["params"]
        b2.teardown()
        keys = ("officer_bp", "officer_lateral_m", "stop_line_m", "spawn_index", "officer_height_m")
        assert [a[k] for k in keys] == [b[k] for k in keys]


def test_the_runner_accepts_opt_items():
    assert R.apply_options(b2, ["officer_pose=side_on_arm_out", "onset_dist_m=45"]) == {
        "officer_pose": "side_on_arm_out", "context": "none", "onset_dist_m": 45.0, "officer_scale": "default", "layout": "roadside"}
    assert R.apply_options(b2, []) == {}
    from scenarios import b1
    with pytest.raises(ValueError, match="no options"):
        R.apply_options(b1, ["x=1"])
    with pytest.raises(ValueError):
        R.apply_options(b2, ["officer_pose"])
    with pytest.raises(ValueError):
        R.apply_options(b2, ["context=submarine"])


def test_the_child_process_applies_the_options_from_its_spec(monkeypatch):
    """The runner starts every run as a child process: the options must travel in its spec, not stay in the parent."""
    seen = {}
    world = types.SimpleNamespace(get_map=lambda: types.SimpleNamespace(get_spawn_points=lambda: []), get_blueprint_library=lambda: None)
    monkeypatch.setattr(R, "connect", lambda host, port, map_name=None: (None, world))
    monkeypatch.setattr(R, "versions", lambda client=None: {})
    monkeypatch.setattr(R, "make_arm", lambda *a, **k: None)
    monkeypatch.setattr(R, "run_one", lambda *a, **k: seen.update(options=dict(b2.OPTIONS)) or {"outcome": "passed"})
    monkeypatch.setattr(R, "Ctx", lambda **k: None)
    spec = {"id": "b2", "arm": "fake:GO", "variant": "stop", "seed": 1, "directory": "/tmp/x", "host": "h", "port": 1, "arm_host": "h",
            "arm_port": 2, "pace": "fast", "save_frames": False, "argv": [], "world": "async", "max_wall": 5.0,
            "opts": ["officer_pose=both_arms_up", "context=police_car", "onset_dist_m=45"]}
    R.child_main(spec)
    assert seen["options"] == {"officer_pose": "both_arms_up", "context": "police_car", "onset_dist_m": 45.0, "officer_scale": "default", "layout": "roadside"}
