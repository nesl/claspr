"""Each pilot's scene runs through the DET and DET+HUMAN arms (flash: every B1 det_human run raised on lane())."""
import time

import pytest

from runners import fm_loop as fl
from scenarios import b1, b3, c1, c2
from tests import fake_carla as fc

PERSON = {"cls": "person", "conf": 0.9, "box": (600.0, 400.0, 640.0, 500.0)}
CAR = {"cls": "car", "conf": 0.9, "box": (600.0, 380.0, 700.0, 460.0)}


def wait(arm, n, timeout=5.0):
    out, end = [], time.monotonic() + timeout
    while len(out) < n and time.monotonic() < end:
        out += arm.poll(0.0)
        time.sleep(0.01)
    return out


@pytest.mark.parametrize("module,variant,dets", [(b1, "step_out", [PERSON]), (b1, "parallel", [PERSON]), (b3, "prop_child", [PERSON]),
                                                  (c1, "white", [CAR]), (c1, "grey_left", [CAR]), (c2, "taper", [CAR])])
@pytest.mark.parametrize("arm_name", ["det", "det_human0", "det_human30"])
def test_the_scene_resolves_and_the_arm_decides_after_some_ticks(monkeypatch, module, variant, dets, arm_name):
    fc.install(monkeypatch)
    ctx = fc.make_ctx(1)
    built = module.build(ctx, 1, variant)
    for tick in range(40):
        ctx.world.tick()
        module.step(tick)
    arm = fl.make_arm(arm_name, detector=lambda frame: dets)
    arm.reset(built, 1, variant)
    arm.on_frame("front", ctx.world.get_snapshot().timestamp.elapsed_seconds, "frame")
    out = wait(arm, 1)
    arm.close()
    assert out and not arm.error and out[0]["action"]


def test_ego_at_tolerates_bare_transforms_and_picks_the_nearest_timed_entry():
    a, b = fc.Transform(fc.Location(1.0, 0.0, 0.0)), fc.Transform(fc.Location(2.0, 0.0, 0.0))
    import types
    me = types.SimpleNamespace(history=[a, b], ego=None)
    assert b1.B1._ego_at(me, 0.0) is b                                            # bare transforms: the newest (the old code raised here)
    me.history = [(0.0, a), (1.0, b)]
    assert b1.B1._ego_at(me, 0.2) is a and b3.B3._ego_at(me, 0.9) is b


@pytest.mark.parametrize("module,variant", [(c1, "white"), (c1, "grey_left"), (c2, "taper"), (b1, "step_out"), (b3, "prop_child")])
def test_lane_works_on_a_world_whose_carla_types_have_no_getitem(monkeypatch, module, variant):
    """flash: lane() handed carla objects to project(), which indexes a pose tuple; the real types cannot be indexed, so neither can the fakes."""
    fc.install(monkeypatch)
    for cls in (fc.Location, fc.Rotation, fc.Transform, fc.Vector3D):
        assert not hasattr(cls, "__getitem__") and not hasattr(cls, "__iter__")
    ctx = fc.make_ctx(1)
    built = module.build(ctx, 1, variant)
    for tick in range(60):
        ctx.world.tick()
        module.step(tick)
    for t in (0.0, ctx.world.get_snapshot().timestamp.elapsed_seconds):
        poly = built["scene"]["lane"](t)
        assert len(poly) >= 4 and all(0 <= u <= 1280 and 0 <= v <= 720 for u, v in poly)


@pytest.mark.parametrize("module,variant", [(c1, "white"), (c2, "taper"), (b1, "step_out"), (b3, "prop_child")])
def test_the_corridor_is_narrower_than_the_full_lane_and_det_lane_uses_the_full_one(monkeypatch, module, variant):
    fc.install(monkeypatch)
    ctx = fc.make_ctx(1)
    built = module.build(ctx, 1, variant)
    for tick in range(60):
        ctx.world.tick()
        module.step(tick)
    t = ctx.world.get_snapshot().timestamp.elapsed_seconds
    corridor, full = built["scene"]["lane"](t), built["scene"]["lane_full"](t)
    width = lambda poly: max(u for u, v in poly if v == max(v for _, v in poly)) - min(u for u, v in poly if v == max(v for _, v in poly))
    assert 0 < width(corridor) < width(full)
    arm = fl.make_arm("det_lane", detector=lambda frame: [])
    arm.reset(built, 1, variant)
    assert arm.backend.scene["lane"] is built["scene"]["lane_full"]
    arm.close()


@pytest.mark.parametrize("module,variant,rule", [(b1, "step_out", "B1"), (b3, "prop_child", "B3"), (c1, "white", "C1"), (c2, "taper", "C2")])
@pytest.mark.parametrize("arm_name", ["det", "det_lane"])
def test_the_dumped_polygons_give_the_live_decision_offline(monkeypatch, tmp_path, module, variant, rule, arm_name):
    import json

    from pilots import dump_bank as D
    fc.install(monkeypatch)
    ctx = fc.make_ctx(1)
    built = module.build(ctx, 1, variant)
    for tick in range(60):
        ctx.world.tick()
        module.step(tick)
    t = ctx.world.get_snapshot().timestamp.elapsed_seconds
    frame = {"level": "L1", "variant": variant, "seed": 1, "k": -2, "lanes_px": D.lanes_px(built, t)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"frames": [frame]}))
    D.write_lanes_px(str(manifest), "x")
    dumped = json.load(open(tmp_path / "lanes_px.json"))["x_L1_%s_s1_-2" % variant]
    assert dumped["ego_width_m"] == 2.0
    live = fl.resolve(fl.arm_scene(built["scene"], arm_name), t)
    offline = dict(live, **fl.scene_from_bank(dumped, arm_name))
    for dets in ([PERSON], [CAR], [dict(PERSON, box=(300.0, 380.0, 330.0, 470.0))], []):
        assert fl.RULES[rule](dets, offline) == fl.RULES[rule](dets, live)
    assert offline["lane"] == [list(p) for p in live["lane"]]
