"""The fake carla types are attribute-only like the real ones, and Pilot.spawn nudges sideways when a spot is taken."""
import pytest

from scenarios import b1, b3, c1
from scenarios import _common as C
from tests import fake_carla as fc


@pytest.mark.parametrize("make", [lambda: fc.Location(1, 2, 3), lambda: fc.Rotation(1, 2, 3), lambda: fc.Vector3D(1, 2, 3),
                                  lambda: fc.Transform(fc.Location(), fc.Rotation())])
def test_fake_carla_types_are_not_subscriptable_iterable_or_extensible(make):
    obj = make()
    with pytest.raises(TypeError):
        obj[0]
    with pytest.raises(TypeError):
        list(obj)
    with pytest.raises(AttributeError):
        obj.not_a_field = 1


def refuse_near(world, keep=lambda bp, loc: False):
    """try_spawn_actor refuses any pose within 0.4 m of lateral 0 (y == 0) for blueprints ``keep`` does not exempt, as a taken spot would."""
    real = world.try_spawn_actor

    def spawn(bp, transform, attach_to=None):
        if abs(transform.location.y) < 0.4 and not keep(bp, transform.location):
            return None
        return real(bp, transform, attach_to)
    world.try_spawn_actor = spawn
    world.spawn_actor = spawn


def test_spawn_nudges_sideways_and_records_the_pose(monkeypatch):
    fc.install(monkeypatch)
    ctx = fc.make_ctx(1)
    refuse_near(ctx.world)
    pilot = b1.B1(ctx, 1, "step_out")
    import carla
    actor = pilot.spawn("vehicle.mercedes.sprinter", carla.Transform(carla.Location(50.0, 0.0, 0.1), carla.Rotation(yaw=0.0)), name="van")
    pose = pilot.params["spawn_poses"]["van"]
    assert actor is pilot.actors["van"] and abs(pose["y"]) >= 0.4 and pose["x"] == 50.0 and abs(pose["nudge_right_m"]) <= 2.0
    # a spot free at the given height needs no nudge
    ctx2 = fc.make_ctx(1)
    pilot2 = b1.B1(ctx2, 1, "step_out")
    pilot2.spawn("vehicle.mercedes.sprinter", carla.Transform(carla.Location(50.0, 0.0, 0.1), carla.Rotation()), name="van")
    assert pilot2.params["spawn_poses"]["van"]["nudge_right_m"] == 0.0 and pilot2.params["spawn_poses"]["van"]["lift_m"] == 0.0


def test_spawn_lifts_before_it_moves_sideways_and_keeps_the_along_lane_distance(monkeypatch):
    fc.install(monkeypatch)
    import carla
    ctx = fc.make_ctx(1)
    real = ctx.world.try_spawn_actor
    ctx.world.try_spawn_actor = lambda bp, t, attach_to=None: None if t.location.z < 0.3 else real(bp, t, attach_to)     # only the ground-level pose is taken
    pilot = b3.B3(ctx, 1, "prop_only")
    pilot.spawn("vehicle.mercedes.sprinter", carla.Transform(carla.Location(30.0, 1.0, 0.0), carla.Rotation(yaw=90.0)), name="van")
    pose = pilot.params["spawn_poses"]["van"]
    assert pose["lift_m"] == 0.4 and pose["nudge_right_m"] == 0.0 and pose["z"] == pytest.approx(0.4)
    # yaw 90 faces +y, whose right is -x: a sideways nudge moves x and keeps the along-lane y
    ctx2 = fc.make_ctx(1)
    real2 = ctx2.world.try_spawn_actor
    ctx2.world.try_spawn_actor = lambda bp, t, attach_to=None: None if abs(t.location.x - 30.0) < 0.9 else real2(bp, t, attach_to)
    p2 = b3.B3(ctx2, 1, "prop_only")
    p2.spawn("vehicle.mercedes.sprinter", carla.Transform(carla.Location(30.0, 5.0, 0.0), carla.Rotation(yaw=90.0)), name="van")
    pose = p2.params["spawn_poses"]["van"]
    assert pose["y"] == 5.0 and abs(pose["x"] - 30.0) >= 0.9 and pose["nudge_right_m"] == pytest.approx(-(pose["x"] - 30.0), abs=1e-6)


def test_spawn_raises_loudly_when_nothing_fits(monkeypatch):
    fc.install(monkeypatch)
    import carla
    ctx = fc.make_ctx(1)
    ctx.world.try_spawn_actor = lambda bp, t, attach_to=None: None
    pilot = b1.B1(ctx, 1, "step_out")
    with pytest.raises(RuntimeError) as e:
        pilot.spawn("walker.pedestrian.0005", carla.Transform(carla.Location(10.0, 0.0, 0.1), carla.Rotation()), name="walker")
    assert "walker.pedestrian.0005" in str(e.value) and "18 attempts" in str(e.value)


def test_the_pilots_record_their_spawn_poses(monkeypatch):
    fc.install(monkeypatch)
    for module, variant, name in ((b1, "step_out", "walker"), (b3, "prop_child", "child"), (c1, "white", "white")):
        params = module.build(fc.make_ctx(1), 1, variant)["params"]
        assert name in params["spawn_poses"] and params["spawn_poses"][name]["nudge_right_m"] == 0.0
