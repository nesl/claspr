"""The shared contract of the in-loop pilot scenarios (``scenarios/<id>.py``), after docs/scenario_interface.md.

A pilot module exposes ``build(ctx, seed, variant)``, ``step(tick)``, ``apply(action, tick)``, ``teardown()``; here they are
made from one :class:`Pilot` subclass by ``export(globals(), TheClass)`` (one scenario per process, so the module keeps it).

    built = build(ctx, seed, variant)    # {ego, actors, cameras, variants, instruction, actions, params}
    out = step(tick)                     # after world.tick(): {done, outcome, gt}; gt is the per-tick GT row
    apply(action, tick)                  # the arm's decision (the pilot's enum) becomes ego/world controls
    teardown()

Paired variants share seeds: every placement and timing is drawn from ``ctx.rng`` in a fixed order before the variant is
looked at, so a seed gives the same scene and only the scripted behaviour differs.

The GT row (the runner writes it as gt.csv): tick, t_sim, variant, seed, t_capture_sim (sim time of the newest camera frame),
t_wall, ego_x/_y/_yaw/_speed/_brake/_throttle/_steer, then ``<name>_x/_y/_yaw/_speed`` per actor (sorted), the pilot's own
fields, and collision / collision_with.
"""
import collections
import math
import time
from dataclasses import dataclass


NUDGE_MAX_M, NUDGE_STEP_M = 2.0, 0.5
FRONT_CAMERA_X_M, FRONT_CAMERA_Z_M = 1.5, 1.6            # the front camera's mount on the ego, also the segmentation camera's


def kmh(v):
    """km/h to m/s."""
    return v / 3.6


def ttc(distance, speed):
    """Time to cover ``distance`` at ``speed``; infinite when not closing."""
    return distance / speed if speed > 0.1 else math.inf


def forward(yaw_deg):
    """The ground-plane unit vector of a CARLA yaw."""
    a = math.radians(yaw_deg)
    return math.cos(a), math.sin(a)


def along(origin, point, yaw_deg):
    """Distance of ``point`` from ``origin`` along the heading ``yaw_deg`` (negative: behind)."""
    fx, fy = forward(yaw_deg)
    return (point.x - origin.x) * fx + (point.y - origin.y) * fy


def speed_of(actor):
    v = actor.get_velocity()
    return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)


def actor_row(prefix, actor):
    t = actor.get_transform()
    return {prefix + "_x": t.location.x, prefix + "_y": t.location.y, prefix + "_yaw": t.rotation.yaw,
            prefix + "_speed": speed_of(actor)}


def clip_to_image(polygon, width, height):
    """The part of a pixel polygon inside ``[0, width] x [0, height]`` (Sutherland-Hodgman); [] when nothing is inside."""
    def clip(points, inside, cut):
        out = []
        for a, b in zip(points, points[1:] + points[:1]):
            if inside(b):
                if not inside(a):
                    out.append(cut(a, b))
                out.append(b)
            elif inside(a):
                out.append(cut(a, b))
        return out

    def at_x(x):
        return lambda a, b: (x, a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))

    def at_y(y):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]), y)

    pts = list(polygon)
    for inside, cut in ((lambda p: p[0] >= 0, at_x(0)), (lambda p: p[0] <= width, at_x(width)),
                        (lambda p: p[1] >= 0, at_y(0)), (lambda p: p[1] <= height, at_y(height))):
        if not pts:
            return []
        pts = clip(pts, inside, cut)
    return pts


def lights_ahead(world, waypoint, distance):
    """Traffic lights that govern ``waypoint`` within ``distance`` metres along its lane, as CARLA reports them."""
    return world.get_traffic_lights_from_waypoint(waypoint, distance)


def pick_walker(ctx, child=False):
    """A walker blueprint of the wanted age, chosen with the run's rng from the sorted ids (so a seed gives the same one)."""
    ids = sorted(bp.id for bp in ctx.bp_lib.filter("walker.pedestrian.*")
                 if (bp.get_attribute("age").as_str() if bp.has_attribute("age") else "adult") == ("child" if child else "adult"))
    if not ids:
        raise RuntimeError("no {} walker blueprint in this CARLA".format("child" if child else "adult"))
    return ctx.bp_lib.find(ids[int(ctx.rng.integers(len(ids)))])


@dataclass
class Control:
    """The ego's commanded speed (m/s) and brake; the pilot turns it into controls every tick."""
    target_speed: float = 0.0
    brake: float = 0.0


class Pilot:
    """One scenario instance. Subclasses set ``id``, ``VARIANTS``, ``ACTIONS`` and implement ``_build`` / ``_step`` / ``_apply``."""
    id = None
    VARIANTS = ()
    ACTIONS = ()
    INSTRUCTION = None
    MAX_S = 60.0              # a run that has not ended after this much simulated time is a "timeout"

    def __init__(self, ctx, seed, variant):
        if variant not in self.VARIANTS:
            raise ValueError("{}: unknown variant {!r} (one of {})".format(self.id, variant, ", ".join(self.VARIANTS)))
        self.ctx, self.seed, self.variant = ctx, seed, variant
        self.world = ctx.world
        self.ego, self.actors, self.cameras, self.params = None, {}, {}, {}
        self._owned = []
        self.control = Control()
        self.snapshots = collections.deque(maxlen=200)   # the last GT rows: what other threads (the arm bridge) read, never live CARLA
        self.collided, self.collisions = None, []       # the first thing hit, and everything hit (type ids)
        self.done, self.outcome = False, None
        self._t_capture, self._t0 = 0.0, None

    def opt(self, name, default=None):
        """A scene option (``ctx.options``), converted to the type of ``default``; options never change what the seed draws, only what is done with it."""
        value = getattr(self.ctx, "options", {}).get(name, default)
        if value is None or default is None or isinstance(value, type(default)):
            return value
        return type(default)(float(value)) if isinstance(default, int) and not isinstance(default, bool) else type(default)(value)

    # -- the runner's side
    def build(self):
        self._build()
        if getattr(self.ctx, "options", None):
            self.params["options"] = dict(self.params.get("options", {}), **self.ctx.options)
        self._collision_sensor()
        return {"ego": self.ego, "actors": dict(self.actors), "cameras": dict(self.cameras), "variants": list(self.VARIANTS),
                "instruction": self.INSTRUCTION, "actions": list(self.ACTIONS), "params": dict(self.params)}

    def step(self, tick):
        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        self._t0 = t_sim if self._t0 is None else self._t0
        if tick % max(1, self.ctx.tick_hz // self.ctx.cam_hz) == 0:
            self._t_capture = t_sim
        extra = self._step(tick) or {}
        self._drive()
        ctl = self.ego.get_control()
        gt = {"tick": tick, "t_sim": t_sim, "variant": self.variant, "seed": self.seed, "t_capture_sim": self._t_capture,
              "t_wall": time.monotonic(), **actor_row("ego", self.ego), "ego_brake": ctl.brake, "ego_throttle": ctl.throttle,
              "ego_steer": ctl.steer}
        for name in sorted(self.actors):
            gt.update(actor_row(name, self.actors[name]))
        gt.update(extra)
        gt.update(collision=int(self.collided is not None), collision_with=self.collided or "")
        self.snapshots.append(gt)
        if not self.done and self.collided is not None:
            self.done, self.outcome = True, self._collision_outcome()
        elif not self.done and t_sim - self._t0 >= self.MAX_S:
            self.done, self.outcome = True, "timeout"
        return {"done": self.done, "outcome": self.outcome, "gt": gt}

    def apply(self, action, tick):
        if action not in self.ACTIONS:
            raise ValueError("{}: unknown action {!r} (one of {})".format(self.id, action, ", ".join(self.ACTIONS)))
        self._apply(action, tick)

    def teardown(self):
        for actor in list(self.actors.values()) + self._owned + list(self.cameras.values()) + ([self.ego] if self.ego else []):
            try:
                actor.destroy()
            except RuntimeError:
                pass
        self.actors, self.cameras, self._owned, self.ego = {}, {}, [], None

    def snapshot_at(self, t):
        """The recorded GT row nearest to sim time ``t`` (thread-safe: reads copies of rows ``step`` already wrote), or None."""
        rows = list(self.snapshots)
        return min(rows, key=lambda r: abs(r["t_sim"] - t)) if rows else None

    # -- helpers for subclasses
    def spawn(self, blueprint, transform, name=None, lifts=(0.0, 0.4), **attributes):
        """Spawn a blueprint (id or object) at ``transform``; tracked as actor ``name`` (None: owned but not in the GT row).

        When the spot is taken (walkers and vans do fail on a curb or a prop) retry sideways, keeping the along-lane distance, up to
        ``NUDGE_MAX_M`` either side in ``NUDGE_STEP_M`` steps, each at the given height and then at each of ``lifts`` metres higher; the pose that took is
        recorded in ``params['spawn_poses'][name]`` (x, y, z, yaw, nudge_right_m along the transform's own right, lift_m, attempts) and nothing fitting raises with every attempt listed."""
        import carla

        bp = self.ctx.bp_lib.find(blueprint) if isinstance(blueprint, str) else blueprint
        for key, value in attributes.items():
            bp.set_attribute(key, str(value))
        t = transform
        yaw = math.radians(t.rotation.yaw)
        rx, ry = -math.sin(yaw), math.cos(yaw)                       # CARLA: y is to the right, so right = (-sin yaw, cos yaw)
        steps = int(round(NUDGE_MAX_M / NUDGE_STEP_M))
        offsets = [0.0] + [sign * NUDGE_STEP_M * k for k in range(1, steps + 1) for sign in (1, -1)]
        tried = []
        for side in offsets:
            for lift in lifts:
                loc = carla.Location(t.location.x + rx * side, t.location.y + ry * side, t.location.z + lift)
                actor = self.world.try_spawn_actor(bp, carla.Transform(loc, t.rotation))
                tried.append((round(side, 2), lift))
                if actor is not None:
                    key = name or "%s#%d" % (bp.id, len(self._owned))
                    self.params.setdefault("spawn_poses", {})[key] = {
                        "bp": bp.id, "x": loc.x, "y": loc.y, "z": loc.z, "yaw": t.rotation.yaw, "nudge_right_m": side, "lift_m": lift, "attempts": len(tried)}
                    if name:
                        self.actors[name] = actor
                    else:
                        self._owned.append(actor)
                    return actor
        raise RuntimeError("{}: could not spawn {} at ({:.1f}, {:.1f}, {:.1f}) after {} attempts (sideways m, lift m): {}".format(
            self.id, bp.id, t.location.x, t.location.y, t.location.z, len(tried), tried))

    def spawn_ego(self, transform, speed_mps=0.0):
        """The ego, at ``transform`` and already moving at ``speed_mps`` along its heading."""
        import carla

        self.ego = self.world.try_spawn_actor(self.ctx.bp_lib.find(self.ctx.ego_bp), transform)
        if self.ego is None:
            raise RuntimeError("{}: could not spawn the ego at {}".format(self.id, transform))
        self.params["ego_width_m"] = self.ego_width_m = 2.0 * self.ego.bounding_box.extent.y       # the DET corridor's width, logged
        fx, fy = forward(transform.rotation.yaw)
        self.ego.set_target_velocity(carla.Vector3D(fx * speed_mps, fy * speed_mps, 0.0))
        return self.ego

    def front_camera(self):
        """The ego's front camera: 1280x720, fov 90, 10 Hz (the runner listens to it)."""
        import carla

        bp = self.ctx.bp_lib.find("sensor.camera.rgb")
        for key, value in (("image_size_x", 1280), ("image_size_y", 720), ("fov", 90), ("sensor_tick", 1.0 / self.ctx.cam_hz)):
            bp.set_attribute(key, str(value))
        self.cameras["front"] = self.world.spawn_actor(bp, carla.Transform(carla.Location(x=FRONT_CAMERA_X_M, z=FRONT_CAMERA_Z_M)), attach_to=self.ego)
        return self.cameras["front"]

    def _collision_sensor(self):
        sensor = self.world.spawn_actor(self.ctx.bp_lib.find("sensor.other.collision"), __import__("carla").Transform(),
                                        attach_to=self.ego)
        sensor.listen(lambda event: (self.collisions.append(event.other_actor.type_id),
                                     setattr(self, "collided", self.collided or event.other_actor.type_id)))
        self._owned.append(sensor)

    def _drive(self):
        """Speed control towards ``control.target_speed`` and lane keeping along the map, or full brake."""
        import carla

        c = self.control
        speed = speed_of(self.ego)
        if c.brake > 0:
            self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=c.brake, steer=self._steer()))
            return
        error = c.target_speed - speed
        throttle = max(0.0, min(0.75, 0.4 * error)) if error > 0 else 0.0
        brake = max(0.0, min(1.0, -0.3 * error)) if error < -0.5 else 0.0
        self.ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=self._steer()))

    def _steer(self, actor=None, straight=False):
        """Pure pursuit on the lane centre 8 m ahead (the ego unless another vehicle is given); ``straight``: at a fork take the branch closest to the heading."""
        t = (actor or self.ego).get_transform()
        wp = self.ctx.map.get_waypoint(t.location)
        branches = wp.next(8.0)
        ahead = (min(branches, key=lambda b: abs((b.transform.rotation.yaw - t.rotation.yaw + 180.0) % 360.0 - 180.0)) if straight else branches[0]).transform.location
        yaw = math.radians(t.rotation.yaw)
        dx, dy = ahead.x - t.location.x, ahead.y - t.location.y
        alpha = math.atan2(-math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy)
        return max(-1.0, min(1.0, math.atan2(2 * 2.8 * math.sin(alpha), 8.0) / 0.6))

    def _collision_outcome(self):
        """The outcome a first collision ends the run with."""
        return "collision"

    def _build(self):
        raise NotImplementedError

    def _step(self, tick):
        raise NotImplementedError

    def _apply(self, action, tick):
        raise NotImplementedError


def export(namespace, cls):
    """Define the module-level ``build``/``step``/``apply``/``teardown`` of a pilot module from its :class:`Pilot` class."""
    state = {}

    def build(ctx, seed, variant):
        state["s"] = cls(ctx, seed, variant)
        return state["s"].build()

    def step(tick):
        return state["s"].step(tick)

    def apply(action, tick):
        return state["s"].apply(action, tick)

    def teardown():
        if "s" in state:
            state.pop("s").teardown()

    namespace.update(build=build, step=step, apply=apply, teardown=teardown, PILOT=cls)
