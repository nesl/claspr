"""A small stand-in for the parts of the CARLA 0.9.15 API the pilot scenarios use, on a straight road along +x.

``install(monkeypatch)`` registers it as ``carla``; ``make_ctx()`` builds a Ctx on a 400 m road with one traffic light whose
stop line is at x = 100 and spawn points at x = 0, 10, 20; ``World.tick()`` advances every actor by ``dt`` with a trivial
longitudinal model (walkers walk at their control speed along their direction).
"""
import math
import sys
import types
from dataclasses import dataclass, field

import numpy as np


class Location:
    """Attribute-only, like carla.Location: not subscriptable, not iterable, no stray attributes."""
    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def distance(self, other):
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5


class Rotation:
    __slots__ = ("pitch", "yaw", "roll")

    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Vector3D(Location):
    __slots__ = ()


class Transform:
    __slots__ = ("location", "rotation")

    def __init__(self, location=None, rotation=None):
        self.location, self.rotation = location or Location(), rotation or Rotation()


class VehicleControl:
    def __init__(self, throttle=0.0, steer=0.0, brake=0.0, hand_brake=False, **kw):
        self.throttle, self.steer, self.brake, self.hand_brake = throttle, steer, brake, hand_brake


class WalkerControl:
    def __init__(self, direction=None, speed=0.0, jump=False):
        self.direction, self.speed = direction or Vector3D(), speed


class WalkerBoneControlIn:
    def __init__(self, bone_transforms=()):
        self.bone_transforms = list(bone_transforms)


class TrafficLightState:
    Red, Yellow, Green, Off, Unknown = "Red", "Yellow", "Green", "Off", "Unknown"


class _Flag(str):
    """A light-state flag: equal to its name, and ``a | b`` gives "a|b" (the real enum ORs)."""

    BITS = {"Special1": 1, "Special2": 2}

    def __or__(self, other):
        return _Flag(str(self) + "|" + str(other))

    @property
    def value(self):
        return str(self)

    def __int__(self):
        return sum(self.BITS[n] for n in self.split("|"))


class VehicleLightState:
    Special1, Special2 = _Flag("Special1"), _Flag("Special2")

    def __new__(cls, value=None):
        """``VehicleLightState(int)`` as the real enum: back to the flag with those bits."""
        if value is None:
            return object.__new__(cls)
        return _Flag("|".join(n for n, bit in _Flag.BITS.items() if int(value) & bit))


class Actor:
    def __init__(self, world, bp, transform, attach_to=None):
        self.world, self.type_id, self.id = world, bp.id, world.next_id()
        self.attributes = dict(bp.attributes)
        self.parent = attach_to
        self._t, self._v, self.attach_to = transform, Vector3D(), attach_to
        self._control, self.destroyed, self.calls = VehicleControl(), False, []
        self.listener = None
        walker = bp.id.startswith("walker")
        z = 0.85 + (int(bp.id[-4:]) % 7) * 0.02 if walker else 0.8                 # walker heights differ by blueprint, deterministically
        self.bounding_box = types.SimpleNamespace(extent=types.SimpleNamespace(x=0.3 if walker else 2.4, y=0.3 if walker else 1.0, z=z))
        self.light_state = None

    def get_transform(self):
        if self.attach_to is not None:
            p = self.attach_to.get_transform()
            return Transform(Location(p.location.x, p.location.y, p.location.z), Rotation(0, p.rotation.yaw, 0))
        return self._t

    def get_location(self):
        return self.get_transform().location

    def get_velocity(self):
        return self._v

    def set_transform(self, t):
        self._t = t

    def set_target_velocity(self, v):
        self._v = v

    def get_control(self):
        return self._control

    def apply_control(self, c):
        self._control = c
        self.calls.append(("control", c))

    def set_bones(self, c):
        self.calls.append(("bones", c))

    def blend_pose(self, v):
        self.calls.append(("blend", v))

    def set_light_state(self, state):
        self.light_state = state
        self.calls.append(("lights", state))

    def set_simulate_physics(self, on):
        self.calls.append(("physics", on))

    def add_impulse(self, v):
        self.calls.append(("impulse", v))

    def listen(self, cb):
        self.listener = cb

    def destroy(self):
        self.destroyed = True
        return True


class Light(Actor):
    def __init__(self, world, x, y=0.0, yaw=0.0, group=None):
        self.world, self.id, self.type_id, self.x, self.state, self.frozen = world, world.next_id(), "traffic.traffic_light", x, "Red", False
        self.destroyed, self.y, self.yaw, self.group = False, y, yaw, group
        self._t = Transform(Location(x, y, 5.0), Rotation(yaw=yaw))
        self._v = Vector3D()
        self.calls = []

    def get_stop_waypoints(self):
        return [Waypoint(self.x, self.y, self.yaw)]

    def get_group_traffic_lights(self):
        return list(self.group or [self])

    def set_state(self, s):
        self.state = s

    def freeze(self, on):
        self.frozen = on

    def get_state(self):
        return self.state


class LaneType:
    Driving = "Driving"
    Any = "Any"


class CityObjectLabel:
    Vehicles = "Vehicles"


class Waypoint:
    lane_width = 3.5
    lane_type = "Driving"
    lane_id = -1
    is_junction = False

    def __init__(self, x, y=0.0, yaw=0.0):
        self.x, self.y, self.yaw = x, y, yaw
        self.transform = Transform(Location(x, y, 0.0), Rotation(yaw=yaw))

    def get_left_lane(self):
        a = math.radians(self.yaw)
        left = Waypoint(self.x + math.sin(a) * self.lane_width, self.y - math.cos(a) * self.lane_width, self.yaw)
        left.lane_id = self.lane_id
        return left

    def next(self, d):
        a = math.radians(self.yaw)
        return [Waypoint(self.x + d * math.cos(a), self.y + d * math.sin(a), self.yaw)]


class Map:
    name = "Town03"

    def get_waypoint(self, loc, project_to_road=True, lane_type=None):
        return Waypoint(loc.x, loc.y, 0.0) if project_to_road else None        # off the lane: nothing, as CARLA


class Actors(list):
    def filter(self, pattern):
        stem = pattern.rstrip("*")
        return [a for a in self if a.type_id.startswith(stem)]


class Blueprint:
    def __init__(self, id, **attrs):
        self.id, self.attributes = id, dict(attrs)

    def set_attribute(self, k, v):
        self.attributes[k] = v

    def has_attribute(self, k):
        return k in self.attributes

    def get_attribute(self, k):
        return types.SimpleNamespace(as_str=lambda: self.attributes[k])


class BpLib:
    def __init__(self):
        walkers = [Blueprint("walker.pedestrian.%04d" % i, age="child" if i % 5 == 0 else "adult") for i in range(1, 51)]
        self.bps = {b.id: b for b in walkers}
        for i in ("vehicle.tesla.model3", "vehicle.mercedes.sprinter", "vehicle.ford.ambulance", "sensor.camera.rgb", "sensor.camera.instance_segmentation",
                  "sensor.other.collision", "static.prop.box01", "static.prop.constructioncone", "static.prop.trafficcone01", "vehicle.dodge.charger_police_2020",
                  "static.prop.streetbarrier", "vehicle.mitsubishi.fusorosa", "vehicle.jeep.wrangler_rubicon"):
            self.bps[i] = Blueprint(i, color="0,0,0")

    def find(self, id):
        return Blueprint(self.bps[id].id, **self.bps[id].attributes)

    def filter(self, pattern):
        import fnmatch
        return [Blueprint(b.id, **b.attributes) for b in self.bps.values() if fnmatch.fnmatch(b.id, pattern)]


class Color:
    def __init__(self, r=0, g=0, b=0, a=255):
        self.r, self.g, self.b, self.a = r, g, b, a


class DebugHelper:
    def __init__(self):
        self.lines = []

    def draw_line(self, begin, end, thickness=0.1, color=None, life_time=-1.0, persistent_lines=True):
        self.lines.append((begin, end, thickness, life_time))


class World:
    def __init__(self, dt=0.05):
        self.dt, self.t, self._id, self.actors, self.lights = dt, 0.0, 0, [], []
        self.debug = DebugHelper()

    def next_id(self):
        self._id += 1
        return self._id

    def get_snapshot(self):
        return types.SimpleNamespace(frame=int(round(self.t / self.dt)), timestamp=types.SimpleNamespace(elapsed_seconds=self.t))

    timeout_every = 0

    def wait_for_tick(self, timeout=None):
        """An asynchronous server: each call returns the next frame, except every ``timeout_every``-th, which times out."""
        self._calls = getattr(self, "_calls", 0) + 1
        if self.timeout_every and self._calls % self.timeout_every == 0:
            raise RuntimeError("time-out of {}ms while waiting for the simulator".format(int((timeout or 0) * 1000)))
        self.tick()
        return self.get_snapshot()

    def cast_ray(self, start, end):
        """Hits of the segment start-end with parked buses (a box 7 x 2.5 m per ``vehicle.mitsubishi.fusorosa``): the entry
        and exit points, labelled Vehicles."""
        hits = []
        for a in self.actors:
            if a.type_id != "vehicle.mitsubishi.fusorosa" or a.destroyed:
                continue
            t = a.get_transform()
            yaw = math.radians(t.rotation.yaw)
            c, s = math.cos(yaw), math.sin(yaw)
            def local(p):
                dx, dy = p.x - t.location.x, p.y - t.location.y
                return dx * c + dy * s, -dx * s + dy * c
            (x0, y0), (x1, y1) = local(start), local(end)
            lo, hi = 0.0, 1.0
            for p0, d, half in ((x0, x1 - x0, 3.5), (y0, y1 - y0, 1.25)):
                if abs(d) < 1e-9:
                    if abs(p0) > half:
                        lo, hi = 1.0, 0.0
                    continue
                ta, tb = sorted(((-half - p0) / d, (half - p0) / d))
                lo, hi = max(lo, ta), min(hi, tb)
            if lo <= hi:
                for k in (lo, hi):
                    hits.append(types.SimpleNamespace(label="Vehicles", location=Location(
                        start.x + (end.x - start.x) * k, start.y + (end.y - start.y) * k, start.z + (end.z - start.z) * k)))
        return hits

    def get_traffic_lights_from_waypoint(self, wp, distance):
        out = []
        for light in self.lights:
            a = math.radians(wp.yaw)
            d = (light.x - wp.x) * math.cos(a) + (light.y - wp.y) * math.sin(a)
            lateral = abs(-(light.x - wp.x) * math.sin(a) + (light.y - wp.y) * math.cos(a))
            if 0 <= d <= distance and lateral < 3.0:
                out.append(light)
        return out

    def get_actors(self):
        return Actors(list(self.actors) + list(self.lights))

    def try_spawn_actor(self, bp, transform, attach_to=None):
        a = Actor(self, bp, transform, attach_to)
        self.actors.append(a)
        return a

    spawn_actor = try_spawn_actor

    def tick(self):
        """Vehicles follow their control along their heading; walkers move at their control speed along its direction.
        Cameras deliver a tiny image every ``sensor_tick`` seconds to their listener."""
        self.t += self.dt
        for a in self.actors:
            if a.type_id.startswith("sensor.camera.") and a.listener and not a.destroyed:
                every = float(a.attributes.get("sensor_tick", 0.0)) or self.dt
                if abs(self.t / every - round(self.t / every)) < 1e-6:
                    a.listener(types.SimpleNamespace(raw_data=bytes(8 * 4 * 4), width=4, height=8, timestamp=self.t, frame=int(self.t / self.dt)))
        for a in self.actors:
            if a.destroyed or a.attach_to is not None:
                continue
            c = a._control
            if isinstance(c, WalkerControl):
                a._t.location.x += c.direction.x * c.speed * self.dt
                a._t.location.y += c.direction.y * c.speed * self.dt
                a._v = Vector3D(c.direction.x * c.speed, c.direction.y * c.speed, 0.0)
            elif a.type_id.startswith("static.prop"):          # a prop given a velocity slides at it
                a._t.location.x += a._v.x * self.dt
                a._t.location.y += a._v.y * self.dt
            elif a.type_id.startswith("vehicle"):
                speed = max(0.0, math.hypot(a._v.x, a._v.y) + (3.0 * c.throttle - 8.0 * c.brake) * self.dt)
                if getattr(c, "steer", 0.0):          # a kinematic bicycle: yaw follows the steer (0.6 rad at full lock)
                    a._t.rotation.yaw += math.degrees(speed / 2.8 * math.tan(c.steer * 0.6) * self.dt)
                yaw = math.radians(a._t.rotation.yaw)
                a._v = Vector3D(speed * math.cos(yaw), speed * math.sin(yaw), 0.0)
                a._t.location.x += a._v.x * self.dt
                a._t.location.y += a._v.y * self.dt


def _settings_api():
    World.get_settings = lambda self: getattr(self, "_settings", WorldSettings())
    World.apply_settings = lambda self, st: setattr(self, "_settings", st)
    World.get_map = lambda self: Map()
    Map.get_spawn_points = lambda self: [Transform(Location(float(x), 0.0, 0.3), Rotation(yaw=0.0)) for x in (0, 10, 20)]
    World.get_blueprint_library = lambda self: BpLib()


_settings_api()


def make_ctx(seed=1, out_dir="/tmp"):
    from scenarios.ctx import Ctx
    world = World()
    world.lights = [Light(world, 100.0)]
    world.light = world.lights[0]
    spawn_points = [Transform(Location(float(x), 0.0, 0.3), Rotation(yaw=0.0)) for x in (0, 10, 20)]
    return Ctx(client=None, world=world, map=Map(), bp_lib=BpLib(), spawn_points=spawn_points,
               rng=np.random.default_rng(seed), out_dir=out_dir)


class WorldSettings:
    def __init__(self, synchronous_mode=False, fixed_delta_seconds=0.0, **kw):
        self.synchronous_mode, self.fixed_delta_seconds = synchronous_mode, fixed_delta_seconds


def install(monkeypatch=None):
    """Put the fake ``carla`` module in sys.modules (monkeypatched away at test end, or for good in a child process)."""
    names = ("WorldSettings", "Location", "Rotation", "Vector3D", "Transform", "VehicleControl", "WalkerControl", "WalkerBoneControlIn",
             "TrafficLightState", "VehicleLightState", "LaneType", "CityObjectLabel", "Color")
    mod = types.ModuleType("carla")
    for n in names:
        setattr(mod, n, globals()[n])
    if monkeypatch is None:
        sys.modules["carla"] = mod
    else:
        monkeypatch.setitem(sys.modules, "carla", mod)


def make_junction_ctx(seed=1, out_dir="/tmp"):
    """A 4-way junction at the origin: four lights in one group, stop lines 10 m out on each arm, traffic heading to the centre;
    spawn points 60 m out on every arm."""
    from scenarios.ctx import Ctx
    world = World()
    arms = [(10.0, 0.0, 180.0), (0.0, 10.0, -90.0), (-10.0, 0.0, 0.0), (0.0, -10.0, 90.0)]   # x, y of the stop line, heading in
    group = []
    for x, y, yaw in arms:
        group.append(Light(world, x, y, yaw, group))
    world.lights = group
    world.light = group[0]
    spawns = [Transform(Location(6 * x, 6 * y, 0.3), Rotation(yaw=yaw)) for x, y, yaw in arms]
    return Ctx(client=None, world=world, map=JunctionMap(), bp_lib=BpLib(), spawn_points=spawns,
               rng=np.random.default_rng(seed), out_dir=out_dir)


class JunctionMap(Map):
    def get_waypoint(self, loc):
        # the arm whose axis the point is nearest to: heading towards the centre
        if abs(loc.x) >= abs(loc.y):
            return Waypoint(loc.x, 0.0, 180.0 if loc.x > 0 else 0.0)
        return Waypoint(0.0, loc.y, -90.0 if loc.y > 0 else 90.0)
