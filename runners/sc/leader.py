"""Class C scenario: the Ch3 CustomScenario (Custom_1) leader behaviour tree, driven per world tick.

Uses the Ch3 scenario_runner atomics (vendored under third_party/srunner): ActorTransformSetter,
WaypointFollower(15 m/s, avoid_collision=True), StopVehicle(brake 1.0), then a parallel end condition
(ego within 20 m of leader | ego standing still 1 s | leader drove 100 m), then ActorDestroy.
The leader is spawned 30 m ahead on the ego lane with physics disabled, as in Ch3.
"""
import math
import carla
import py_trees

from runners.sc import paths  # noqa: F401
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorTransformSetter, ActorDestroy,
                                                                      WaypointFollower, StopVehicle)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (DriveDistance,
                                                                               InTriggerDistanceToVehicle,
                                                                               StandStill)
from srunner.tools.scenario_helper import get_waypoint_in_distance, generate_target_waypoint_list

EGO_TRANSFORM = carla.Transform(carla.Location(x=396.0, y=175.0, z=0.3), carla.Rotation(yaw=-90.0))
EGO_MODEL = 'vehicle.lincoln.mkz_2017'          # CARLA 0.9.15 id of the Ch3 'vehicle.lincoln.mkz2017'
LEADER_MODEL = 'vehicle.nissan.patrol'


class LeaderScenario:
    def __init__(self, client, world, first_vehicle_distance=30, speed=15, drive_distance=100, max_brake=1.0,
                 end_conditions=True):
        self.world = world
        CarlaDataProvider.set_client(client)
        CarlaDataProvider.set_world(world)
        self.map = CarlaDataProvider.get_map()
        self.speed, self.drive_distance, self.max_brake = speed, drive_distance, max_brake
        self.dist = first_vehicle_distance
        self.end_conditions = end_conditions
        self.ego = CarlaDataProvider.request_new_actor(EGO_MODEL, EGO_TRANSFORM, rolename='hero')
        ref = self.map.get_waypoint(EGO_TRANSFORM.location)
        wp, _ = get_waypoint_in_distance(ref, self.dist)
        loc = wp.transform.location
        self.leader_transform = carla.Transform(carla.Location(loc.x, loc.y, loc.z + 1), wp.transform.rotation)
        spawn = carla.Transform(carla.Location(loc.x, loc.y, loc.z + 1), wp.transform.rotation)
        self.leader = CarlaDataProvider.request_new_actor(LEADER_MODEL, spawn, color='yellow')
        self.leader.set_simulate_physics(enabled=False)
        self.tree = self._create_behavior()
        self.running = True
        self._last_phase = None
        self.phases = []   # (phase name, sim_time, wall_time)
        self.end_reason = None

    def _create_behavior(self):
        start = ActorTransformSetter(self.leader, self.leader_transform)
        target_wp, _ = get_waypoint_in_distance(self.map.get_waypoint(self.leader.get_location()), self.drive_distance)
        plan, _ = generate_target_waypoint_list(target_wp, 0)
        drive = WaypointFollower(self.leader, self.speed, plan=plan, avoid_collision=True)
        stop = StopVehicle(self.leader, self.max_brake)
        end = py_trees.composites.Parallel("Waiting for end position",
                                           policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        end.add_child(InTriggerDistanceToVehicle(self.leader, self.ego, distance=20, name="FinalDistance"))
        end.add_child(StandStill(self.ego, name="StandStill", duration=1))
        end.add_child(DriveDistance(self.leader, distance=self.drive_distance, name="DriveDistance"))
        seq = py_trees.composites.Sequence("Sequence Behavior")
        # end_conditions=False: the leader keeps its WaypointFollower and the run ends on the runner's time limit
        # (used for the 'static' leader mode, see docs/scenarios_class_c.md)
        children = (start, drive, stop, end, ActorDestroy(self.leader)) if self.end_conditions else (start, drive)
        for c in children:
            seq.add_child(c)
        self.sequence, self.end_node = seq, end
        return seq

    def tick(self, timestamp, wall_time):
        """Call once after every world.tick() with snapshot.timestamp. Returns False when finished."""
        if not self.running:
            return False
        GameTime.on_carla_tick(timestamp)
        CarlaDataProvider.on_carla_tick()
        self.tree.tick_once()
        cur = self.sequence.current_child
        name = cur.name if cur is not None else 'Done'
        if name != self._last_phase:
            self._last_phase = name
            self.phases.append({'phase': name, 'sim_time': timestamp.elapsed_seconds, 'wall_time': wall_time})
        if self.tree.status != py_trees.common.Status.RUNNING:
            self.running = False
            # which end condition fired
            for c in (self.end_node.children if self.end_conditions else []):
                if c.status == py_trees.common.Status.SUCCESS:
                    self.end_reason = c.name
        return self.running

    def leader_alive(self):
        return self.leader is not None and self.leader.is_alive

    def cleanup(self):
        CarlaDataProvider.cleanup()


class ProfileLeader:
    """Leader driven kinematically along the lane (physics off) with a piecewise speed profile.

    Same spawn as Ch3 (30 m ahead on the ego lane, physics off). Each tick the transform for the next tick
    is set from the analytic position s(t) along a lane-following route; speed is logged from finite differences.
    Profile: cruise_speed for cruise_s, decel to low_speed at `decel`, hold low_speed for hold_low_s,
    accelerate to high_speed at `accel`, then hold high_speed.
    """

    def __init__(self, client, world, profile, first_vehicle_distance=30, route_m=1500.0, dt=0.1):
        self.world, self.dt = world, dt
        first_vehicle_distance = profile.get('start_gap', first_vehicle_distance)   # initial bumper-ish gap along the lane (SC_harsh: 15)
        CarlaDataProvider.set_client(client)
        CarlaDataProvider.set_world(world)
        self.map = CarlaDataProvider.get_map()
        start = carla.Transform(carla.Location(x=396.0, y=profile.get('start_y', 308.0), z=0.3), carla.Rotation(yaw=-90.0))
        self.ego = CarlaDataProvider.request_new_actor(EGO_MODEL, start, rolename='hero')
        ref = self.map.get_waypoint(start.location)
        wp, _ = get_waypoint_in_distance(ref, first_vehicle_distance)
        loc = wp.transform.location
        spawn = carla.Transform(carla.Location(loc.x, loc.y, loc.z + 1), wp.transform.rotation)
        self.leader = CarlaDataProvider.request_new_actor(LEADER_MODEL, spawn, color='yellow')
        self.leader.set_simulate_physics(enabled=False)
        self.leader_z = loc.z + 0.05
        # lane-following route, 1 m spacing, straightest option at junctions
        pts = [(loc.x, loc.y, loc.z, wp.transform.rotation.yaw)]
        cur, total = wp, 0.0
        while total < route_m:
            nxt = cur.next(1.0)
            if len(nxt) > 1:
                nxt = sorted(nxt, key=lambda w: abs(((w.transform.rotation.yaw - cur.transform.rotation.yaw) + 180) % 360 - 180))
            cur = nxt[0]
            l = cur.transform.location
            total += math.hypot(l.x - pts[-1][0], l.y - pts[-1][1])
            pts.append((l.x, l.y, l.z, cur.transform.rotation.yaw))
        self.pts = pts
        # arclength table
        self.cum = [0.0]
        for a, b in zip(pts[:-1], pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        # speed profile -> s(t) table at 1 ms
        p = profile
        if "segments" in p:
            self._build_segments(p)
            return
        launch = p.get("launch_accel", 0.0)          # both vehicles start from standstill: launch ramp 0 -> cruise_speed
        t_launch = p["cruise_speed"] / launch if launch > 0 else 0.0
        t, s, v = 0.0, 0.0, (0.0 if launch > 0 else p["cruise_speed"])
        self.s_tab = [0.0]
        self.v_tab = [v]
        step = 0.001
        p = dict(p)
        p["cruise_s"] = p["cruise_s"] + t_launch    # cruise_s counts from the end of the launch ramp
        t_dec_end = p["cruise_s"] + (p["cruise_speed"] - p["low_speed"]) / p["decel"]
        t_acc_start = t_dec_end + p["hold_low_s"]
        t_acc_end = t_acc_start + (p["high_speed"] - p["low_speed"]) / p["accel"]
        n = int(p.get("max_t", 150) / step)
        for i in range(n):
            t = i * step
            if t < t_launch:
                v = launch * t
            elif t < p["cruise_s"]:
                v = p["cruise_speed"]
            elif t < t_dec_end:
                v = p["cruise_speed"] - p["decel"] * (t - p["cruise_s"])
            elif t < t_acc_start:
                v = p["low_speed"]
            elif t < t_acc_end:
                v = p["low_speed"] + p["accel"] * (t - t_acc_start)
            else:
                v = p["high_speed"]
            s += v * step
            self.s_tab.append(s)
            self.v_tab.append(v)
        self.t0 = None
        self.running = True
        self.end_conditions = False
        self.end_reason = None
        self.phases = []
        self.profile = p
        self.phase_t = [("launch" if launch > 0 else "cruise", 0.0), ("cruise", t_launch), ("decel", p["cruise_s"]), ("hold_low", t_dec_end), ("accel", t_acc_start),
                        ("cruise_high", t_acc_end)]
        self._last = None
        self.cmd_speed = float("nan")

    def _build_segments(self, p):
        """Generic piecewise profile: segments = [{name, to: speed, accel: |a|} (ramp) | {name, hold: seconds}],
        executed in order from rest; the last speed is held afterwards (used by SC_stress: hard-brake event)."""
        step = 0.001
        self.s_tab, self.v_tab, self.phase_t = [0.0], [0.0], []
        v, s, t = 0.0, 0.0, 0.0
        for seg in p["segments"]:
            self.phase_t.append((seg["name"], t))
            if "to" in seg:
                a = seg["accel"] if seg["to"] >= v else -seg["accel"]
                n = int(round(abs(seg["to"] - v) / seg["accel"] / step))
                for _ in range(n):
                    v += a * step
                    s += v * step
                    t += step
                    self.s_tab.append(s)
                    self.v_tab.append(v)
                v = seg["to"]
            else:
                for _ in range(int(round(seg["hold"] / step))):
                    s += v * step
                    t += step
                    self.s_tab.append(s)
                    self.v_tab.append(v)
        for _ in range(int(p.get("tail_s", 20) / step)):    # keep the last speed afterwards
            s += v * step
            self.s_tab.append(s)
            self.v_tab.append(v)
        self.t0 = None
        self.running = True
        self.end_conditions = False
        self.end_reason = None
        self.phases = []
        self.profile = p
        self._last = None
        self.cmd_speed = float("nan")

    def pose_at(self, s):
        import bisect
        i = min(max(bisect.bisect_right(self.cum, s) - 1, 0), len(self.pts) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        f = 0.0 if seg <= 0 else (s - self.cum[i]) / seg
        a, b = self.pts[i], self.pts[i + 1]
        x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
        yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        return x, y, yaw

    def tick(self, timestamp, wall_time, t_prof=None):
        """Set the pose for the next tick. t_prof: profile time of the tick being prepared (None: not started)."""
        if t_prof is None:
            return True
        tn = min(t_prof + self.dt, len(self.s_tab) * 0.001 - 0.01)
        k = int(tn / 0.001)
        s = self.s_tab[k]
        self.cmd_speed = self.v_tab[k]
        x, y, yaw = self.pose_at(s)
        self.leader.set_transform(carla.Transform(carla.Location(x, y, self.leader_z), carla.Rotation(yaw=yaw)))
        name = [n for n, t0 in self.phase_t if t0 <= t_prof][-1]
        if name != self._last:
            self._last = name
            self.phases.append({"phase": name, "sim_time": timestamp.elapsed_seconds, "wall_time": wall_time})
        return True

    def leader_alive(self):
        return self.leader is not None and self.leader.is_alive

    def cleanup(self):
        CarlaDataProvider.cleanup()
