"""Class C scenario: the Ch3 CustomScenario (Custom_1) leader behaviour tree, driven per world tick.

Uses the Ch3 scenario_runner atomics (vendored under third_party/srunner): ActorTransformSetter,
WaypointFollower(15 m/s, avoid_collision=True), StopVehicle(brake 1.0), then a parallel end condition
(ego within 20 m of leader | ego standing still 1 s | leader drove 100 m), then ActorDestroy.
The leader is spawned 30 m ahead on the ego lane with physics disabled, as in Ch3.
"""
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
