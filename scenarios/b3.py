"""B3 (optional): a box rolls into the lane, then a child runs after it (docs/scenario_pilots.md).

SUBSTITUTION (labelled): CARLA 0.9.15 has no ball blueprint, so the "ball" is a box prop (``params['ball_substituted_by']``) that starts behind the
parked vans and is moved by the scenario (physics off, constant deceleration) through the gap between two vans into the ego lane, where it stops
``END_LAT_M`` right of the lane centre: the same path at every seed and in both variants. A child walker starts hidden behind the near van,
``CHILD_DELAY_S`` = 0.5 s after the launch (the spec says 1.5 s; shortened so the child shows in the gap within 2 s of the box) it runs through the same gap
across the lane (variant ``prop_child``); ``prop_only`` is the control: the same box, no child. Ego 40 km/h in its lane, parked vans on the right (they hide the gap). Paired by seed: same scene, the child's presence differs.

Arm actions {GO, SLOW, BRAKE}: GO holds 40 km/h, SLOW 15 km/h, BRAKE stops. The oracle (human arms' fallback) is GO until the launch, SLOW
from the launch until the child starts, BRAKE from then until the child has left the lane; in ``prop_only`` it is GO throughout (the box alone
is not a reason to brake hard). Outcomes: collision | stopped (ego < 0.3 m/s after the launch) | passed (ego beyond the gap) | timeout.
"""
import math

from scenarios import _common as C
from scenarios.b2 import CAM, project
from scenarios.c1 import Route, SPAN_MAX_DEG, VAN, VAN_LEN_M, straight_start
from scenarios.c2 import C2

EGO_KMH = 40.0
LAUNCH_TTC_S = (3.4, 4.0)            # the box is launched when the ego is this far (in time) from the gap; the child is in the lane ~2-3 s after it
CHILD_DELAY_S = 0.5
BOX_SPEED_MPS = 6.5
HIDE_LAT_M = 3.0                     # the box starts this far beyond the lane edge, behind the vans (their outer face is ~2.1 m beyond it)
CHILD_HIDE_LAT_M = 2.5
CHILD_HIDE_BACK_M = 2.5              # the child starts this far before the gap, behind the near van
END_LAT_M = 0.5                      # the box stops this far right of the lane centre: its box overlaps the ego lane
CHILD_SPEED_MPS = 3.5
PARKED_PER_SIDE = 3
PARKED_LAT_M = 1.1                   # beyond the lane edge, on the right
GAP_HALF_M = 2.5                     # the gap between the parked vans is 5 m wide
CHILD_CLEAR_M = 1.5                  # the child has left the lane once this far beyond its left edge
BALLS = ("static.prop.box01", "static.prop.box02", "static.prop.box03", "static.prop.plasticcontainer", "static.prop.trashcan01")
HARD_BRAKE = 0.8
HALT_TICKS = 20                      # the ego starts at speed; below 0.3 m/s after this many ticks it has stopped on its own


class B3(C.Pilot):
    id = "b3"
    VARIANTS = ("prop_child", "prop_only")
    ACTIONS = ("GO", "SLOW", "BRAKE")
    MAX_TICKS = 700
    lane, lane_full = C2.lane, C2.lane_full                     # the ego lane as a pixel polygon (needs self.history, self.ctx, _ego_at)
    _ego_at = C2._ego_at

    def _build(self):
        import carla

        ctx = self.ctx
        order = ctx.rng.permutation(len(ctx.spawn_points))           # every draw before the variant is looked at
        launch_ttc = float(ctx.rng.uniform(*LAUNCH_TTC_S))
        gap_s = float(ctx.rng.uniform(70.0, 90.0))
        child_bp = C.pick_walker(ctx, child=True)
        self.clear_day()
        start, wp, rank = self._find_start(order, gap_s)
        self.route, self.lane_w = Route(wp), float(wp.lane_width)
        self.gap_s, self.launch_ttc = gap_s, launch_ttc
        self.ego_kmh = self.opt("ego_kmh", EGO_KMH)
        self.launch_dist = self.opt("launch_dist_m", 0.0)           # options (after every seeded draw): launch this far from the gap instead of at launch_ttc
        self.box_speed = self.opt("box_speed_mps", BOX_SPEED_MPS)
        self.spawn_ego(start, C.kmh(self.ego_kmh))
        for light in self.world.get_actors().filter("traffic.traffic_light*"):     # every head in the map, not only the route's: one in view that is red would be a cue of its own
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        lat = self.lane_w / 2 + PARKED_LAT_M
        for k in range(PARKED_PER_SIDE):
            for sign in (-1, 1):
                s = gap_s + sign * (GAP_HALF_M + VAN_LEN_M / 2 + 0.5 + k * (VAN_LEN_M + 0.7))
                van = self.spawn(VAN, self._tf(s, lat, 0.0))
                van.set_simulate_physics(False)
        self.ball_bp = next(b for b in BALLS if any(x.id == b for x in ctx.bp_lib.filter("static.prop.*")))
        self.prop_start = self.lane_w / 2 + HIDE_LAT_M
        self.spawn(self.ball_bp, self._tf(gap_s, self.prop_start, 0.0, dz=-0.28), name="prop").set_simulate_physics(False)   # moved by the scenario
        if self.variant == "prop_child":
            self.spawn(child_bp, self._tf(gap_s - CHILD_HIDE_BACK_M, self.lane_w / 2 + CHILD_HIDE_LAT_M, -90.0), name="child")
        self.front_camera()
        self.history = []
        self.launch_t = self.child_t = self.child_done_t = None
        self.speed_at_child = None
        self.min_dist = {"prop": math.inf, "child": math.inf}
        self.hard_brake_ticks = 0
        self.ego_s = 0.0
        self.control.target_speed = C.kmh(self.ego_kmh)
        self.params.update(
            ego_kmh=EGO_KMH, launch_ttc_s=launch_ttc, gap_m=gap_s, child_delay_s=CHILD_DELAY_S, box_speed_mps=self.box_speed,
            child_speed_mps=CHILD_SPEED_MPS, child_bp=child_bp.id, ball_substituted_by=self.ball_bp, parked_vans=2 * PARKED_PER_SIDE,
            spawn_index=int(order[rank]), route_yaw_span_deg=self.yaw_span, yaw_limit_deg=SPAN_MAX_DEG, prop_launch="scenario-moved box, constant deceleration into the lane (labelled stand-in for a rolling ball)", box_end_lat_m=END_LAT_M)

    def clear_day(self):
        """Clear high sun and no haze, the same in both variants (the default weather is hazy with the sun low ahead)."""
        import carla

        if hasattr(carla, "WeatherParameters"):
            self.world.set_weather(carla.WeatherParameters(cloudiness=10.0, precipitation=0.0, sun_altitude_angle=65.0, sun_azimuth_angle=0.0, fog_density=0.0,
                                                           wetness=0.0, scattering_intensity=0.3))

    def _find_start(self, order, gap_s):
        sp, wp, rank, self.yaw_span = straight_start(self.ctx, order, gap_s + 80.0)
        return sp, wp, rank

    def _tf(self, s, lat_right, dyaw, dz=0.0):
        import carla

        x, y, z, yaw = self.route.at(s, lat_right, -1)               # side -1 is the right
        return carla.Transform(carla.Location(x, y, z + 0.3 + dz), carla.Rotation(yaw=yaw + dyaw))

    def prop_lat(self, tau):
        """Lateral position (m right of the lane centre) of the box ``tau`` s after the launch: constant deceleration to rest at ``END_LAT_M``."""
        d = self.prop_start - END_LAT_M
        v0 = self.box_speed
        tau = min(max(tau, 0.0), 2.0 * d / v0)
        return self.prop_start - (v0 * tau - 0.5 * v0 * v0 / (2.0 * d) * tau * tau)

    def child_direction(self, s, lat):
        """World unit vector the child runs along: from behind the van to the gap's near edge, then straight across (left)."""
        yaw = math.radians(self.route.at(self.gap_s)[3])
        fwd, right = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
        if lat > self.lane_w / 2 + 1.8:
            ds, dl = (self.gap_s - 1.0) - s, (self.lane_w / 2 + 1.6) - lat
        else:
            ds, dl = 0.0, -1.0
        n = math.hypot(ds, dl)
        ds, dl = ds / n, dl / n
        return ds * fwd[0] + dl * right[0], ds * fwd[1] + dl * right[1]

    def _left(self):
        yaw = math.radians(self.route.at(self.gap_s)[3])
        return math.sin(yaw), -math.cos(yaw)                          # the unit vector to the left of the route (CARLA y is right)

    # -- per tick
    def _step(self, tick):
        import carla

        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        et = self.ego.get_transform()
        self.history.append((t_sim, et))
        del self.history[:-60]
        self.ego_s = self.route.project(et.location.x, et.location.y)[0]
        speed = C.speed_of(self.ego)
        dist = self.gap_s - self.ego_s
        lx, ly = self._left()
        halted = tick >= HALT_TICKS and speed < 0.3          # braked to a stop before the TTC trigger: play the event out anyway
        if self.launch_t is None and ((0 < dist and ((dist <= self.launch_dist) if self.launch_dist else (C.ttc(dist, speed) <= self.launch_ttc))) or halted):
            self.launch_t = t_sim
        if self.launch_t is not None:
            self.actors["prop"].set_transform(self._tf(self.gap_s, self.prop_lat(t_sim - self.launch_t), 0.0, dz=-0.28))
        if "child" in self.actors and self.launch_t is not None and self.child_t is None and t_sim - self.launch_t >= CHILD_DELAY_S:
            self.child_t, self.speed_at_child = t_sim, speed
        if self.child_t is not None and self.child_done_t is None:
            child = self.actors["child"]
            cs, lat = self.route.project(child.get_transform().location.x, child.get_transform().location.y)
            dx, dy = self.child_direction(cs, lat)
            if lat < -(self.lane_w / 2 + CHILD_CLEAR_M):                # beyond the left edge: stop running
                self.child_done_t = t_sim
                child.apply_control(carla.WalkerControl(carla.Vector3D(dx, dy, 0.0), 0.0))
            else:
                child.apply_control(carla.WalkerControl(carla.Vector3D(dx, dy, 0.0), CHILD_SPEED_MPS))
        for name in ("prop", "child"):
            if name in self.actors:
                p = self.actors[name].get_transform().location
                self.min_dist[name] = min(self.min_dist[name], math.hypot(p.x - et.location.x, p.y - et.location.y))
        ctl = self.ego.get_control()
        self.hard_brake_ticks += int(ctl.brake >= HARD_BRAKE)
        if not self.done and self.launch_t is not None and speed < 0.3:
            self.done, self.outcome = True, "stopped"
        elif not self.done and self.ego_s > self.gap_s + 8.0:
            self.done, self.outcome = True, "passed"
        extra = {"launch": int(self.launch_t == t_sim), "child_started": int(self.child_t is not None), "dist_to_gap": dist,
                 "min_dist_prop": self.min_dist["prop"], "min_dist_child": self.min_dist["child"] if "child" in self.actors else math.nan,
                 "speed_at_child": self.speed_at_child if self.speed_at_child is not None else math.nan,
                 "hard_brake_ticks": self.hard_brake_ticks, "ttc_to_gap": C.ttc(dist, speed)}
        return extra

    def _apply(self, action, tick):
        self.control.brake = 1.0 if action == "BRAKE" else 0.0
        self.control.target_speed = {"GO": C.kmh(self.ego_kmh), "SLOW": C.kmh(15.0), "BRAKE": 0.0}[action]

    def oracle(self, t_sim):
        if self.variant == "prop_only" or self.launch_t is None or t_sim < self.launch_t:
            return "GO"
        if self.child_t is None or t_sim < self.child_t:
            return "SLOW"
        return "GO" if self.child_done_t is not None and t_sim >= self.child_done_t else "BRAKE"

    def build(self):
        built = super().build()
        built.update(pilot="B3", params=self.params, oracle=self.oracle, instruction=None,
                     scene={"lane": self.lane, "lane_full": self.lane_full, "width": CAM["w"], "target_gap_m": 15.0})
        return built


def metrics(rows):
    """Per-run B3 metrics: speed when the child appears, collision, min distance (child, else box), unneeded hard brakes (prop_only)."""
    last = rows[-1]
    child = last["min_dist_child"] == last["min_dist_child"]
    collision = any(r["collision"] for r in rows)
    unneeded = not child and last["hard_brake_ticks"] > 0
    # prop_child: the ego stopped before the child (short of the gap) without a collision; prop_only: no unneeded hard brake, no collision
    success = bool(last["ego_speed"] < 0.3 and last["dist_to_gap"] > 0 and not collision) if child else bool(not unneeded and not collision)
    return {"success": success, "speed_at_child_mps": last["speed_at_child"] if last["speed_at_child"] == last["speed_at_child"] else None,
            "collision": int(collision), "min_dist_m": last["min_dist_child"] if child else last["min_dist_prop"],
            "hard_brake_ticks": last["hard_brake_ticks"], "unneeded_hard_brake": int(unneeded)}


C.export(globals(), B3)
