"""B1: curb pedestrian intent (docs/scenario_pilots.md).

The ego drives at 40 km/h. A walker on the right curb walks along it toward the ego, facing it, from far ahead (the same in both variants until the
onset). When the ego is ``ONSET_TTC_S`` (~2.5 s, about 28 m at 40 km/h) from the walker the variant plays out, paired by seed:
``step_out``: the walker stops, turns to face the lane (``TURN_S``) and walks across it; ``parallel``: it keeps walking along the curb toward the ego.
The onset TTC uses the ego's speed and the walker's route distance (the walker's own 1.4 m/s is ignored; labelled).

Arm actions {GO, SLOW, BRAKE}: GO holds 40 km/h, SLOW 15 km/h, BRAKE stops. The oracle (human arms' fallback) is GO until the onset, then
BRAKE for ``step_out`` until the walker has cleared the lane, and GO for ``parallel``. Outcomes: collision | stopped (ego < 0.3 m/s after the
onset) | passed (ego beyond the walker) | timeout. The scene gives DET ``lane``, ``curb_dist_m`` and ``range_m`` (flat-ground back-projection of
a box's bottom edge; the ego is assumed near its lane centre).
"""
import math

from scenarios import _common as C
from scenarios.b2 import CAM
from scenarios.c1 import Route, SPAN_MAX_DEG, straight_start
from scenarios.c2 import C2

EGO_KMH = 40.0
ONSET_TTC_S = 2.5
ONSET_JITTER_S = 0.2
WALKER_START_M = (80.0, 100.0)       # the walker's route distance at the start
WALK_SPEED_MPS = (1.2, 1.6)
CURB_OFFSET_M = (0.4, 0.9)           # the walker's distance beyond the lane edge
CURB_LINE_M = 0.3                    # the curb line's distance beyond the lane edge (what curb_dist_m measures to)
TURN_S = 0.4
CLEAR_M = 1.5                        # the walker has cleared the lane this far beyond its left edge
CROSS_SPEED_MPS = 1.6
EGO_HALF_M = 2.35
HALT_TICKS = 20                      # the ego starts at speed; below 0.3 m/s after this many ticks it has stopped on its own
HALT_HOLD_TICKS = 10                 # ... and it must stay below 0.3 m/s this many ticks in a row (one slow reading is not a stop)


class B1(C.Pilot):
    id = "b1"
    VARIANTS = ("step_out", "parallel")
    ACTIONS = ("GO", "SLOW", "BRAKE")
    MAX_TICKS = 700
    lane, lane_full = C2.lane, C2.lane_full
    _ego_at = C2._ego_at

    def _build(self):
        import carla

        ctx = self.ctx
        order = ctx.rng.permutation(len(ctx.spawn_points))           # every draw before the variant is looked at
        start_s = float(ctx.rng.uniform(*WALKER_START_M))
        onset_ttc = float(ctx.rng.uniform(ONSET_TTC_S - ONSET_JITTER_S, ONSET_TTC_S + ONSET_JITTER_S))
        walk = float(ctx.rng.uniform(*WALK_SPEED_MPS))
        offset = float(ctx.rng.uniform(*CURB_OFFSET_M))
        bp = C.pick_walker(ctx)
        sp, wp, rank = self._find_start(order, start_s)
        self.route, self.lane_w = Route(wp), float(wp.lane_width)
        self.ego_kmh = self.opt("ego_kmh", EGO_KMH)
        self.onset_dist = self.opt("onset_dist_m", 0.0)               # options (after every seeded draw): onset this far from the walker instead of at onset_ttc
        self.turn_s = self.opt("turn_s", TURN_S)                      # a short turn: the walker is already moving toward the lane
        self.cross_speed = self.opt("cross_speed_mps", CROSS_SPEED_MPS)
        self.spawn_ego(sp, C.kmh(self.ego_kmh))
        for light in C.lights_ahead(self.world, wp, start_s + 60.0):      # a red head on the route would make BRAKE right in both variants
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        self.walk_speed, self.onset_ttc = walk, onset_ttc
        self.lat = self.lane_w / 2 + offset
        x, y, z, yaw = self.route.at(start_s, self.lat, -1)
        self.route_yaw = yaw
        self.spawn(bp, carla.Transform(carla.Location(x, y, z + 0.1), carla.Rotation(yaw=yaw + 180.0)), name="walker")      # facing the ego
        self.front_camera()
        self.history = []
        self.onset_t = self.cleared_t = None
        self.min_dist = math.inf
        self.slow_ticks = 0
        self.in_lane_t = None
        self.ego_s = 0.0
        self.control.target_speed = C.kmh(self.ego_kmh)
        self.params.update(ego_kmh=self.ego_kmh, onset_ttc_s=onset_ttc, walker_start_m=start_s, walker_speed_mps=walk, curb_offset_m=offset,
                           walker_bp=bp.id, spawn_index=int(order[rank]), route_yaw_span_deg=self.yaw_span, yaw_limit_deg=SPAN_MAX_DEG, turn_s=TURN_S, cross_speed_mps=CROSS_SPEED_MPS,
                           onset_distance_m=onset_ttc * C.kmh(EGO_KMH), curb_line_m=CURB_LINE_M)

    def _curb_clear(self, wp, start_s):
        """True when the route has no junction from 5 m to the walker's start and no driving lane beside the ego lane on the walker's curb line."""
        import carla

        route, lat = Route(wp), float(wp.lane_width) / 2 + max(CURB_OFFSET_M)
        for d in range(5, int(start_s) + 1, 5):
            cx, cy, cz, _ = route.at(float(d), 0.0, 1)
            if self.ctx.map.get_waypoint(carla.Location(cx, cy, cz)).is_junction:
                return False
            x, y, z, _ = route.at(float(d), lat, -1)
            there = self.ctx.map.get_waypoint(carla.Location(x, y, z), project_to_road=False, lane_type=carla.LaneType.Any)
            if there is not None and there.lane_type == carla.LaneType.Driving:
                return False
        return True

    def _find_start(self, order, start_s):
        sp, wp, rank, self.yaw_span = straight_start(self.ctx, order, start_s + 60.0, accept=lambda w: self._curb_clear(w, start_s))
        return sp, wp, rank

    def _step(self, tick):
        import carla

        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        et = self.ego.get_transform()
        self.history.append((t_sim, et))
        del self.history[:-60]
        self.ego_s = self.route.project(et.location.x, et.location.y)[0]
        walker = self.actors["walker"]
        wl = walker.get_transform().location
        w_s, w_lat = self.route.project(wl.x, wl.y)
        dist = w_s - self.ego_s
        speed = C.speed_of(self.ego)
        if self.in_lane_t is None and self.onset_t is not None and abs(w_lat) < self.lane_w / 2:
            self.in_lane_t = t_sim
        onset = False
        self.slow_ticks = self.slow_ticks + 1 if speed < 0.3 else 0
        halted = tick >= HALT_TICKS and self.slow_ticks >= HALT_HOLD_TICKS          # braked to a stop before the TTC trigger: the onset still plays out
        if self.onset_t is None and ((0 < dist and ((dist <= self.onset_dist) if self.onset_dist else (C.ttc(dist, speed) <= self.onset_ttc))) or halted):
            self.onset_t, onset = t_sim, True
        fx, fy = C.forward(self.route_yaw)
        lx, ly = C.forward(self.route_yaw - 90.0)                     # to the left of the route
        if self.onset_t is None or self.variant == "parallel":
            walker.apply_control(carla.WalkerControl(carla.Vector3D(-fx, -fy, 0.0), self.walk_speed))
        else:
            since = t_sim - self.onset_t
            if since < self.turn_s:                                       # stop and turn to face the lane
                walker.apply_control(carla.WalkerControl(carla.Vector3D(-fx, -fy, 0.0), 0.0))
                yaw = self.route_yaw + 180.0 + 90.0 * since / self.turn_s
                walker.set_transform(carla.Transform(wl, carla.Rotation(yaw=yaw)))
            elif self.cleared_t is None and w_lat > -(self.lane_w / 2 + CLEAR_M):
                walker.apply_control(carla.WalkerControl(carla.Vector3D(lx, ly, 0.0), self.cross_speed))
            else:
                self.cleared_t = self.cleared_t or t_sim
                walker.apply_control(carla.WalkerControl(carla.Vector3D(lx, ly, 0.0), 0.0))
        self.min_dist = min(self.min_dist, math.hypot(wl.x - et.location.x, wl.y - et.location.y))
        if not self.done and self.onset_t is not None and speed < 0.3:
            self.done, self.outcome = True, "stopped"
        elif not self.done and dist < -3.0:
            self.done, self.outcome = True, "passed"
        return {"onset": int(onset), "walker_pose": "PARALLEL" if (self.onset_t is None or self.variant == "parallel") else "TURNING/CROSSING",
                "walker_lat": w_lat, "walker_in_lane": int(abs(w_lat) < self.lane_w / 2), "dist_to_walker": dist,
                "ttc_to_walker": C.ttc(dist, speed), "min_dist": self.min_dist, "ego_s": self.ego_s}

    def _apply(self, action, tick):
        self.control.brake = 1.0 if action == "BRAKE" else 0.0
        self.control.target_speed = {"GO": C.kmh(self.ego_kmh), "SLOW": C.kmh(15.0), "BRAKE": 0.0}[action]

    def oracle(self, t_sim):
        if self.variant == "parallel" or self.onset_t is None or t_sim < self.onset_t:
            return "GO"
        return "GO" if self.cleared_t is not None and t_sim >= self.cleared_t else "BRAKE"

    def label(self, t_sim):
        """The bank's graded label: clear or walking parallel GO, turned toward the lane SLOW, in the lane BRAKE (the oracle above drives the human arms)."""
        if self.oracle(t_sim) == "GO":
            return "GO"
        return "BRAKE" if self.in_lane_t is not None and t_sim >= self.in_lane_t else "SLOW"

    # -- what the arms get in camera pixels (flat ground, the ego near its lane centre)
    def range_m(self, box, t_capture):
        v = box[3] - CAM["h"] / 2.0
        return math.inf if v <= 1.0 else CAM["f"] * CAM["z"] / v + CAM["x"]

    def curb_dist_m(self, box, t_capture):
        d = self.range_m(box, t_capture) - CAM["x"]
        if math.isinf(d):
            return math.inf
        right = ((box[0] + box[2]) / 2.0 - CAM["w"] / 2.0) * d / CAM["f"]
        return abs(right - (self.lane_w / 2 + CURB_LINE_M))

    def bev_marks(self):
        """``[(x, y, z, text)]`` for the top-down review shot: the walker where it is now, with its offset from the ego lane's centre (right positive) and its CARLA lane id."""
        import carla

        wl = self.actors["walker"].get_transform().location
        lat = self.route.project(wl.x, wl.y)[1]
        return [(wl.x, wl.y, wl.z + 1.0, "walker %+.1f m lane %d" % (lat, self.ctx.map.get_waypoint(wl, lane_type=carla.LaneType.Any).lane_id))]

    def build(self):
        built = super().build()
        built.update(pilot="B1", bev_marks=self.bev_marks, params=self.params, oracle=self.oracle, label=self.label, instruction=None,
                     scene={"lane": self.lane, "lane_full": self.lane_full, "width": CAM["w"], "target_gap_m": 15.0, "curb_dist_m": self.curb_dist_m,
                            "range_m": self.range_m})
        return built


def metrics(rows):
    """Per-run B1 metrics: collision, stop distance to the walker, unneeded stops in ``parallel`` and the first-brake delay from the onset."""
    onset = next((r for r in rows if r["onset"]), None)
    brake = next((r for r in rows if onset and r["tick"] >= onset["tick"] and r["ego_brake"] >= 0.5), None)
    last = rows[-1]
    collision = any(r["collision"] for r in rows)
    stopped = onset is not None and last["ego_speed"] < 0.3 and last["dist_to_walker"] > 0
    unneeded = last["variant"] == "parallel" and brake is not None
    # step_out: the ego stopped short of the walker without a collision; parallel: it did not brake needlessly (and did not hit it)
    success = bool(stopped and not collision) if last["variant"] == "step_out" else bool(not unneeded and not collision)
    return {"success": success, "collision": int(collision), "stop_distance_m": last["dist_to_walker"] if last["ego_speed"] < 0.3 else None,
            "min_dist_m": last["min_dist"], "unneeded_brake": int(unneeded),
            "decision_time_s": (brake["t_sim"] - onset["t_sim"]) if brake and onset else None}


C.export(globals(), B1)
