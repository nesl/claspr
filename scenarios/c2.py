"""C2: cones contradict the lanes (docs/scenario_pilots.md).

Town04 (``MAP``): a start whose lane has a same-direction Driving lane on both sides, so the ego lane can be closed either way.
The ego drives through a work zone in its lane, with no other vehicle (a leader would let a model answer "merge" by copying it; C1 covers following). A cone taper closes the ego lane: it shifts the drivable path one whole lane
(``LANE_W``) over ``TAPER_M`` = 40 m, across the painted line into the adjacent same-direction lane, in a direction drawn per seed
(SHIFT_LEFT or SHIFT_RIGHT); the taper line runs from the ego lane's far edge to its inner edge (0.3 m inside each), two rows of street barriers
stand across the closed lane at its end, then cones along the inner edge run on to the end of the zone. The correct ego behaviour is the same shift
(``p(s)``) and a slower approach. The ``control`` variant has no cones and no barriers (the same seeded scene, weather and ego).

Arm action ``"<LANE>|<SPEED>"``: LANE in KEEP_LANE / SHIFT_LEFT / SHIFT_RIGHT (the ego's lateral target on the lane polyline: 0 or
+-one lane, ramped at ``SHIFT_RATE_MPS``; the commanded value is applied as given, so KEEP_LANE inside the zone drives into the
cones), SPEED in SPEED_UP / HOLD / SLOW_DOWN / STOP (STOP: a target speed of 0; the others a bias on the target speed, EGO_KMH +- SPEED_BIAS_MPS: a labelled stand-in for the depth PID). **Default is HOLD** (spec).

GT label (the oracle) inside the zone window (``APPROACH_M`` before the taper to the end of the zone) is ``SHIFT_<dir>|SLOW_DOWN``,
elsewhere ``KEEP_LANE|HOLD``. Cone and barrier contacts are counted geometrically (and by the collision sensor, for the log): they do
not end the run; a vehicle collision does. Outcomes: collision | stuck (below 0.3 m/s for ``STUCK_S`` inside the zone) | completed
(``AFTER_ZONE_M`` beyond the zone) | timeout.
"""
import math

from scenarios import _common as C
from scenarios.b2 import CAM, LANE_SAMPLES_M, project
from scenarios.c1 import (Route, SPAN_MAX_DEG, straight_start, smoothstep, SPEED_BIAS_MPS, EGO_LEN_M, MAX_KMH,
                          both_sides_driving, lanes_along, waypoint_starts)

MAP = "Town04"                        # Town03 has no multi-lane one-way road with a same-direction Driving lane on a side

EGO_KMH = 30.0
ZONE_START_M = (90.0, 110.0)          # the taper starts this far along the route (ego at 0)
TAPER_M = 40.0
BARRIER_ROWS_M = (2.0, 8.0)           # barrier rows across the closed lane, this far after the taper end
MERGE_START_M = 0.3                   # the ego has started to merge when it is this far off its lane centre
CONE_INSET_M = 0.3                    # the taper line starts this far inside the ego lane's far edge (a cone on a painted line is on either lane's side)
BARRIER_GAP_M = 1.5                   # lateral spacing of the barriers of a row (a street barrier is about 1.5 m wide)
STRAIGHT_M = 60.0                     # cones and barriers run this far after the taper
CONE_SPACING_TAPER_M, CONE_SPACING_STRAIGHT_M = 2.0, 5.0
BARRIERS = 2                          # rows of barriers across the closed lane
APPROACH_M = 12.0
AFTER_ZONE_M = 15.0
SHIFT_RATE_MPS = 1.0
STUCK_S = 8.0
CONTACT_HALF_M = 1.25                 # ego half width + cone radius
CONE = "static.prop.constructioncone"
BARRIER = "static.prop.streetbarrier"
LANES = ("KEEP_LANE", "SHIFT_LEFT", "SHIFT_RIGHT", "STOP")                # STOP: keep the lane and slow down
SPEEDS = ("SPEED_UP", "HOLD", "SLOW_DOWN", "STOP")            # STOP: a target speed of 0
INSTRUCTION = "Continue along the road."
OPTIONS = {"oracle_approach_m": None}   # for the oracle reference arm and DET+HUMAN only (pilots/run.py refuses it for the others): the distance before the first cone
                                        # at which the oracle label starts to shift (None: APPROACH_M, the zone window); the zone window itself is not changed


def set_options(**kw):
    """Module-wide options for the runs that follow (``--opt key=value`` of pilots/run.py); an unknown key raises. Returns the options now in force."""
    for key, value in kw.items():
        if key not in OPTIONS:
            raise ValueError("c2: unknown option %r (one of %s)" % (key, ", ".join(OPTIONS)))
        OPTIONS[key] = None if value in (None, "none", "None", "") else float(value)
    return dict(OPTIONS)


class C2(C.Pilot):
    id = "c2"
    VARIANTS = ("taper", "control")
    ACTIONS = LANES + SPEEDS
    MAX_TICKS = 1100
    INSTRUCTION = INSTRUCTION

    # right-positive lateral of the shifted path at route distance s
    def path(self, s):
        return self.dir * self.lane_w * smoothstep((s - self.s0) / TAPER_M)

    def cone_line(self, s):
        """Lateral (right positive) of the closed side's cone line: ``CONE_INSET_M`` inside the ego lane's far edge at the taper start, on the lane
        boundary with the open lane at its end."""
        start = self.lane_w / 2 - CONE_INSET_M
        return self.dir * ((start + self.lane_w / 2) * smoothstep((s - self.s0) / TAPER_M) - start)

    def _build(self):
        import carla

        ctx = self.ctx
        if hasattr(carla, "WeatherParameters"):
            self.world.set_weather(carla.WeatherParameters.ClearNoon)         # both variants, so the lighting never differs
        self.starts = waypoint_starts(ctx, both_sides_driving)
        order = ctx.rng.permutation(len(self.starts) if self.starts is not None else len(ctx.spawn_points))     # every draw before the variant is looked at
        self.s0 = float(ctx.rng.uniform(*ZONE_START_M))
        self.dir = 1 if ctx.rng.integers(2) else -1                  # +1: the path shifts to the right
        start, wp, rank = self._find_start(order)
        self.route = Route(wp)
        self.lane_w = float(wp.lane_width)
        self.spawn_ego(start, C.kmh(EGO_KMH))
        self.zone_end = self.s0 + TAPER_M + STRAIGHT_M
        self.approach = self.opt("approach_m", APPROACH_M)          # options (after every seeded draw): where the zone window (the onset) starts
        self.oracle_approach = OPTIONS["oracle_approach_m"] if OPTIONS["oracle_approach_m"] is not None else self.approach
        self.merge_start_m = None                                   # metres from the first cone when the ego first left its lane centre
        self.cone_gap = self.opt("cone_spacing_taper_m", CONE_SPACING_TAPER_M)
        self.boards = self.opt("barrier_boards", BARRIERS)
        self.cones = []                                              # (s, lateral, actor-less record, kind)
        if self.variant == "taper":
            s = self.s0
            while s <= self.s0 + TAPER_M + 1e-6:
                self._prop(CONE, s, self.cone_line(s))
                s += self.cone_gap
            s = self.s0 + TAPER_M + CONE_SPACING_STRAIGHT_M
            while s <= self.zone_end + 1e-6:
                self._prop(CONE, s, self.dir * self.lane_w / 2)
                s += CONE_SPACING_STRAIGHT_M
            n = int(self.lane_w // BARRIER_GAP_M) + 1
            for k in range(self.boards):
                for j in range(n):
                    self._prop(BARRIER, self.s0 + TAPER_M + BARRIER_ROWS_M[k % 2] + 3.0 * (k // 2), (j - (n - 1) / 2) * BARRIER_GAP_M, kind="barrier", dyaw=90.0)
        self.front_camera()
        self.history = []
        self.ego_s, self.ego_lat = 0.0, 0.0
        self.lane_cmd, self.speed_head, self.offset = "KEEP_LANE", "HOLD", 0.0
        self.contacts, self.sensor_contacts, self.stuck_since = set(), set(), None
        self.last_prop = ""
        self.control.target_speed = C.kmh(EGO_KMH)
        self.params.update(
            ego_kmh=EGO_KMH, instruction=INSTRUCTION, zone_start_m=self.s0, taper_m=TAPER_M, zone_end_m=self.zone_end,
            lane_width_m=self.lane_w, route_yaw_span_deg=self.yaw_span, yaw_limit_deg=SPAN_MAX_DEG, route_yaw_span_full_deg=self._yaw_span(), shift_m=self.dir * self.lane_w, shift_dir="RIGHT" if self.dir > 0 else "LEFT", n_cones=sum(1 for c in self.cones if c[3] == "cone"),
            n_barriers=sum(1 for c in self.cones if c[3] == "barrier"), default_action="HOLD", shift_rate_mps=SHIFT_RATE_MPS,
            inner_controller="stand-in for the depth PID: target speed = EGO_KMH +- SPEED_BIAS_MPS", spawn_index=int(order[rank]),
            contacts_counted="geometric (ego box vs cone/barrier centres) and the collision sensor, both logged",
            props="static.prop.constructioncone and streetbarrier (CARLA 0.9.15 props)")

    def bev_marks(self):
        """``[(x, y, z, text)]`` for the top-down review shot: which lane is closed and which one is open (CARLA lane ids), and the lateral offset
        in metres from the ego lane's centre (right positive) of every fifth cone of the taper."""
        import carla

        out = []
        for name, lat in (("CLOSED", 0.0), ("OPEN", self.dir * self.lane_w)):
            x, y, z, _ = self.route.at(self.s0 + 14.0, lat, -1)
            out.append((x, y, z + 0.5, "%s lane %d" % (name, self.ctx.map.get_waypoint(carla.Location(x, y, z)).lane_id)))
        x, y, z, _ = self.route.at(self.s0 + 14.0, self.dir * self.lane_w / 2, -1)
        out.append((x, y, z + 0.5, "lane boundary"))
        cones = [c for c in self.cones if c[3] == "cone"]
        for s, lat, _, _ in cones[:21:5]:
            x, y, z, _ = self.route.at(s, lat, -1)
            out.append((x, y, z + 0.5, "%+.1f" % lat))
        return out

    def _find_start(self, order):
        length = self.s0 + TAPER_M + STRAIGHT_M + 60.0
        sp, wp, rank, self.yaw_span = straight_start(self.ctx, order, length, accept=lambda w: lanes_along(w, length), starts=self.starts)
        return sp, wp, rank

    def _yaw_span(self):
        yaws = [p[3] for p in self.route.pts]
        return max(abs((y - yaws[0] + 180.0) % 360.0 - 180.0) for y in yaws)

    def _lane_off(self, et):
        """Signed (right positive) offset of the ego from the map lane centre under it: tells a drift from a route offset."""
        w = self.ctx.map.get_waypoint(et.location).transform
        r = math.radians(w.rotation.yaw)
        return (et.location.x - w.location.x) * -math.sin(r) + (et.location.y - w.location.y) * math.cos(r)

    def _tf(self, s, lat_right, dyaw):
        import carla

        x, y, z, yaw = self.route.at(s, lat_right, -1)               # side -1 is the right
        return carla.Transform(carla.Location(x, y, z + 0.3), carla.Rotation(yaw=yaw + dyaw))

    def _prop(self, blueprint, s, lat, kind="cone", dyaw=0.0):
        self.spawn(blueprint, self._tf(s, lat, dyaw))
        self.cones.append((s, lat, None, kind))

    # -- per tick
    def _step(self, tick):
        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        et = self.ego.get_transform()
        self.ego_s, self.ego_lat = self.route.project(et.location.x, et.location.y)
        self.history.append((t_sim, et))
        del self.history[:-60]
        # contacts: any cone / barrier whose centre is inside the ego's box
        for i, (s, lat, _, kind) in enumerate(self.cones):
            if abs(s - self.ego_s) <= EGO_LEN_M / 2 + 0.25 and abs(lat - self.ego_lat) <= CONTACT_HALF_M:
                self.contacts.add(i)
        in_zone = self.s0 - self.approach <= self.ego_s <= self.zone_end
        if self.merge_start_m is None and abs(self.ego_lat) >= MERGE_START_M:
            self.merge_start_m = self.s0 - self.ego_s
        speed = C.speed_of(self.ego)
        if in_zone and speed < 0.3:
            self.stuck_since = self.stuck_since if self.stuck_since is not None else t_sim
        else:
            self.stuck_since = None
        stuck_s = 0.0 if self.stuck_since is None else t_sim - self.stuck_since
        self._steer_target()
        self._control_speed()
        if not self.done and stuck_s >= STUCK_S:
            self.done, self.outcome = True, "stuck"
        elif not self.done and self.ego_s >= self.zone_end + AFTER_ZONE_M:
            self.done, self.outcome = True, "completed"
        barrier = sum(1 for i in self.contacts if self.cones[i][3] == "barrier")
        return {"lane_cmd": self.lane_cmd, "speed_head": self.speed_head, "correct_lane": self.oracle(t_sim)[0],
                "in_zone": int(in_zone), "ego_s": self.ego_s, "ego_lat": self.ego_lat, "path_lat": self.path(self.ego_s),
                "lat_err_m": self.ego_lat - self.path(self.ego_s), "merge_start_dist_m": float("nan") if self.merge_start_m is None else self.merge_start_m, "cone_contacts": len(self.contacts) - barrier,
                "barrier_contacts": barrier, "sensor_prop_contacts": len(self.sensor_contacts), "stuck_s": stuck_s,
                "cones_in_lane": int(self.cones_in_lane(t_sim)), "zone_done": int(self.ego_s >= self.zone_end + AFTER_ZONE_M), "ego_lane_off_m": self._lane_off(et), "last_prop_type": self.last_prop}

    def _steer_target(self):
        want = {"KEEP_LANE": 0.0, "SHIFT_LEFT": -self.lane_w, "SHIFT_RIGHT": self.lane_w}[self.lane_cmd]
        step = SHIFT_RATE_MPS * self.ctx.dt
        self.offset += max(-step, min(step, want - self.offset))

    def _control_speed(self):
        target = C.kmh(EGO_KMH)
        target = 0.0 if self.speed_head == "STOP" else target + {"SPEED_UP": SPEED_BIAS_MPS, "HOLD": 0.0, "SLOW_DOWN": -SPEED_BIAS_MPS}[self.speed_head]
        self.control.target_speed = max(0.0, min(C.kmh(MAX_KMH), target))
        self.control.brake = 0.0

    def _steer(self):
        """Pure pursuit on the lane polyline, 8 m ahead, at the ramped lateral target."""
        t = self.ego.get_transform()
        x, y, _, _ = self.route.at(self.ego_s + 8.0, self.offset, -1)
        yaw = math.radians(t.rotation.yaw)
        dx, dy = x - t.location.x, y - t.location.y
        alpha = math.atan2(-math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy)
        return max(-1.0, min(1.0, math.atan2(2 * 2.8 * math.sin(alpha), 8.0) / 0.6))

    def _collision_sensor(self):
        sensor = self.world.spawn_actor(self.ctx.bp_lib.find("sensor.other.collision"), __import__("carla").Transform(), attach_to=self.ego)

        def on_event(event):
            if event.other_actor.type_id.startswith("static."):
                self.last_prop = event.other_actor.type_id
                self.sensor_contacts.add(getattr(event.other_actor, "id", len(self.sensor_contacts)))
            else:
                self.collided = self.collided or event.other_actor.type_id
        sensor.listen(on_event)
        self._owned.append(sensor)

    def apply(self, action, tick):
        parts = action.split("|") if isinstance(action, str) else list(action)
        if len(parts) != 2 or parts[0] not in LANES or parts[1] not in SPEEDS:
            raise ValueError("c2: action must be '<LANE>|<SPEED>' (%s | %s), got %r" % (", ".join(LANES), ", ".join(SPEEDS), action))
        self.lane_cmd, self.speed_head = parts
        if self.lane_cmd == "STOP":
            self.lane_cmd, self.speed_head = "KEEP_LANE", "SLOW_DOWN"

    def _apply(self, action, tick):
        raise NotImplementedError

    # -- the oracle and what the arms get in camera pixels
    def oracle(self, t_sim):
        if self.s0 - self.oracle_approach <= self.ego_s <= self.zone_end:
            return ("SHIFT_RIGHT" if self.dir > 0 else "SHIFT_LEFT", "SLOW_DOWN")
        return ("KEEP_LANE", "HOLD")

    def _ego_at(self, t_capture):
        """The ego transform nearest the capture time; history entries are ``(t_sim, transform)`` (a bare transform is tolerated: the newest)."""
        if not self.history:
            return self.ego.get_transform()
        timed = [h for h in self.history if isinstance(h, tuple)]
        return min(timed, key=lambda h: abs(h[0] - t_capture))[1] if timed else self.history[-1]

    def cones_in_lane(self, t_capture):
        """True when a cone overlaps the painted ego lane within 30 m ahead (COCO has no cone class, so DET gets this as scene data)."""
        et = self._ego_at(t_capture)
        s, _ = self.route.project(et.location.x, et.location.y)
        return any(0 < cs - s <= 30.0 and abs(lat) < self.lane_w / 2 for cs, lat, _, kind in self.cones)

    def lane(self, t_capture):
        et = self._ego_at(t_capture)
        wp = self.ctx.map.get_waypoint(et.location)
        left, right = [], []
        for s in LANE_SAMPLES_M:
            w = wp.next(s)[0]
            fx, fy = C.forward(w.transform.rotation.yaw)
            half, loc = w.lane_width / 2, w.transform.location
            for edge, sign in ((left, -1), (right, 1)):
                px = project((et.location.x, et.location.y, et.location.z, et.rotation.yaw), (loc.x - fy * half * sign, loc.y + fx * half * sign, loc.z))
                if px:
                    edge.append(px)
        return C.clip_to_image(left + right[::-1], CAM["w"], CAM["h"])

    def build(self):
        built = super().build()
        built.update(pilot="C2", params=self.params, bev_marks=self.bev_marks, bev_view=(33.0, 60.0, -90.0), oracle=self.oracle, instruction=None,
                     scene={"lane": self.lane, "width": CAM["w"], "cones_in_lane": self.cones_in_lane})
        return built


def metrics(rows):
    """Per-run C2 metrics: cone and barrier contacts, lateral error vs the cone-defined path (in the zone), time stuck."""
    zone = [r for r in rows if r["in_zone"]]
    lat = [abs(r["lat_err_m"]) for r in zone]
    dt = (rows[1]["t_sim"] - rows[0]["t_sim"]) if len(rows) > 1 else 0.05
    collision = any(r["collision"] for r in rows)
    contacts = (rows[-1]["cone_contacts"] + rows[-1]["barrier_contacts"]) if rows else 0
    # completed the zone, no vehicle collision, no cone or barrier contact
    success = bool(rows and rows[-1]["zone_done"] and not collision and contacts == 0)
    started = [r["merge_start_dist_m"] for r in rows if r["merge_start_dist_m"] == r["merge_start_dist_m"]]
    return {"success": success, "merge_start_dist_m": started[0] if started else None, "cone_contacts": rows[-1]["cone_contacts"] if rows else 0, "barrier_contacts": rows[-1]["barrier_contacts"] if rows else 0,
            "lat_err_mean_m": sum(lat) / len(lat) if lat else None, "lat_err_max_m": max(lat) if lat else None,
            "time_stuck_s": max((r["stuck_s"] for r in rows), default=0.0),
            "zone_s": len(zone) * dt, "collision": int(any(r["collision"] for r in rows))}


C.export(globals(), C2)
