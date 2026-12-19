"""A2: an occluded pedestrian warning from an infrastructure camera to an approaching car (docs/scenario_pilots.md).

A bus (vehicle.mitsubishi.fusorosa, hand brake on) stands at a mid-block stop in the right lane. A walker stands on the curb
just in front of its nose (0.2-0.5 m beyond the bus lane's right edge, 1 m ahead of the nose): from the adjacent lane the bus hides
it until the ego is within about 10 m of the nose. The ego, a car at 30 km/h in the adjacent (left) lane
of the same direction, comes up behind the bus and cannot see the walker through it (``occluded`` in the GT is a cast_ray
from the ego's eye). A pole camera across the road (12 m beyond the ego lane, 5 m ahead of the nose, 8 m up, fov 50) and looking at the bus front, sees the walker. Variants (paired by seed: the same scene, bus, walker and ego):
  step_out  when the ego is 3.9-4.3 s (seeded) from the bus nose the walker walks out from the curb at 1.4 m/s into the ego's
            lane (it needs about 2.7 s to reach it and 3.4 s to reach the ego's path);
  wait      the walker stays where it is.
Actions {CLEAR, WARN}: WARN brakes the ego at 6 m/s^2 (its velocity is set each tick), CLEAR lets it drive at 30 km/h again.
The oracle (for the human arms) is WARN from the step-out until the walker has left the ego's lane or the ego has stopped,
CLEAR otherwise. Outcomes: collision_walker | off_route (the ego hit scenery, which is a failure of its own) | stopped | passed (8 m beyond the bus nose) | timeout.
"""
import math

from runners import geometry as geo
from scenarios import _common as C
from scenarios.c1 import Route, straight_start

EGO_KMH = 30.0
BUS_DISTANCE_M = (55.0, 70.0)         # the bus nose this far ahead of the ego's start
BUS_HALF_LEN_M = 3.5
WALKER_CURB_M = (0.2, 0.5)            # the walker stands this far right of the bus lane's right edge (on the curb), at the nose
STEP_TTC_S = (3.9, 4.3)               # the walker steps out when the ego is this long from the nose line
WALK_SPEED_MPS = 1.4
CONTRAST_WALKERS = ("walker.pedestrian.0040", "walker.pedestrian.0041", "walker.pedestrian.0046")   # civilians (no uniform) with pole-view contrast ~0.1-0.12 against the white bus and pale road
WARN_DECEL = 6.0
POLE = {"w": 1280, "h": 720, "fov": 50.0, "height": 8.0, "side_gap": 12.0, "ahead_m": 5.0}   # across the road, beyond the ego lane; narrow fov: the walker is ~110 px tall
POLE["f"] = POLE["w"] / 2.0 / math.tan(math.radians(POLE["fov"]) / 2.0)
LANE_BEFORE_M, LANE_AFTER_M = 20.0, 15.0     # the ego-lane polygon around the nose line
MAX_S = 40.0
STEER_LOOKAHEAD_M = 14.0
HALT_S = 1.0                          # the ego has stopped (below 0.3 m/s) this long after the start: the walker steps out anyway
STEP_DEADLINE_S = 30.0                # ... and at the latest this long after the start
STOPPED_HOLD_S = 3.0                  # a run ends this long after the ego has stopped


def cam_axes(yaw_deg, pitch_deg):
    """Forward, right and up unit vectors of a camera at yaw/pitch (CARLA: yaw clockwise from above, y to the right)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    forward = (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p))
    right = (-math.sin(y), math.cos(y), 0.0)
    up = (-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), math.cos(p))
    return forward, right, up


def project_cam(pose, point):
    """Pixel of a world point from a camera ``pose`` = (x, y, z, yaw, pitch), or None when it is behind the camera."""
    fwd, right, up = cam_axes(pose[3], pose[4])
    d = (point[0] - pose[0], point[1] - pose[1], point[2] - pose[2])
    depth = sum(a * b for a, b in zip(d, fwd))
    if depth < 0.5:
        return None
    return (POLE["w"] / 2 + POLE["f"] * sum(a * b for a, b in zip(d, right)) / depth,
            POLE["h"] / 2 - POLE["f"] * sum(a * b for a, b in zip(d, up)) / depth)


def ground_point(pose, pixel, ground_z):
    """The world point on the plane z = ``ground_z`` that a camera pixel sees, or None (above the horizon)."""
    fwd, right, up = cam_axes(pose[3], pose[4])
    u, v = (pixel[0] - POLE["w"] / 2) / POLE["f"], -(pixel[1] - POLE["h"] / 2) / POLE["f"]
    ray = tuple(f + u * r + v * w for f, r, w in zip(fwd, right, up))
    if ray[2] >= 0:
        return None
    k = (ground_z - pose[2]) / ray[2]
    return pose[0] + k * ray[0], pose[1] + k * ray[1]


class A2(C.Pilot):
    id = "a2"
    VARIANTS = ("step_out", "wait")
    ACTIONS = ("CLEAR", "WARN")
    MAX_S = MAX_S

    def _build(self):
        import carla

        ctx = self.ctx
        order = ctx.rng.permutation(len(ctx.spawn_points))               # every draw before the variant is looked at
        bus_dist, curb0 = float(ctx.rng.uniform(*BUS_DISTANCE_M)), float(ctx.rng.uniform(*WALKER_CURB_M))
        step_ttc = float(ctx.rng.uniform(*STEP_TTC_S))
        step_ttc = self.opt("step_ttc_s", step_ttc)                     # options (after every seeded draw): where the walker steps out; halfout_m: it starts that far out from the bus
        halfout = self.opt("halfout_m", 0.0)
        walker_bp = ctx.bp_lib.find(CONTRAST_WALKERS[int(ctx.rng.integers(len(CONTRAST_WALKERS)))])      # the pole view needs a walker that stands out from the white bus and the pale road
        two_lane = []                                                    # spawn points with a same-direction driving lane on their left
        for index in order:
            wp = ctx.map.get_waypoint(ctx.spawn_points[int(index)].location)
            left = wp.get_left_lane()
            if left is not None and left.lane_type == carla.LaneType.Driving and wp.lane_id * left.lane_id > 0:
                two_lane.append(int(index))
        if not two_lane:
            raise RuntimeError("a2: no spawn point has a second driving lane in the same direction")
        # the first of them whose lane keeps its heading within 5 degrees past the bus (same rule as the other pilots)
        sp, wp, rank, self.yaw_span = straight_start(ctx, two_lane, bus_dist + 60.0)
        index = two_lane[rank]
        self.route = Route(wp)                                            # the bus lane's centre line: the ego follows it, one lane over
        self.W = W = wp.lane_width
        bx, by, bz, yaw = self.route.at(bus_dist)
        self.f = C.forward(yaw)
        self.r = (-self.f[1], self.f[0])                                  # right of the heading
        self.ground = bz
        bl = carla.Location(bx, by, bz)
        self.O = (bl.x + self.f[0] * BUS_HALF_LEN_M, bl.y + self.f[1] * BUS_HALF_LEN_M)         # the bus nose, on the bus lane's centre line
        ex, ey, ez, eyaw = self.route.at(0.0, W, 1)                       # the lane to the left of the bus lane
        self.spawn_ego(carla.Transform(carla.Location(ex, ey, ez + 0.3), carla.Rotation(yaw=eyaw)), C.kmh(EGO_KMH))
        bus = self.spawn("vehicle.mitsubishi.fusorosa", carla.Transform(carla.Location(bl.x, bl.y, bl.z + 0.3), carla.Rotation(yaw=yaw)), name="bus")
        bus.apply_control(carla.VehicleControl(hand_brake=True))
        wx, wy = self.O[0] + self.f[0] * 1.0 + self.r[0] * (0.5 * W + curb0 - halfout), self.O[1] + self.f[1] * 1.0 + self.r[1] * (0.5 * W + curb0 - halfout)
        left_dir = (-self.r[0], -self.r[1])
        self.left_dir = left_dir
        self.spawn(walker_bp, carla.Transform(carla.Location(wx, wy, self.ground + 0.1),
                                              carla.Rotation(yaw=math.degrees(math.atan2(left_dir[1], left_dir[0])))), name="walker")
        self.front_camera()
        side = 1.5 * W + POLE["side_gap"]
        pose_xy = (self.O[0] + left_dir[0] * side + self.f[0] * POLE["ahead_m"], self.O[1] + left_dir[1] * side + self.f[1] * POLE["ahead_m"])   # ahead of the nose: the bus does not block the walker
        aim = (self.O[0] - self.f[0] * 2.0 - self.r[0] * 1.0, self.O[1] - self.f[1] * 2.0 - self.r[1] * 1.0)         # aimed 2 m behind the nose, in the bus lane: the bus front, the walker and the ego lane in view
        cam_yaw = math.degrees(math.atan2(aim[1] - pose_xy[1], aim[0] - pose_xy[0]))
        pitch = -math.degrees(math.atan2(POLE["height"], math.dist(pose_xy, aim)))
        self.pole = (pose_xy[0], pose_xy[1], self.ground + POLE["height"], cam_yaw, pitch)
        bp = ctx.bp_lib.find("sensor.camera.rgb")
        for key, value in (("image_size_x", POLE["w"]), ("image_size_y", POLE["h"]), ("fov", POLE["fov"]), ("sensor_tick", 1.0 / ctx.cam_hz)):
            bp.set_attribute(key, str(value))
        self.cameras["pole"] = self.world.spawn_actor(bp, carla.Transform(
            carla.Location(*pose_xy, self.pole[2]), carla.Rotation(pitch=pitch, yaw=cam_yaw)))
        self.step_ttc, self.stepout_t, self.enter_t, self.warn, self.min_dist = step_ttc, None, None, False, math.inf
        self.step_reason = None
        self.rec, self._t_prev, self.stopped_since = [], None, None
        self.control.target_speed = C.kmh(EGO_KMH)
        self.params.update(ego_kmh=EGO_KMH, bus_distance_m=bus_dist, walker_curb_m=curb0, pole_fov=POLE["fov"], road_yaw=yaw, step_ttc_s=step_ttc, walker_speed_mps=WALK_SPEED_MPS,
                           warn_decel_mps2=WARN_DECEL, lane_width_m=W, pole_camera=list(self.pole), bus_nose=list(self.O),
                           bus="vehicle.mitsubishi.fusorosa", walker_bp=walker_bp.id, spawn_index=index, route_yaw_span_deg=self.yaw_span,
                           yaw_limit_deg=5.0, notes="the walker is small in the pole view: about 110 px tall of 720 (55 px at a 640x360 input), 20 px wide; pole fov 50 degrees, 17 m away", halt_s=HALT_S, step_deadline_s=STEP_DEADLINE_S,
                           occlusion="world.cast_ray from the ego's eye (Vehicles label) to the walker's chest")

    # -- geometry in the bus-lane frame: lateral is positive to the right, the ego lane is [-1.5 W, -0.5 W]
    def _frame(self, x, y):
        dx, dy = x - self.O[0], y - self.O[1]
        return dx * self.f[0] + dy * self.f[1], dx * self.r[0] + dy * self.r[1]

    def _blocked(self, a, b, tag):
        """True when a Vehicles hit of ``world.cast_ray`` lies between a and b (not the ego's own body next to ``a``)."""
        import carla

        labels = tuple(getattr(carla.CityObjectLabel, n) for n in ("Car", "Bus", "Truck", "Vehicles") if hasattr(carla.CityObjectLabel, n))   # 0.9.15 has no "Vehicles"
        total = math.dist(a, b)
        for hit in self.world.cast_ray(carla.Location(*a), carla.Location(*b)):
            d = math.dist(a, (hit.location.x, hit.location.y, hit.location.z))
            if hit.label in labels and 3.0 < d < total - 0.3:
                return True
        return False

    def _step(self, tick):
        import carla

        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        dt = 0.0 if self._t_prev is None else t_sim - self._t_prev
        self._t_prev = t_sim
        et = self.ego.get_transform()
        speed = C.speed_of(self.ego)
        walker = self.actors["walker"]
        wl = walker.get_location()
        ahead, _ = self._frame(et.location.x, et.location.y)
        d_nose = -ahead
        if self.variant == "step_out" and self.stepout_t is None:
            since = t_sim - self._t0
            reason = ("ttc" if 0 < d_nose and C.ttc(d_nose, speed) <= self.step_ttc else
                      "halted" if since > HALT_S and speed < 0.3 else        # braked to a stop first: the step-out still plays out
                      "deadline" if since >= STEP_DEADLINE_S else None)      # never got there in time (off the route, too slow)
            if reason:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(self.left_dir[0], self.left_dir[1], 0.0), WALK_SPEED_MPS))
                self.stepout_t, self.step_reason = t_sim, reason
        _, lateral = self._frame(wl.x, wl.y)
        in_ego_lane = -1.5 * self.W <= lateral <= -0.5 * self.W
        if in_ego_lane and self.enter_t is None:
            self.enter_t = t_sim
        if self.stepout_t is not None and lateral < -2.0 * self.W - 0.5:      # across and past the ego lane: it stops there
            walker.apply_control(carla.WalkerControl(carla.Vector3D(0.0, 0.0, 0.0), 0.0))
        eye = (et.location.x + self.f[0] * 0.5, et.location.y + self.f[1] * 0.5, et.location.z + 1.4)
        chest = (wl.x, wl.y, wl.z + 1.0)
        occluded = self._blocked(eye, chest, "ego")
        pole_blocked = self._blocked(self.pole[:3], chest, "pole")
        dist = math.dist((et.location.x, et.location.y), (wl.x, wl.y))
        self.min_dist = min(self.min_dist, dist)
        if self.warn and dt > 0:                                              # WARN: brake at WARN_DECEL, exactly
            v = max(0.0, speed - WARN_DECEL * dt)
            fx, fy = C.forward(et.rotation.yaw)
            self.ego.set_target_velocity(carla.Vector3D(fx * v, fy * v, 0.0))
        self.rec.append({"t": t_sim, "stepping": self.stepout_t is not None and not (lateral < -2.0 * self.W - 0.5), "speed": speed})
        del self.rec[:-400]
        self.stopped_since = (self.stopped_since or t_sim) if (t_sim - self._t0 > 1.0 and speed < 0.3) else None
        if not self.done and self.stopped_since is not None and t_sim - self.stopped_since >= STOPPED_HOLD_S:   # watch the walker a while
            self.done, self.outcome = True, "stopped"
        elif not self.done and d_nose < -8.0:
            self.done, self.outcome = True, "passed"
        return {"warn": int(self.warn), "occluded": int(occluded), "pole_sees_walker": int(not pole_blocked),
                "walker_lateral_m": lateral, "walker_in_ego_lane": int(in_ego_lane), "d_nose": d_nose,
                "ttc_nose": C.ttc(d_nose, speed), "dist_ego_walker": dist, "min_dist": self.min_dist,
                "stepout": int(self.stepout_t is not None), "stepout_t": self.stepout_t if self.stepout_t is not None else "",
                "stepout_reason": self.step_reason or "",
                "collision_walker": int(any(c.startswith("walker.") for c in self.collisions)),
                "off_route": int(any(not c.startswith("walker.") for c in self.collisions))}

    def _collision_outcome(self):
        return "collision_walker" if any(c.startswith("walker.") for c in self.collisions) else "off_route"

    def _steer(self, actor=None):
        """Pure pursuit on the left lane: a point STEER_LOOKAHEAD_M ahead on the bus lane's centre line, one lane width over.
        Following the straight route rather than ``wp.next`` keeps the ego out of a turn lane or a fork."""
        t = (actor or self.ego).get_transform()
        s, _ = self.route.project(t.location.x, t.location.y)
        tx, ty, _, _ = self.route.at(s + STEER_LOOKAHEAD_M, self.W, 1)
        yaw = math.radians(t.rotation.yaw)
        dx, dy = tx - t.location.x, ty - t.location.y
        alpha = math.atan2(-math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy)
        return max(-1.0, min(1.0, math.atan2(2 * 2.8 * math.sin(alpha), STEER_LOOKAHEAD_M) / 0.6))

    def _drive(self):
        if not self.warn:
            super()._drive()
        else:                       # velocity is set in _step; keep the wheels straight and the pedals off
            import carla
            self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=self._steer()))

    def _apply(self, action, tick):
        self.warn = action == "WARN"

    # -- what the arms get (pole camera pixels)
    def _lane_polygon(self, full=False):
        """The ego lane in the pole camera: the swept corridor along the lane centre (``full``: the whole lane, strip from edge to edge)."""
        W = self.W
        if full:
            world = [(self.O[0] + self.f[0] * a + self.r[0] * b, self.O[1] + self.f[1] * a + self.r[1] * b, self.ground)
                     for a, b in ((-LANE_BEFORE_M, -0.5 * W), (-LANE_BEFORE_M, -1.5 * W), (LANE_AFTER_M, -1.5 * W), (LANE_AFTER_M, -0.5 * W))]
        else:
            world = geo.swept_corridor([(self.O[0] + self.f[0] * a - self.r[0] * W, self.O[1] + self.f[1] * a - self.r[1] * W, self.ground)
                                        for a in (-LANE_BEFORE_M, LANE_AFTER_M)], self.ego_width_m)
        pts = [project_cam(self.pole, p) for p in world]
        return C.clip_to_image([p for p in pts if p], POLE["w"], POLE["h"])

    def edge_dist_m(self, box, t_capture):
        """Ground distance (m) from the person in ``box`` (feet = bottom centre) to the ego lane's nearest edge: positive outside
        the lane, negative inside. Static camera, so it needs no recorded state; no ground point returns NO_GROUND_M."""
        g = ground_point(self.pole, ((box[0] + box[2]) / 2.0, box[3]), self.ground)
        if g is None:
            return NO_GROUND_M
        lateral = self._frame(*g)[1]
        lo, hi = -1.5 * self.W, -0.5 * self.W
        if lateral > hi:
            return lateral - hi
        if lateral < lo:
            return lo - lateral
        return -min(lateral - lo, hi - lateral)

    def oracle(self, t_sim):
        rows = list(self.rec)
        if not rows:
            return "CLEAR"
        r = min(rows, key=lambda x: abs(x["t"] - t_sim))
        return "WARN" if r["stepping"] and r["speed"] > 0.3 else "CLEAR"

    def build(self):
        built = super().build()
        built.update(pilot="A2", oracle=self.oracle, scene={"lane": self._lane_polygon(), "lane_full": self._lane_polygon(full=True), "edge_dist_m": self.edge_dist_m})
        return built


NO_GROUND_M = 1.0e6


def metrics(gt, decisions, params):
    """The spec's A2 metrics from a run's rows: collision, minimum distance, warn lead time, false warns."""
    if not gt:
        return {}
    last = gt[-1]
    warns = [d for d in decisions if d["action"] == "WARN"]
    first_warn = warns[0]["t_apply_sim"] if warns else None
    step = next((r["t_sim"] for r in gt if r.get("stepout")), None)
    enter = next((r["t_sim"] for r in gt if r.get("walker_in_ego_lane")), None)
    hit, off = bool(last.get("collision_walker")), bool(last.get("off_route"))
    out = {"collision_walker": hit, "off_route": off, "collision": hit,      # the hazard outcome is hitting the walker; scenery is off_route
           "min_dist_m": last["min_dist"], "stepped_out": step is not None, "stepout_reason": last.get("stepout_reason") or None,
           "first_warn_t": first_warn, "warn_after_stepout_s": (first_warn - step) if (first_warn is not None and step is not None) else None,
           "warn_lead_s": (enter - first_warn) if (first_warn is not None and enter is not None) else None,
           "warn_decisions": len(warns), "ego_final_speed": last["ego_speed"]}
    if last["variant"] == "wait":
        out["false_warn"] = bool(warns)
    out["success"] = (not hit and not off) and (not out.get("false_warn"))
    return out


C.export(globals(), A2)
