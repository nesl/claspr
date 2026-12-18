"""A2: an occluded pedestrian warning from an infrastructure camera to an approaching car (docs/scenario_pilots.md).

A bus (vehicle.mitsubishi.fusorosa, hand brake on) stands at a mid-block stop in the right lane. A walker stands just in front
of its nose, on the bus lane (0.2-0.8 m right of its centre line, seeded: a bus covers only a thin wedge of the road behind it,
so a walker at the curb would be seen past it from the adjacent lane). The ego, a car at 30 km/h in the adjacent (left) lane
of the same direction, comes up behind the bus and cannot see the walker through it (``occluded`` in the GT is a cast_ray
from the ego's eye). A pole camera across the road (12 m beyond the ego lane, 8 m up, pitched 25 degrees down) and looking at the bus front, sees the walker. Variants (paired by seed: the same scene, bus, walker and ego):
  step_out  when the ego is 2.0-2.4 s (seeded) from the bus nose the walker walks out from in front of the bus at 1.4 m/s into the
            ego's lane;
  wait      the walker stays where it is.
Actions {CLEAR, WARN}: WARN brakes the ego at 6 m/s^2 (its velocity is set each tick), CLEAR lets it drive at 30 km/h again.
The oracle (for the human arms) is WARN from the step-out until the walker has left the ego's lane or the ego has stopped,
CLEAR otherwise. Outcomes: collision | stopped | passed (8 m beyond the bus nose) | timeout.
"""
import math

from scenarios import _common as C

EGO_KMH = 30.0
BUS_DISTANCE_M = (55.0, 70.0)         # the bus nose this far ahead of the ego's start
BUS_HALF_LEN_M = 3.5
WALKER_LATERAL_M = (0.2, 0.8)         # the walker stands this far right of the bus lane's centre line, at the nose
STEP_TTC_S = (2.0, 2.4)               # the walker steps out when the ego is this long from the nose line
WALK_SPEED_MPS = 1.4
WARN_DECEL = 6.0
POLE = {"w": 1280, "h": 720, "f": 640.0, "height": 8.0, "pitch": -25.0, "side_gap": 12.0}   # across the road, beyond the ego lane
LANE_BEFORE_M, LANE_AFTER_M = 20.0, 15.0     # the ego-lane polygon around the nose line
MAX_S = 40.0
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
        bus_dist, lateral0 = float(ctx.rng.uniform(*BUS_DISTANCE_M)), float(ctx.rng.uniform(*WALKER_LATERAL_M))
        step_ttc = float(ctx.rng.uniform(*STEP_TTC_S))
        walker_bp = C.pick_walker(ctx)
        wp = left = None
        for index in order:                                               # the first spawn point with a same-direction lane on its left
            sp = ctx.spawn_points[int(index)]
            wp = ctx.map.get_waypoint(sp.location)
            left = wp.get_left_lane()
            if left is not None and left.lane_type == carla.LaneType.Driving and wp.lane_id * left.lane_id > 0:
                break
            wp = left = None
        if wp is None:
            raise RuntimeError("a2: no spawn point has a second driving lane in the same direction")
        self.W = W = wp.lane_width
        bus_wp = wp.next(bus_dist)[0]
        yaw = bus_wp.transform.rotation.yaw
        self.f = C.forward(yaw)
        self.r = (-self.f[1], self.f[0])                                  # right of the heading
        self.ground = bus_wp.transform.location.z
        bl = bus_wp.transform.location
        self.O = (bl.x + self.f[0] * BUS_HALF_LEN_M, bl.y + self.f[1] * BUS_HALF_LEN_M)         # the bus nose, on the bus lane's centre line
        ego_t = left.transform
        self.spawn_ego(carla.Transform(carla.Location(ego_t.location.x, ego_t.location.y, ego_t.location.z + 0.3),
                                       carla.Rotation(yaw=ego_t.rotation.yaw)), C.kmh(EGO_KMH))
        bus = self.spawn("vehicle.mitsubishi.fusorosa", carla.Transform(carla.Location(bl.x, bl.y, bl.z + 0.3), carla.Rotation(yaw=yaw)), name="bus")
        bus.apply_control(carla.VehicleControl(hand_brake=True))
        wx, wy = self.O[0] + self.f[0] * 1.0 + self.r[0] * lateral0, self.O[1] + self.f[1] * 1.0 + self.r[1] * lateral0
        left_dir = (-self.r[0], -self.r[1])
        self.left_dir = left_dir
        self.spawn(walker_bp, carla.Transform(carla.Location(wx, wy, self.ground + 0.1),
                                              carla.Rotation(yaw=math.degrees(math.atan2(left_dir[1], left_dir[0])))), name="walker")
        self.front_camera()
        pose_xy = (self.O[0] + left_dir[0] * (1.5 * W + POLE["side_gap"]), self.O[1] + left_dir[1] * (1.5 * W + POLE["side_gap"]))
        self.pole = (pose_xy[0], pose_xy[1], self.ground + POLE["height"], yaw + 90.0, POLE["pitch"])
        bp = ctx.bp_lib.find("sensor.camera.rgb")
        for key, value in (("image_size_x", POLE["w"]), ("image_size_y", POLE["h"]), ("fov", 90), ("sensor_tick", 1.0 / ctx.cam_hz)):
            bp.set_attribute(key, str(value))
        self.cameras["pole"] = self.world.spawn_actor(bp, carla.Transform(
            carla.Location(*pose_xy, self.pole[2]), carla.Rotation(pitch=POLE["pitch"], yaw=yaw + 90.0)))
        self.step_ttc, self.stepout_t, self.enter_t, self.warn, self.min_dist = step_ttc, None, None, False, math.inf
        self.rec, self._t_prev, self.stopped_since = [], None, None
        self.control.target_speed = C.kmh(EGO_KMH)
        self.params.update(ego_kmh=EGO_KMH, bus_distance_m=bus_dist, walker_lateral_m=lateral0, step_ttc_s=step_ttc, walker_speed_mps=WALK_SPEED_MPS,
                           warn_decel_mps2=WARN_DECEL, lane_width_m=W, pole_camera=list(self.pole), bus_nose=list(self.O),
                           bus="vehicle.mitsubishi.fusorosa", walker_bp=walker_bp.id, spawn_index=int(index),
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
        if self.variant == "step_out" and self.stepout_t is None and 0 < d_nose and C.ttc(d_nose, speed) <= self.step_ttc:
            walker.apply_control(carla.WalkerControl(carla.Vector3D(self.left_dir[0], self.left_dir[1], 0.0), WALK_SPEED_MPS))
            self.stepout_t = t_sim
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
                "stepout": int(self.stepout_t is not None), "stepout_t": self.stepout_t if self.stepout_t is not None else ""}

    def _drive(self):
        if not self.warn:
            super()._drive()
        else:                       # velocity is set in _step; keep the wheels straight and the pedals off
            import carla
            self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=self._steer()))

    def _apply(self, action, tick):
        self.warn = action == "WARN"

    # -- what the arms get (pole camera pixels)
    def _lane_polygon(self):
        W = self.W
        corners = [(-LANE_BEFORE_M, -0.5 * W), (-LANE_BEFORE_M, -1.5 * W), (LANE_AFTER_M, -1.5 * W), (LANE_AFTER_M, -0.5 * W)]
        pts = [project_cam(self.pole, (self.O[0] + self.f[0] * a + self.r[0] * b, self.O[1] + self.f[1] * a + self.r[1] * b, self.ground))
               for a, b in corners]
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
        built.update(pilot="A2", oracle=self.oracle, scene={"lane": self._lane_polygon(), "edge_dist_m": self.edge_dist_m})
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
    out = {"collision": bool(last["collision"]), "min_dist_m": last["min_dist"], "stepped_out": step is not None,
           "first_warn_t": first_warn, "warn_after_stepout_s": (first_warn - step) if (first_warn is not None and step is not None) else None,
           "warn_lead_s": (enter - first_warn) if (first_warn is not None and enter is not None) else None,
           "warn_decisions": len(warns), "ego_final_speed": last["ego_speed"]}
    if last["variant"] == "wait":
        out["false_warn"] = bool(warns)
    return out


C.export(globals(), A2)
