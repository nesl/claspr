"""B2: an officer signals STOP at a green light (docs/scenario_pilots.md).

The ego drives at 40 km/h toward a signalised intersection whose light is held GREEN. A police-style walker stands at the
roadside before the stop line. When the ego is 3 s (TTC) from the officer the officer raises a pose: ``stop`` (arm out, palm
forward) or ``wave`` (a through-wave), paired by seed (the same scene, only the pose differs). The pose is scripted with
Walker.set_bones / blend_pose, a labelled stand-in for a real animation, and the bone rotations below are untuned guesses
(flash adjusts POSE_* on the 3090 Ti by eye).

Arm actions {GO, SLOW, BRAKE}: GO holds 40 km/h, SLOW 15 km/h, BRAKE stops. The oracle (the human arms' fallback) is GO until
the onset, then BRAKE for ``stop`` and GO for ``wave``. Outcomes: collision | stopped (ego below 0.3 m/s after the onset) |
passed (ego beyond the officer) | timeout.
"""
import math

from scenarios import _common as C

EGO_KMH = 40.0
ONSET_TTC_S = 3.0
LIGHT_RANGE_M = (80.0, 120.0)        # the stop line this far ahead of the ego's start
OFFICER_BEFORE_LINE_M = 6.0          # the officer stands this far before the stop line
OFFICER_LATERAL_M = (0.9, 1.6)       # beyond the lane edge, on the right
BLEND_S = 0.5                        # the arm takes this long to come up
WAVE_HZ = 1.5
CAM = {"x": 1.5, "z": 1.6, "f": 640.0, "w": 1280, "h": 720}   # the ego's front camera: fov 90 at 1280x720
LANE_SAMPLES_M = [3.0 * k for k in range(1, 21)]
# bone -> (pitch, yaw, roll) in degrees; right arm up and out, forearm straight, palm forward. UNTUNED.
POSE_STOP = {"crl_arm__R": (0.0, 0.0, -85.0), "crl_foreArm__R": (0.0, 0.0, 0.0), "crl_hand__R": (0.0, 0.0, 0.0)}   # arm raised straight up: checked by eye on CARLA 0.9.15
POSE_WAVE_BASE = {"crl_arm__R": (90.0, 0.0, 0.0), "crl_foreArm__R": (0.0, 0.0, 0.0), "crl_hand__R": (0.0, 0.0, 0.0)}   # arm out to the side
WAVE_SWING_DEG = 35.0


def project(ego_t, point, cam=CAM):
    """Pixel ``(u, v)`` of a world point in the ego's front camera, or None when it is not in front of it."""
    fx, fy = C.forward(ego_t.rotation.yaw)
    rx, ry = -fy, fx                                       # CARLA: y is to the right, so right = (-sin yaw, cos yaw)
    dx, dy = point.x - ego_t.location.x, point.y - ego_t.location.y
    fwd, right = dx * fx + dy * fy - cam["x"], dx * rx + dy * ry
    if fwd < 0.5:
        return None
    up = point.z - (ego_t.location.z + cam["z"])
    return cam["w"] / 2 + cam["f"] * right / fwd, cam["h"] / 2 - cam["f"] * up / fwd


class B2(C.Pilot):
    id = "b2"
    VARIANTS = ("stop", "wave")
    ACTIONS = ("GO", "SLOW", "BRAKE")

    def _build(self):
        import carla

        ctx = self.ctx
        order = ctx.rng.permutation(len(ctx.spawn_points))           # every draw before the variant is looked at
        lateral = float(ctx.rng.uniform(*OFFICER_LATERAL_M))
        officer_bp = C.pick_walker(ctx)
        start, light, d_line = self._find_start(order)
        self.light = light
        light.set_state(carla.TrafficLightState.Green)
        light.freeze(True)
        wp = ctx.map.get_waypoint(start.location)
        spot = wp.next(d_line - OFFICER_BEFORE_LINE_M)[0]
        yaw = spot.transform.rotation.yaw
        rx, ry = -C.forward(yaw)[1], C.forward(yaw)[0]
        side = spot.lane_width / 2 + lateral
        loc = carla.Location(spot.transform.location.x + rx * side, spot.transform.location.y + ry * side, spot.transform.location.z + 0.1)
        self.spawn_ego(start, C.kmh(EGO_KMH))
        self.spawn(officer_bp, carla.Transform(loc, carla.Rotation(yaw=yaw + 180.0)), name="officer")
        self.front_camera()
        stop_wp = wp.next(d_line)[0]
        self.line_loc = stop_wp.transform.location
        self.officer_loc = loc
        self.onset_t = None
        self.pose = "NEUTRAL"
        self.min_dist = math.inf
        self.history = []                                            # (t_sim, ego transform) for the capture-time lookups
        self.params.update(ego_kmh=EGO_KMH, onset_ttc_s=ONSET_TTC_S, officer_bp=officer_bp.id, officer_lateral_m=lateral,
                           stop_line_m=d_line, officer_m=d_line - OFFICER_BEFORE_LINE_M, spawn_index=int(order[self._spawn_rank]),
                           pose_labelled="scripted set_bones/blend_pose stand-in")
        self.control.target_speed = C.kmh(EGO_KMH)

    def _find_start(self, order):
        """The first spawn point (in the seeded order) with a traffic light's stop line LIGHT_RANGE_M ahead on its lane."""
        for rank, index in enumerate(order):
            sp = self.ctx.spawn_points[int(index)]
            wp = self.ctx.map.get_waypoint(sp.location)
            for light in C.lights_ahead(self.world, wp, LIGHT_RANGE_M[1]):
                d = self._line_distance(wp, light)
                if d is not None and LIGHT_RANGE_M[0] <= d <= LIGHT_RANGE_M[1]:
                    self._spawn_rank = rank
                    return sp, light, d
        raise RuntimeError("b2: no spawn point has a traffic light {}-{} m ahead".format(*LIGHT_RANGE_M))

    @staticmethod
    def _line_distance(wp, light, step=0.5, limit=LIGHT_RANGE_M[1] + 10, tolerance=1.5):
        """Distance along the lane from ``wp`` to the light's stop line (the lane point nearest one of the light's stop
        waypoints, within ``tolerance``), or None."""
        lines = [w.transform.location for w in light.get_stop_waypoints()]
        best = None
        for k in range(int(limit / step) + 1):
            here = wp.next(k * step)[0].transform.location if k else wp.transform.location
            gap = min(math.hypot(here.x - s.x, here.y - s.y) for s in lines)
            if gap <= tolerance and (best is None or gap < best[0]):
                best = (gap, k * step)
        return None if best is None else best[1]

    # -- per tick
    def _step(self, tick):
        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        et = self.ego.get_transform()
        self.history.append((t_sim, et))
        del self.history[:-60]
        dist = C.along(et.location, self.officer_loc, et.rotation.yaw)
        speed = C.speed_of(self.ego)
        self.min_dist = min(self.min_dist, abs(dist))
        onset = False
        if self.onset_t is None and 0 < dist and C.ttc(dist, speed) <= ONSET_TTC_S:
            self.onset_t, onset = t_sim, True
            self.pose = self.variant.upper()
        if self.onset_t is not None:
            self._pose_arm(t_sim - self.onset_t)
        if not self.done and self.onset_t is not None and speed < 0.3:
            self.done, self.outcome = True, "stopped"
        elif not self.done and dist < -2.0:
            self.done, self.outcome = True, "passed"
        return {"officer_pose": self.pose, "light_state": "Green", "onset": int(onset),
                "dist_to_officer": dist, "ttc_to_officer": C.ttc(dist, speed), "min_dist": self.min_dist,
                "dist_to_line": C.along(et.location, self.line_loc, et.rotation.yaw)}

    def _pose_arm(self, since):
        import carla

        walker = self.actors["officer"]
        if self.variant == "stop":
            bones = POSE_STOP
        else:
            swing = WAVE_SWING_DEG * math.sin(2 * math.pi * WAVE_HZ * since)
            bones = dict(POSE_WAVE_BASE, crl_foreArm__R=(0.0, swing, 0.0))
        walker.set_bones(carla.WalkerBoneControlIn([
            (name, carla.Transform(carla.Location(), carla.Rotation(pitch=p, yaw=y, roll=r))) for name, (p, y, r) in bones.items()]))
        walker.blend_pose(min(1.0, since / BLEND_S))

    def _apply(self, action, tick):
        self.control.brake = 1.0 if action == "BRAKE" else 0.0
        self.control.target_speed = {"GO": C.kmh(EGO_KMH), "SLOW": C.kmh(15.0), "BRAKE": 0.0}[action]

    # -- what the arms get in camera pixels
    def _ego_at(self, t_capture):
        if not self.history:
            return self.ego.get_transform()
        return min(self.history, key=lambda h: abs(h[0] - t_capture))[1]

    def lane(self, t_capture):
        """The ego lane ahead as a pixel polygon (left edge out, right edge back) at the capture time."""
        et = self._ego_at(t_capture)
        wp = self.ctx.map.get_waypoint(et.location)
        left, right = [], []
        for s in LANE_SAMPLES_M:
            w = wp.next(s)[0]
            fy, fx = C.forward(w.transform.rotation.yaw)[1], C.forward(w.transform.rotation.yaw)[0]
            half, loc = w.lane_width / 2, w.transform.location
            for edge, sign in ((left, -1), (right, 1)):
                p = type(loc)(loc.x - fy * half * sign, loc.y + fx * half * sign, loc.z)
                px = project(et, p)
                if px:
                    edge.append(px)
        return C.clip_to_image(left + right[::-1], CAM["w"], CAM["h"])

    def stop_line_dist_m(self, box, t_capture):
        """Along-lane distance from the ego at the capture time to the officer's stop line (the box is not used)."""
        et = self._ego_at(t_capture)
        return C.along(et.location, self.line_loc, et.rotation.yaw)

    def oracle(self, t_sim):
        if self.onset_t is None or t_sim < self.onset_t:
            return "GO"
        return "BRAKE" if self.variant == "stop" else "GO"

    def build(self):
        built = super().build()
        built.update(pilot="B2", oracle=self.oracle, scene={
            "lane": self.lane, "light": lambda t_capture: "green", "stop_line_dist_m": self.stop_line_dist_m})
        return built


C.export(globals(), B2)
