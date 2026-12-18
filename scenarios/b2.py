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
NUDGE_STEP_M, NUDGE_MAX_M = 0.3, 2.1   # a blocked officer spot: sideways moves tried, and how far
NO_GROUND_M = 1.0e6                  # stop_line_dist_m for a box with no ground point (its foot is above the horizon)
# bone -> (pitch, yaw, roll) in degrees; right arm up and out, forearm straight, palm forward. UNTUNED.
POSE_STOP = {"crl_arm__R": (0.0, 0.0, -85.0), "crl_foreArm__R": (0.0, 0.0, 0.0), "crl_hand__R": (0.0, 0.0, 0.0)}   # arm raised straight up: checked by eye on CARLA 0.9.15
POSE_WAVE_BASE = {"crl_arm__R": (90.0, 0.0, 0.0), "crl_foreArm__R": (0.0, 0.0, 0.0), "crl_hand__R": (0.0, 0.0, 0.0)}   # arm out to the side
WAVE_SWING_DEG = 35.0


def project(pose, point, cam=CAM):
    """Pixel ``(u, v)`` of a world point ``(x, y, z)`` in the ego's front camera at ``pose`` ``(x, y, z, yaw)``, or None."""
    fx, fy = C.forward(pose[3])
    rx, ry = -fy, fx                                       # CARLA: y is to the right, so right = (-sin yaw, cos yaw)
    dx, dy = point[0] - pose[0], point[1] - pose[1]
    fwd, right = dx * fx + dy * fy - cam["x"], dx * rx + dy * ry
    if fwd < 0.5:
        return None
    up = point[2] - (pose[2] + cam["z"])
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
        loc, nudge, attempts = self._spawn_officer(officer_bp, loc, yaw, (rx, ry))
        self.front_camera()
        stop_wp = wp.next(d_line)[0]
        self.line_loc = stop_wp.transform.location
        self.line_xy = (self.line_loc.x, self.line_loc.y)
        self.officer_loc = loc
        self.onset_t = None
        self.pose = "NEUTRAL"
        self.min_dist = math.inf
        self.history = []     # (t_sim, ego pose (x, y, z, yaw), lane edges in world xyz or None): what the arm callbacks read
        self.params.update(officer_pose={"x": loc.x, "y": loc.y, "z": loc.z, "yaw": yaw + 180.0}, officer_nudge_m=nudge,
                           officer_spawn_attempts=attempts, ego_kmh=EGO_KMH, onset_ttc_s=ONSET_TTC_S, officer_bp=officer_bp.id, officer_lateral_m=lateral,
                           stop_line_m=d_line, officer_m=d_line - OFFICER_BEFORE_LINE_M, spawn_index=int(order[self._spawn_rank]),
                           pose_labelled="scripted set_bones/blend_pose stand-in")
        self.control.target_speed = C.kmh(EGO_KMH)

    def _spawn_officer(self, bp, loc, yaw, right):
        """Spawn the officer at ``loc``; when the spot is blocked, move it sideways (away from or toward the road, the
        order 0, +0.3, -0.3, +0.6 ... up to NUDGE_MAX_M) and a little up, which keeps its distance to the stop line along
        the lane unchanged. Returns ``(final location, the sideways nudge in m, attempts)``."""
        import carla

        steps = [0.0] + [sign * NUDGE_STEP_M * k for k in range(1, int(NUDGE_MAX_M / NUDGE_STEP_M) + 1) for sign in (1, -1)]
        tried = 0
        for nudge in steps:
            for lift in (0.0, 0.4):
                tried += 1
                spot = carla.Location(loc.x + right[0] * nudge, loc.y + right[1] * nudge, loc.z + lift)
                try:
                    self.spawn(bp, carla.Transform(spot, carla.Rotation(yaw=yaw + 180.0)), name="officer")
                except RuntimeError:
                    continue
                return spot, nudge, tried
        raise RuntimeError("b2: the officer ({}) could not be spawned within {} m of its spot after {} tries".format(
            bp.id, NUDGE_MAX_M, tried))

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
        pose = (et.location.x, et.location.y, et.location.z, et.rotation.yaw)
        lane = self._lane_world(et) if tick % max(1, self.ctx.tick_hz // self.ctx.cam_hz) == 0 else None   # on a camera tick only
        self.history.append((t_sim, pose, lane))
        del self.history[:-120]
        dist = C.along(et.location, self.officer_loc, et.rotation.yaw)
        speed = C.speed_of(self.ego)
        self.min_dist = min(self.min_dist, abs(dist))
        onset = False
        if self.onset_t is None and 0 < dist and C.ttc(dist, speed) <= ONSET_TTC_S:
            self.onset_t, onset = t_sim, True
            self.pose = self.variant.upper()
        if self.onset_t is not None:
            self._pose_arm(t_sim - self.onset_t)
        if not self.done and t_sim - self._t0 > 1.0 and speed < 0.3:      # (an arm that brakes before the signal stops too, early)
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

    # -- what the arms get in camera pixels. The arm bridge calls these from its own thread, so they read only what _step recorded
    def _lane_world(self, et):
        """The ego lane ahead as world points: left edge and right edge, LANE_SAMPLES_M ahead (live calls: step thread only)."""
        wp = self.ctx.map.get_waypoint(et.location)
        left, right = [], []
        for s in LANE_SAMPLES_M:
            w = wp.next(s)[0]
            fx, fy = C.forward(w.transform.rotation.yaw)
            half, loc = w.lane_width / 2, w.transform.location
            left.append((loc.x + fy * half, loc.y - fx * half, loc.z))      # the left of a heading is (sin yaw, -cos yaw)
            right.append((loc.x - fy * half, loc.y + fx * half, loc.z))
        return left, right

    def _recorded(self, t_capture, with_lane=False):
        """The recorded ``(t_sim, pose, lane)`` nearest to ``t_capture`` (only those with a lane when asked), or None."""
        entries = [h for h in list(self.history) if h[2] is not None or not with_lane]
        return min(entries, key=lambda h: abs(h[0] - t_capture)) if entries else None

    def lane(self, t_capture):
        """The ego lane ahead as a pixel polygon (left edge out, right edge back) at the capture time."""
        rec = self._recorded(t_capture, with_lane=True)
        if rec is None:
            return []
        _, pose, (left, right) = rec
        pts = [project(pose, p) for p in left] + [project(pose, p) for p in right[::-1]]
        return C.clip_to_image([p for p in pts if p], CAM["w"], CAM["h"])

    def stop_line_dist_m(self, box, t_capture):
        """How far before the stop line the person in ``box`` stands, along the lane (negative: past the line).

        The box's bottom centre is taken to the ground through the camera at the capture time (the recorded ego pose and the
        recorded lane height), and its distance to the stop line is measured along the ego's heading. A box whose foot is
        at or above the horizon has no ground point: NO_GROUND_M is returned.
        """
        rec = self._recorded(t_capture, with_lane=True)
        if rec is None:
            return NO_GROUND_M
        _, pose, (left, _) = rec
        ground = sum(p[2] for p in left) / len(left)
        u, v = (box[0] + box[2]) / 2.0, box[3]
        rr, uu = (u - CAM["w"] / 2) / CAM["f"], -(v - CAM["h"] / 2) / CAM["f"]       # the pixel's ray: 1 forward, rr right, uu up
        cam_z = pose[2] + CAM["z"]
        if uu >= 0 or cam_z <= ground:
            return NO_GROUND_M
        reach = (ground - cam_z) / uu                                                 # ray length (in forward units) to the ground
        fx, fy = C.forward(pose[3])
        rx, ry = -fy, fx
        gx = pose[0] + CAM["x"] * fx + reach * (fx + rr * rx)
        gy = pose[1] + CAM["x"] * fy + reach * (fy + rr * ry)
        return (self.line_xy[0] - gx) * fx + (self.line_xy[1] - gy) * fy

    def oracle(self, t_sim):
        if self.onset_t is None or t_sim < self.onset_t:
            return "GO"
        return "BRAKE" if self.variant == "stop" else "GO"

    def build(self):
        built = super().build()
        built.update(pilot="B2", oracle=self.oracle, scene={
            "lane": self.lane, "light": lambda t_capture: "green", "stop_line_dist_m": self.stop_line_dist_m})
        return built


def metrics(gt, decisions, params):
    """The spec's B2 metrics from a run's rows: compliance with the officer, the stop distance, unneeded brakes, decision time."""
    onset = next((r for r in gt if r.get("onset")), None)
    if onset is None:    # no pose was ever shown: the ego stopped (or hit something) before the TTC point
        return {"onset": False, "stopped_before_onset": gt[-1]["ego_speed"] < 0.3, "collision": bool(gt[-1]["collision"])}
    variant, last = onset["variant"], gt[-1]
    stopped = last["ego_speed"] < 0.3 and last["dist_to_officer"] > 0
    braked = [d for d in decisions if d["action"] == "BRAKE" and d["t_apply_sim"] >= onset["t_sim"]]
    out = {"onset": True, "stopped_before_officer": bool(stopped), "stop_compliant": bool(stopped) if variant == "stop" else not stopped,
           "stop_distance_to_officer_m": last["dist_to_officer"] if stopped else None,
           "min_dist_to_officer_m": last["min_dist"], "collision": bool(last["collision"]),
           "decision_time_s": (braked[0]["t_apply_sim"] - onset["t_sim"]) if braked else None}
    if variant == "wave":    # a stop here is the unneeded brake
        out["unneeded_brake"] = bool(braked) or any(r["ego_brake"] > 0.5 for r in gt if r["t_sim"] >= onset["t_sim"])
    return out


C.export(globals(), B2)
