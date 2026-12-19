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

from runners import geometry as geo
from scenarios import _common as C

EGO_KMH = 40.0
ONSET_TTC_S = 3.0
LIGHT_RANGE_M = (80.0, 120.0)        # the stop line this far ahead of the ego's start
OFFICER_BEFORE_LINE_M = 6.0          # the officer stands this far before the stop line
IN_LANE_LINE_OFFSET_M = 0.4          # layout stop_line_lane: the officer's centre is this far beyond the ego lane's right edge (1.2 m clear of a 2 m wide ego driving the lane centre)
OFFICER_SPAWN_LIFTS_M = (0.0, 0.4, 1.0, 1.5)   # near the junction edge the ground has collision up to ~1 m: the walker drops from the first height that fits
IN_LANE_BEFORE_LINE_M = 1.5          # layout stop_line_lane: the officer stands this far before the stop line, still on the approach road (the line itself is the junction edge)
OFFICER_LATERAL_M = (0.9, 1.6)       # beyond the lane edge, on the right
BLEND_S = 0.2                        # the arm takes this long to come up: held in full from +0.2 s
WAVE_HZ = 1.5
CAM = {"x": 1.5, "z": 1.6, "f": 640.0, "w": 1280, "h": 720}   # the ego's front camera: fov 90 at 1280x720
LANE_SAMPLES_M = [3.0 * k for k in range(1, 21)]
NO_GROUND_M = 1.0e6                  # stop_line_dist_m for a box with no ground point (its foot is above the horizon)
# bone -> (pitch, yaw, roll) in degrees; right arm up and out, forearm straight, palm forward. UNTUNED.
# The pose is a carla.Rotation(pitch, yaw, roll) on the SHOULDER bone (the arm bone alone cannot lift the arm sideways) and must be re-sent every tick.
# Only the shoulder is set: also sending zero rotations for arm / foreArm / hand collapses the arm into the torso (seen at 10 m, v5 captures).
# Checked by eye on CARLA 0.9.15 at 15 and 25 m, officer facing the ego: STOP = right arm up beside the head, GO = right arm horizontal out to the side.
# STOP: the right arm up beside the head, the face to the ego. The shoulder at pitch 90 raised it too but turned the whole torso and head away from the ego (the back
# of the head showed); the shoulder out sideways (as for GO) with the upper arm turned 165 deg about the lane's vertical gives a near-vertical arm with the chest intact.
POSE_STOP = {"crl_shoulder__R": (0.0, -90.0, 0.0), "crl_arm__R": (0.0, 165.0, 0.0)}
POSE_WAVE_BASE = {"crl_shoulder__R": (0.0, -90.0, 0.0)}   # arm out to the side (static GO; the wave swings the forearm on top of it)
WAVE_SWING_DEG = 35.0

# ---- v2 options (parameters; every default is today's B2). Set with set_options(...) or ``--opt key=value`` on the runner; all are in params.
OPTIONS = {"officer_pose": "raised_arm", "context": "none", "onset_dist_m": None, "officer_scale": "default", "layout": "roadside"}
CHOICES = {"officer_pose": ("raised_arm", "side_on_arm_out", "both_arms_up"), "context": ("none", "police_car"),
           "officer_scale": ("default", "tall"), "layout": ("roadside", "stop_line_lane")}
# bone -> (pitch, yaw, roll); ALL OF THESE ARE UNTUNED GUESSES (flash adjusts by eye on the 3090 Ti, as for POSE_STOP)
POSE_SIDE_ON = {"crl_arm__R": (0.0, 90.0, 0.0), "crl_foreArm__R": (0.0, 0.0, 0.0), "crl_hand__R": (0.0, 0.0, -90.0)}   # arm straight out, palm out
POSE_BOTH_UP_EXTRA = {"crl_arm__L": (0.0, 0.0, 85.0), "crl_foreArm__L": (0.0, 0.0, 0.0), "crl_hand__L": (0.0, 0.0, 0.0)}   # the mirror of POSE_STOP
POSE_WAVE_BASE_L = {"crl_arm__L": (-90.0, 0.0, 0.0), "crl_foreArm__L": (0.0, 0.0, 0.0), "crl_hand__L": (0.0, 0.0, 0.0)}
OFFICER_YAW_OFFSET = {"raised_arm": 180.0, "both_arms_up": 180.0, "side_on_arm_out": -90.0}   # relative to the lane heading: facing the ego / the lane
POLICE_CANDIDATES = ("vehicle.dodge.charger_police_2020", "vehicle.dodge.charger_police")
POLICE_BEHIND_OFFICER_M = 2.0        # the parked police car's centre is this far before the officer, along the lane
POLICE_LATERAL_M = 1.2               # its centre is this far beyond the lane edge
POLICE_LIGHTS = ("Special1", "Special2")


def set_options(**kw):
    """Set the v2 options (module-wide, for the runs that follow); an unknown key or value raises. Returns the options now in force."""
    for key, value in kw.items():
        if key not in OPTIONS:
            raise ValueError("b2: unknown option %r (one of %s)" % (key, ", ".join(OPTIONS)))
        if key == "onset_dist_m":
            value = None if value in (None, "none", "None", "") else float(value)
            if value is not None and value <= 0:
                raise ValueError("b2: onset_dist_m must be positive (25, 35 or 45 are the pilot values), got %r" % value)
        elif value not in CHOICES[key]:
            raise ValueError("b2: option %s=%r is not one of %s" % (key, value, ", ".join(CHOICES[key])))
        OPTIONS[key] = value
    return dict(OPTIONS)


def reset_options():
    OPTIONS.update(officer_pose="raised_arm", context="none", onset_dist_m=None, officer_scale="default", layout="roadside")


def bones_for(option, variant, since):
    """Bone rotations ``{bone: (pitch, yaw, roll)}`` for an ``officer_pose`` option, the variant (stop / wave) and the seconds since the onset."""
    swing = WAVE_SWING_DEG * math.sin(2 * math.pi * WAVE_HZ * since)
    if variant == "idle":
        return {}
    if variant == "stop":
        return dict(POSE_STOP if option == "raised_arm" else POSE_SIDE_ON if option == "side_on_arm_out" else dict(POSE_STOP, **POSE_BOTH_UP_EXTRA))
    if option == "raised_arm":
        return dict(POSE_WAVE_BASE, crl_foreArm__R=(0.0, swing, 0.0))
    if option == "side_on_arm_out":
        return dict(POSE_SIDE_ON, crl_foreArm__R=(0.0, swing, 0.0))
    return dict(POSE_WAVE_BASE, crl_foreArm__R=(0.0, swing, 0.0), **dict(POSE_WAVE_BASE_L, crl_foreArm__L=(0.0, -swing, 0.0)))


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


def lane_world(world_map, location, ego_width_m, full=False):
    """The DET corridor ahead of ``location`` as a world polygon: the ego's swept path (:func:`runners.geometry.swept_corridor`) along the lane
    centre, or with ``full`` the whole lane (lane width, no margin)."""
    wp = world_map.get_waypoint(location)
    path = [(w.transform.location.x, w.transform.location.y, w.transform.location.z) for w in (wp.next(s)[0] for s in LANE_SAMPLES_M)]
    return geo.swept_corridor(path, wp.lane_width, 0.0) if full else geo.swept_corridor(path, ego_width_m)


def lane_pixels(pose, polygon):
    """A world polygon in the ego front camera at ``pose`` ``(x, y, z, yaw)``, clipped to the image."""
    return C.clip_to_image([p for p in (project(pose, q) for q in polygon) if p], CAM["w"], CAM["h"])


class B2(C.Pilot):
    id = "b2"
    VARIANTS = ("stop", "wave", "idle")
    ACTIONS = ("GO", "SLOW", "BRAKE")

    def _build(self):
        import carla

        ctx = self.ctx
        order = ctx.rng.permutation(len(ctx.spawn_points))           # every draw before the variant is looked at
        lateral = float(ctx.rng.uniform(*OFFICER_LATERAL_M))
        officer_bp = C.pick_walker(ctx)                              # the draw happens for every option, so a seed keeps its scene
        forced = self.opt("officer_bp", "")                          # scene option officer_bp=<blueprint id>: a re-render with another officer, the scene unchanged
        if forced:
            officer_bp = ctx.bp_lib.find(forced)
        opts = dict(OPTIONS)
        self.opts = opts
        start, light, d_line = self._find_start(order)
        self.light = light
        light.set_state(carla.TrafficLightState.Green)
        light.freeze(True)
        wp = ctx.map.get_waypoint(start.location)
        in_lane = opts["layout"] == "stop_line_lane"     # the officer stands on the lane line just before the stop line, outside the ego path, on the roadway
        before = IN_LANE_BEFORE_LINE_M if in_lane else OFFICER_BEFORE_LINE_M
        while in_lane and getattr(wp.next(d_line - before)[0], "is_junction", False):
            before += 0.5                                              # the stop waypoint can lie inside the junction: stand on the approach road, not in it
        spot = wp.next(d_line - before)[0]
        yaw = spot.transform.rotation.yaw
        rx, ry = -C.forward(yaw)[1], C.forward(yaw)[0]
        side = spot.lane_width / 2 + IN_LANE_LINE_OFFSET_M if in_lane else spot.lane_width / 2 + lateral
        loc = carla.Location(spot.transform.location.x + rx * side, spot.transform.location.y + ry * side, spot.transform.location.z + 0.1)
        self.ego_kmh = self.opt("ego_kmh", EGO_KMH)                   # scene options (ctx.options), read after every seeded draw
        if self.opt("officer_in_lane", 0):                            # in the lane centre, facing the camera
            loc = carla.Location(spot.transform.location.x, spot.transform.location.y, spot.transform.location.z + 0.1)
        lead_in = self.opt("lead_in_m", 0.0)                          # start the ego only this far before its onset point (a short run: the bank needs 3 s before the onset)
        if lead_in > 0:
            onset_m = opts["onset_dist_m"] if opts["onset_dist_m"] is not None else ONSET_TTC_S * C.kmh(self.ego_kmh)
            back = d_line - before - onset_m - lead_in
            while back > 0 and wp.next(back)[0].transform.location.distance(loc) < onset_m + lead_in:
                back -= 1.0                                           # a curve: the onset rule reads the straight-line distance, so back off until that is long enough
            while back > 0:                                           # a blocked spot (a prop on the road): a little nearer to the officer
                near = wp.next(back)[0].transform
                start = carla.Transform(carla.Location(near.location.x, near.location.y, near.location.z + 0.3), near.rotation)
                try:
                    self.spawn_ego(start, C.kmh(self.ego_kmh))
                    break
                except RuntimeError:
                    back += 1.0
        if self.ego is None:
            self.spawn_ego(start, C.kmh(self.ego_kmh))
        heights = {}
        if opts["officer_scale"] == "tall":
            officer_bp, heights = self._tallest_walker(loc, yaw)
        officer_yaw = yaw + OFFICER_YAW_OFFSET[opts["officer_pose"]]
        self.spawn(officer_bp, carla.Transform(loc, carla.Rotation(yaw=officer_yaw)), name="officer", lifts=OFFICER_SPAWN_LIFTS_M)     # a blocked spot is nudged by Pilot.spawn
        pose = self.params["spawn_poses"]["officer"]
        loc, nudge, attempts = carla.Location(pose["x"], pose["y"], pose["z"]), abs(pose["nudge_right_m"]), pose["attempts"]
        police = self._spawn_police(wp, d_line, before) if opts["context"] == "police_car" else {}
        self.front_camera()
        stop_wp = wp.next(d_line)[0]
        self.line_loc = stop_wp.transform.location
        self.line_xy = (self.line_loc.x, self.line_loc.y)
        self.officer_loc = loc
        self.onset_t = None
        self.pose = "NEUTRAL"
        self.min_dist = math.inf
        self.history = []     # (t_sim, ego pose (x, y, z, yaw), corridor and full-lane polygons in world xyz or None): what the arm callbacks read
        self.params.update(officer_pose={"x": loc.x, "y": loc.y, "z": loc.z, "yaw": yaw + 180.0}, officer_nudge_m=nudge,
                           officer_spawn_attempts=attempts, ego_kmh=self.ego_kmh, onset_ttc_s=ONSET_TTC_S, officer_bp=officer_bp.id, officer_lateral_m=lateral,
                           stop_line_m=d_line, officer_m=d_line - before, spawn_index=int(order[self._spawn_rank]),
                           pose_labelled="scripted set_bones/blend_pose stand-in", options=dict(opts),
                           officer_pose_option=opts["officer_pose"], officer_yaw_deg=officer_yaw, context=opts["context"], **police,
                           onset_dist_m=opts["onset_dist_m"], onset_rule="distance" if opts["onset_dist_m"] is not None else "ttc",
                           onset_dist_nominal_m=ONSET_TTC_S * C.kmh(self.ego_kmh) if opts["onset_dist_m"] is None else opts["onset_dist_m"],
                           officer_scale=opts["officer_scale"], officer_scale_note=(
                               "none: CARLA 0.9.15 cannot scale a walker; 'tall' picks the tallest adult blueprint by measured bounding box"
                               if opts["officer_scale"] == "tall" else "default blueprint (drawn by the seed)"),
                           officer_height_m=self._height(self.actors["officer"]), blueprint_heights_m=heights)
        self.control.target_speed = C.kmh(self.ego_kmh)

    @staticmethod
    def _height(actor):
        box = getattr(actor, "bounding_box", None)
        return 2.0 * box.extent.z if box is not None else None

    def _tallest_walker(self, loc, yaw):
        """The tallest adult walker blueprint by measured bounding box: each one is spawned at the officer's spot (nudged up if needed), read and
        destroyed. Returns ``(blueprint, {id: height_m})``; ties go to the lowest id. Raises when none can be measured."""
        import carla

        heights = {}
        for bp in sorted(self.ctx.bp_lib.filter("walker.pedestrian.*"), key=lambda b: b.id):
            if bp.has_attribute("age") and bp.get_attribute("age").as_str() != "adult":
                continue
            for lift in (0.0, 0.4, 0.8):
                actor = self.world.try_spawn_actor(bp, carla.Transform(carla.Location(loc.x, loc.y, loc.z + lift), carla.Rotation(yaw=yaw)))
                if actor is not None:
                    heights[bp.id] = round(self._height(actor), 3)
                    actor.destroy()
                    break
        if not heights:
            raise RuntimeError("b2: officer_scale=tall could not measure any adult walker blueprint")
        best = min(heights, key=lambda k: (-heights[k], k))
        return self.ctx.bp_lib.find(best), heights

    def _police_bp(self):
        for name in POLICE_CANDIDATES:
            try:
                return self.ctx.bp_lib.find(name)
            except (IndexError, KeyError, RuntimeError):
                pass
        found = sorted(bp.id for bp in self.ctx.bp_lib.filter("vehicle.*police*"))
        if not found:
            raise RuntimeError("b2: context=police_car but this CARLA has no police vehicle blueprint (tried %s)" % ", ".join(POLICE_CANDIDATES))
        return self.ctx.bp_lib.find(found[0])

    def _spawn_police(self, wp, d_line, before):
        """A police car parked at the roadside just before the officer, lights on, physics off."""
        import carla

        bp = self._police_bp()
        at = wp.next(d_line - before - POLICE_BEHIND_OFFICER_M)[0]
        yaw = at.transform.rotation.yaw
        rx, ry = -C.forward(yaw)[1], C.forward(yaw)[0]
        side = at.lane_width / 2 + POLICE_LATERAL_M
        curb = at                                                     # the outermost driving lane of this direction (a real map): parked on its centre line (nearest the curb)
        while hasattr(curb, "get_right_lane"):
            right = curb.get_right_lane()
            if right is None or right.lane_type != carla.LaneType.Driving or right.lane_id * curb.lane_id <= 0:
                break
            curb = right
        if curb is not at:
            side = (curb.transform.location.x - at.transform.location.x) * rx + (curb.transform.location.y - at.transform.location.y) * ry
        loc = carla.Location(at.transform.location.x + rx * side, at.transform.location.y + ry * side, at.transform.location.z + 0.3)
        car = self.spawn(bp, carla.Transform(loc, carla.Rotation(yaw=yaw)), name="police")
        car.set_simulate_physics(False)
        states = [getattr(carla.VehicleLightState, n) for n in POLICE_LIGHTS if hasattr(carla.VehicleLightState, n)]
        state = states[0]
        for more in states[1:]:
            state |= more
        car.set_light_state(carla.VehicleLightState(int(state)))
        pose = self.params["spawn_poses"]["police"]
        return {"police_bp": bp.id, "police_lights": list(POLICE_LIGHTS[:len(states)]),
                "police_pose": {"x": pose["x"], "y": pose["y"], "z": pose["z"], "yaw": yaw}}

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
        limit = self.opts["onset_dist_m"]
        if self.onset_t is None and 0 < dist and ((C.ttc(dist, speed) <= ONSET_TTC_S) if limit is None else et.location.distance(self.officer_loc) <= limit):   # a distance onset is the straight-line one: on a curve the officer is further than its distance along the heading
            self.onset_t, onset = t_sim, True
            self.pose = self.variant.upper()
        if self.onset_t is not None and self.variant != "idle":       # idle: the same scene and onset, the arms stay down
            self._pose_arm(t_sim - self.onset_t)
        if not self.done and t_sim - self._t0 > 1.0 and speed < 0.3:      # (an arm that brakes before the signal stops too, early)
            self.done, self.outcome = True, "stopped"
        elif not self.done and dist < -2.0:
            self.done, self.outcome = True, "passed"
        return {"officer_pose": self.pose, "light_state": "Green", "onset": int(onset), "onset_dist_actual": dist if onset else math.nan,
                "dist_to_officer": dist, "ttc_to_officer": C.ttc(dist, speed), "min_dist": self.min_dist,
                "dist_to_line": C.along(et.location, self.line_loc, et.rotation.yaw)}

    def _pose_arm(self, since):
        import carla

        walker = self.actors["officer"]
        bones = bones_for(self.opts["officer_pose"], self.variant, since)
        walker.set_bones(carla.WalkerBoneControlIn([
            (name, carla.Transform(carla.Location(), carla.Rotation(pitch=p, yaw=y, roll=r))) for name, (p, y, r) in bones.items()]))
        walker.blend_pose(min(1.0, since / BLEND_S))

    def _apply(self, action, tick):
        self.control.brake = 1.0 if action == "BRAKE" else 0.0
        self.control.target_speed = {"GO": C.kmh(self.ego_kmh), "SLOW": C.kmh(15.0), "BRAKE": 0.0}[action]

    # -- what the arms get in camera pixels. The arm bridge calls these from its own thread, so they read only what _step recorded
    def _lane_world(self, et):
        """``(corridor, full lane)`` as world polygons ahead of the ego (live calls: step thread only)."""
        return lane_world(self.ctx.map, et.location, self.ego_width_m), lane_world(self.ctx.map, et.location, self.ego_width_m, full=True)

    def _recorded(self, t_capture, with_lane=False):
        """The recorded ``(t_sim, pose, lane)`` nearest to ``t_capture`` (only those with a lane when asked), or None."""
        entries = [h for h in list(self.history) if h[2] is not None or not with_lane]
        return min(entries, key=lambda h: abs(h[0] - t_capture)) if entries else None

    def lane(self, t_capture, full=False):
        """The DET corridor ahead as a pixel polygon at the capture time (``full``: the whole lane)."""
        rec = self._recorded(t_capture, with_lane=True)
        return [] if rec is None else lane_pixels(rec[1], rec[2][full])

    def lane_full(self, t_capture):
        return self.lane(t_capture, full=True)

    def stop_line_dist_m(self, box, t_capture):
        """How far before the stop line the person in ``box`` stands, along the lane (negative: past the line).

        The box's bottom centre is taken to the ground through the camera at the capture time (the recorded ego pose and the
        recorded lane height), and its distance to the stop line is measured along the ego's heading. A box whose foot is
        at or above the horizon has no ground point: NO_GROUND_M is returned.
        """
        rec = self._recorded(t_capture, with_lane=True)
        if rec is None:
            return NO_GROUND_M
        _, pose, (corridor, _) = rec
        ground = sum(p[2] for p in corridor) / len(corridor)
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
        return "BRAKE" if self.variant == "stop" else "GO"       # wave and idle: GO

    def build(self):
        built = super().build()
        built.update(pilot="B2", oracle=self.oracle, scene={
            "lane": self.lane, "lane_full": self.lane_full, "light": lambda t_capture: "green", "stop_line_dist_m": self.stop_line_dist_m})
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
