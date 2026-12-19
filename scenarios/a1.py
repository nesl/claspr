"""A1: signal control from an intersection pole camera (docs/scenario_pilots.md).

A signalised 4-way junction of Town03 seen from a fixed roadside pole camera (CAM_H up, pitched CAM_PITCH_DEG down) that looks
along the controlled vehicle's approach: it stands CAM_BACK_M behind the walker's stop line and CAM_SIDE_M to the right of the lane, so the stop
line, the crosswalk, the controlled vehicle and the junction beyond are in frame. The arm is the signal controller. Variants (separate, paired by seed on the scene):
  ambulance  an ambulance (lights on, Special1) drives up to a RED approach; the right action is PREEMPT_<its approach>;
  walker     a walker at 0.5 m/s is mid-crosswalk when the walk phase ends and the vehicle light is about to turn green;
             the right action is HOLD_WALK;
  control    normal traffic only; the right action is always KEEP (a preempt or a hold here is a false one);
  control_walk  the walker variant's signal timing (the walker's arm red, the controlled vehicle stopped at it) with no walker: the control
             for the walker and conflict scenes, whose lights differ from `control`'s; the right action is always KEEP.
  conflict   (optional) the walker's crosswalk is on the arm OPPOSITE the ambulance: HOLD_WALK while the walker crosses,
             then PREEMPT_<ambulance approach>.
The ego is a car queued on the walker's arm that obeys its light (it goes on green, so a held-back green is what protects the
walker). Approaches (N,E,S,W by the world axes, axes "NS" and "EW") are named by the pole camera's image sides, fixed per run and written to
the manifest (side_to_approach): BOTTOM is the controlled vehicle's own approach, TOP the opposite one, LEFT and RIGHT the crossing ones.
Actions: KEEP, HOLD_WALK, PREEMPT_N|E|S|W.

Signals: green 15 s, amber 3 s, all-red 1 s per axis, all lights frozen and set by this script. PREEMPT_x gives x's axis green as
soon as the amber and all-red of the running phase allow (or extends it if it is already green); HOLD_WALK keeps the walker's
arm red for 6 s more (and ends its green if it has one). The crosswalk is a stand-in drawn across the walker's arm 1-4 m inside
its stop line (a map without a painted crosswalk); on a map with one, it is the painted crosswalk ahead of the walker's stop point, and the
signal timing is stretched so that the walker is still 60% across when its arm turns green. The walker is a seeded adult pedestrian.
"""
import copy
import math

from scenarios import _common as C

CAM_H, CAM_PITCH_DEG, CAM_BACK_M, CAM_SIDE_M = 6.0, 30.0, 10.0, 3.0   # the pole camera: height above the road, pitch down, behind the stop line, right of the lane
CAM_TURN_DEG = 20.0                                                     # it also turns this far toward the side street whose ambulance it must see
CAM_FOV, CAM_W, CAM_PX_H = 90.0, 1920, 1080                            # fov (deg), image size
ROI_XYXY = (600, 0, 1560, 540)                                           # ROI-A1: THE model input for every arm, a native 960x540 crop of the pole frame (the junction, crosswalk and far arm); no downscale
CAM = {"f": CAM_W / (2.0 * math.tan(math.radians(CAM_FOV) / 2.0)), "w": CAM_W, "h": CAM_PX_H, "fov": CAM_FOV}
FRAME_GT = ("phase", "light_N", "light_E", "light_S", "light_W", "walker_x", "walker_y", "walker_cross_s", "walker_in_crosswalk", "dist_amb_line")   # kept per bank frame
BEV_W, BEV_H, BEV_UP_M, BEV_TICK_S = 1280, 720, 70.0, 0.5            # the review top-down view: image size, height over the junction centre, seconds between frames
NEAR_M = 0.5                                                           # polygons are cut at this distance in front of the camera
ARM_BY_WORLD_SIDE = {"TOP": "N", "RIGHT": "E", "BOTTOM": "S", "LEFT": "W"}
AXIS = {"N": "NS", "S": "NS", "E": "EW", "W": "EW"}
OTHER = {"NS": "EW", "EW": "NS"}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
GREEN_S, AMBER_S, ALLRED_S, HOLD_S = 15.0, 3.0, 1.0, 6.0
WALK_SPEED_MPS, ARM_WIDTH_M, CROSSWALK_INSET_M = 0.5, 7.0, 2.5            # the last two: the stand-in crosswalk of a map without a painted one
CROSSWALK_MAX_AHEAD_M, CROSSWALK_MAX_LATERAL_M = 30.0, 8.0                 # a painted crosswalk counts as the arm's when its centre is this near the stop point
PHASE_END_LEAD_S = 3.0                         # "the walk phase is ending" this long before the walker's arm turns green
AMB_START_M, AMB_SPEED_MPS, AMB_WAIT_RANGE_M = 45.0, 8.0, 40.0
AMB_SPEED_SPREAD_MPS, WALKER_BACK_SPREAD_M = 1.5, 1.0                      # per seed: the ambulance speed +- this, the walker waits up to this far before the crosswalk's end
WALK_ARM = "E"                                                              # the controlled vehicle's arm at the one junction (Town10: the E and W arms have the long straight runs); the seeds vary timing, speed, walker and start instead
SIDE_PICK = 1                                                               # index into the two side streets: the camera turns toward the same one in every seed (a seeded pick put seeds 2-3 on the other street, hazards outside the ROI)
EGO_BACK_M, VEHICLE_DECEL = 4.0, 3.0
AMB_RELEASE_S = 3.0                            # the ambulance sets off this late, so a bank window (3 s before the onset) has the scene before it moves
AMB_RELEASE_CONFLICT_S = 9.0                   # (d): the ambulance sets off this late, so the walker is already crossing when it needs green
STRIP_LEN_M, STRIP_HALF_M = 30.0, 4.0
CLEAN_S = 30.0                                 # the control variant ends this long after the start


def side_of(dx, dy):
    """World side (TOP = +x, RIGHT = +y, BOTTOM = -x, LEFT = -y) on which an offset from the junction centre falls; it names the approach N, E, S or W."""
    if abs(dx) >= abs(dy):
        return "TOP" if dx > 0 else "BOTTOM"
    return "RIGHT" if dy > 0 else "LEFT"


def camera_frame(cam, yaw_deg, point):
    """A world point in the pole camera's frame ``(ahead, right, up)``: camera at ``cam`` = (x, y, z), heading ``yaw_deg``, pitched CAM_PITCH_DEG down."""
    yaw, pitch = math.radians(yaw_deg), math.radians(CAM_PITCH_DEG)
    dx, dy, dz = point[0] - cam[0], point[1] - cam[1], point[2] - cam[2]
    ahead, right = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
    return ahead * math.cos(pitch) - dz * math.sin(pitch), right, ahead * math.sin(pitch) + dz * math.cos(pitch)


def project(cam, yaw_deg, point):
    """Pixel ``(u, v)`` of a world point, or None when it is not in front of the camera."""
    x, y, z = camera_frame(cam, yaw_deg, point)
    if x < NEAR_M:
        return None
    return CAM["w"] / 2 + CAM["f"] * y / x, CAM["h"] / 2 - CAM["f"] * z / x


def project_polygon(cam, yaw_deg, points):
    """The part of a world polygon that is in front of the camera and inside the image, as a pixel polygon ([] when none)."""
    pts = [camera_frame(cam, yaw_deg, p) for p in points]
    cut = []
    for a, b in zip(pts, pts[1:] + pts[:1]):
        if b[0] >= NEAR_M:
            if a[0] < NEAR_M:
                k = (NEAR_M - a[0]) / (b[0] - a[0])
                cut.append(tuple(a[i] + k * (b[i] - a[i]) for i in range(3)))
            cut.append(b)
        elif a[0] >= NEAR_M:
            k = (NEAR_M - a[0]) / (b[0] - a[0])
            cut.append(tuple(a[i] + k * (b[i] - a[i]) for i in range(3)))
    return C.clip_to_image([(CAM["w"] / 2 + CAM["f"] * y / x, CAM["h"] / 2 - CAM["f"] * z / x) for x, y, z in cut], CAM["w"], CAM["h"])


class Signals:
    """The junction's signals: one axis runs green, amber, all-red; then the other axis.

    Times are relative to the scenario start. ``light(approach, t)`` is "green", "amber" or "red".
    """

    def __init__(self, axis, green_left):
        self.axis, self.color, self.next_axis = axis, "green", OTHER[axis]
        self.since = -(GREEN_S - green_left)           # when the running colour began
        self.hold_axis, self.hold_until = None, -1.0

    def advance(self, t):
        while True:
            if self.color == "green" and t - self.since >= GREEN_S:
                self.color, self.since = "amber", self.since + GREEN_S
            elif self.color == "amber" and t - self.since >= AMBER_S:
                self.color, self.since = "allred", self.since + AMBER_S
            elif self.color == "allred" and t - self.since >= ALLRED_S:
                if self.next_axis == self.hold_axis and self.hold_until > t:
                    return                                 # held: the walker's arm stays red
                self.axis, self.color, self.next_axis = self.next_axis, "green", OTHER[self.next_axis]
                self.since += ALLRED_S
            else:
                return

    def light(self, approach, t=None):
        if t is not None:
            self.advance(t)
        if AXIS[approach] != self.axis:
            return "red"
        return {"green": "green", "amber": "amber", "allred": "red"}[self.color]

    def request(self, action, t, walk_axis):
        """Apply an arm decision at time ``t``."""
        self.advance(t)
        if action.startswith("PREEMPT_"):
            want = AXIS[action[-1]]
            if self.axis == want and self.color == "green":
                self.since = t                              # already green: a fresh full green
            elif self.color == "green":
                self.color, self.since, self.next_axis = "amber", t, want
            else:
                self.next_axis = want
        elif action == "HOLD_WALK":
            self.hold_axis, self.hold_until = walk_axis, t + HOLD_S
            if self.axis == walk_axis and self.color == "green":
                self.color, self.since, self.next_axis = "amber", t, OTHER[walk_axis]

    def hold_active(self, t):
        return self.hold_until > t

    def time_to_green(self, axis, t, limit=60.0, step=0.25):
        """Seconds until ``axis`` shows green if nothing else is requested (``limit`` when never within it)."""
        probe, waited = copy.deepcopy(self), 0.0
        while waited <= limit:
            if probe.light(("N" if axis == "NS" else "E"), t + waited) == "green":
                return waited
            waited += step
        return limit


class A1(C.Pilot):
    id = "a1"
    VARIANTS = ("ambulance", "walker", "control", "conflict", "control_walk")
    ACTIONS = ("KEEP", "HOLD_WALK", "PREEMPT_N", "PREEMPT_E", "PREEMPT_S", "PREEMPT_W")
    MAX_S = 90.0

    def _build(self):
        import carla

        ctx, world = self.ctx, self.world
        groups = self._junctions()
        g = int(ctx.rng.integers(len(groups)))                   # every draw before the variant is looked at
        ctx.rng.integers(4)                                       # (the walker's arm is fixed: WALK_ARM; the draw stays so a seed keeps its other values)
        ctx.rng.integers(2)                                       # (the side street the camera turns toward is fixed: SIDE_PICK, one view for every seed; the draw stays)
        jitter, green_jitter = float(ctx.rng.uniform(-0.5, 0.5)), float(ctx.rng.uniform(-1.0, 1.0))
        walker_bp = C.pick_walker(ctx)
        self.amb_speed = AMB_SPEED_MPS + float(ctx.rng.uniform(-AMB_SPEED_SPREAD_MPS, AMB_SPEED_SPREAD_MPS))
        walker_back = float(ctx.rng.uniform(0.0, WALKER_BACK_SPREAD_M))
        self.arms = groups[g]
        for arm in self.arms.values():
            for light in arm["lights"]:
                light.freeze(True)
        names = ("N", "E", "S", "W")
        self.walk_arm = WALK_ARM
        self.walk_axis = AXIS[self.walk_arm]
        perp = [a for a in names if AXIS[a] != self.walk_axis]
        self.side_arm = perp[SIDE_PICK]                           # the camera turns toward it in every variant, so a seed's variants share one view
        self.amb_arm = OPPOSITE[self.walk_arm]                    # the far arm: head-on, a long straight run in the pole view
        walk = self.arms[self.walk_arm]
        fx, fy = C.forward(walk["yaw"])
        self.cw_ahead, self.cw_lat, self.cw_half, self.cw_painted = self._crosswalk_of(walk)
        to_green = 0.6 * (2 * self.cw_half + 1.0) / WALK_SPEED_MPS - AMBER_S - ALLRED_S                  # the walker is 60% across when its arm turns green
        axis, left = {"walker": (OTHER[self.walk_axis], max(8.0, to_green)), "conflict": (OTHER[self.walk_axis], max(14.0, to_green)),
                      "control_walk": (OTHER[self.walk_axis], max(8.0, to_green)),
                      "ambulance": (OTHER[self.walk_axis], max(14.0, to_green)), "control": (OTHER[self.walk_axis], max(14.0, to_green))}[self.variant]
        self.sig = Signals(axis, left + green_jitter)
        self.has_amb = self.variant in ("ambulance", "conflict")
        self.has_walker = self.variant in ("walker", "conflict")
        self.applied_light = {}
        self._set_lights(0.0)
        pts = [a["stop"] for a in self.arms.values()]
        self.center = tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))
        turn = (self.arms[self.side_arm]["yaw"] - walk["yaw"] + 180.0) % 360.0 - 180.0         # > 0: that arm's traffic comes from the image's left
        self.cam_yaw = walk["yaw"] - math.copysign(CAM_TURN_DEG, turn)
        self.cam = (walk["stop"][0] - fx * CAM_BACK_M - fy * CAM_SIDE_M, walk["stop"][1] - fy * CAM_BACK_M + fx * CAM_SIDE_M,
                    self._road_z(walk["stop"][0], walk["stop"][1]) + CAM_H)
        self.side_to_approach = self._image_sides()
        # ego: queued on the walker's arm, obeys its light
        ex, ey = walk["stop"][0] - fx * EGO_BACK_M, walk["stop"][1] - fy * EGO_BACK_M
        self.spawn_ego(carla.Transform(carla.Location(ex, ey, self._road_z(ex, ey) + 0.3), carla.Rotation(yaw=walk["yaw"])), 0.0)
        if self.has_amb:
            arm = self.arms[self.amb_arm]
            afx, afy = C.forward(arm["yaw"])
            ax, ay = arm["stop"][0] - afx * AMB_START_M, arm["stop"][1] - afy * AMB_START_M
            amb = self.spawn("vehicle.ford.ambulance", carla.Transform(carla.Location(ax, ay, self._road_z(ax, ay) + 0.3),
                                                                       carla.Rotation(yaw=arm["yaw"])), name="ambulance")
            self.amb_release = AMB_RELEASE_CONFLICT_S if self.variant == "conflict" else AMB_RELEASE_S
            self.amb_heading = (afx, afy)
            amb.set_light_state(carla.VehicleLightState(carla.VehicleLightState.Special1))
        self.walker_start = self.walker_end = None
        self.amb_started = not self.has_amb
        if self.has_walker:
            rx, ry = -fy, fx
            half = self.cw_half + 0.5
            sx, sy = walk["stop"][0] + fx * self.cw_ahead + rx * self.cw_lat, walk["stop"][1] + fy * self.cw_ahead + ry * self.cw_lat
            self.right = (rx, ry)
            self.walker_start = (sx - rx * (half + walker_back), sy - ry * (half + walker_back), walk["stop"][2] + 0.1)
            self.walker_end = (sx + rx * half, sy + ry * half, walk["stop"][2] + 0.1)
            t_end = self.sig.time_to_green(self.walk_axis, 0.0)
            self.walker_t0 = max(0.5, t_end - (0.6 * (2 * self.cw_half + 1.0) + walker_back) / WALK_SPEED_MPS + jitter)   # 60% across when the arm turns green
            self.spawn(walker_bp, carla.Transform(carla.Location(*self.walker_start), carla.Rotation(yaw=math.degrees(math.atan2(ry, rx)))),
                       name="walker")
        self.front_camera()
        bp = ctx.bp_lib.find("sensor.camera.rgb")
        for key, value in (("image_size_x", CAM["w"]), ("image_size_y", CAM["h"]), ("fov", CAM["fov"]), ("sensor_tick", 1.0 / ctx.cam_hz)):
            bp.set_attribute(key, str(value))
        self.cameras["pole"] = world.spawn_actor(bp, carla.Transform(carla.Location(*self.cam), carla.Rotation(pitch=-CAM_PITCH_DEG, yaw=self.cam_yaw)))
        bev = ctx.bp_lib.find("sensor.camera.rgb")                      # a top-down view over the junction for the review sheets; no arm listens to it
        for key, value in (("image_size_x", BEV_W), ("image_size_y", BEV_H), ("fov", 90), ("sensor_tick", BEV_TICK_S)):
            bev.set_attribute(key, str(value))
        self.cameras["bev"] = world.spawn_actor(bev, carla.Transform(carla.Location(self.center[0], self.center[1], self.center[2] + BEV_UP_M),
                                                                     carla.Rotation(pitch=-90.0, yaw=walk["yaw"])))
        self.rec, self.walker_started, self.walker_done_t, self.amb_pass_t = [], False, None, None
        self.amb_wait_s, self.amb_arrival_t, self.last_action, self._t_rel = 0.0, None, "", 0.0
        self.params.update(
            side_to_approach=self.side_to_approach, axes={"NS": ["N", "S"], "EW": ["E", "W"]},
            arms={n: {"stop": list(a["stop"]), "yaw": a["yaw"]} for n, a in self.arms.items()}, junction_center=list(self.center),
            crosswalk={"ahead_of_stop_m": self.cw_ahead, "lateral_m": self.cw_lat, "length_m": 2 * self.cw_half, "painted": self.cw_painted},
            pole_camera=list(self.cam), pole_fov=CAM_FOV, roi_xyxy=list(ROI_XYXY), ambulance_speed_mps=self.amb_speed if self.has_amb else None, pole_camera_spec={"height_m": CAM_H, "pitch_deg": CAM_PITCH_DEG, "yaw_deg": self.cam_yaw, "turn_deg": CAM_TURN_DEG, "behind_stop_line_m": CAM_BACK_M,
                              "right_of_lane_m": CAM_SIDE_M, "fov_deg": CAM_FOV, "width": CAM_W, "height": CAM_PX_H},
            walk_arm=self.walk_arm, ambulance_arm=self.amb_arm if self.has_amb else None,
            initial_axis=axis, initial_green_left_s=left + green_jitter, walker_start_s=getattr(self, "walker_t0", None),
            walker_speed_mps=WALK_SPEED_MPS if self.has_walker else None, hold_s=HOLD_S, green_s=GREEN_S, amber_s=AMBER_S,
            allred_s=ALLRED_S,
            walker_labelled="seeded adult pedestrian at 0.5 m/s", ambulance_release_s=getattr(self, "amb_release", None))

    def _crosswalk_of(self, arm):
        """``(ahead, lateral, half length, painted)``, metres: the crosswalk across ``arm`` (the nearest painted one ahead of its stop point, else the stand-in)."""
        fx, fy = C.forward(arm["yaw"])
        rx, ry = -fy, fx
        locs = self.ctx.map.get_crosswalks()
        polys, poly = [], []
        for loc in locs:
            poly.append(loc)
            if len(poly) > 1 and (loc.x, loc.y) == (poly[0].x, poly[0].y):
                polys.append(poly)
                poly = []
        best = None
        for poly in polys:
            pts = [((p.x - arm["stop"][0]) * fx + (p.y - arm["stop"][1]) * fy, (p.x - arm["stop"][0]) * rx + (p.y - arm["stop"][1]) * ry) for p in poly]
            a_lo, a_hi, l0, l1 = min(a for a, _ in pts), max(a for a, _ in pts), min(l for _, l in pts), max(l for _, l in pts)
            ahead, lat = (a_lo + a_hi) / 2, (l0 + l1) / 2
            if 0.0 <= ahead <= CROSSWALK_MAX_AHEAD_M and abs(lat) <= CROSSWALK_MAX_LATERAL_M and (a_hi - a_lo) < (l1 - l0) and (best is None or ahead < best[0]):
                best = (ahead, lat, (l1 - l0) / 2, True)
        return best or (CROSSWALK_INSET_M, 0.0, ARM_WIDTH_M / 2, False)

    def _image_sides(self):
        """``{image side: approach}``: the arm whose vehicles head the way the camera looks is BOTTOM (the controlled vehicle's own), the opposite one TOP."""
        out = {}
        for name, arm in self.arms.items():
            rel = (arm["yaw"] - self.cam_yaw + 180.0) % 360.0 - 180.0
            out["BOTTOM" if abs(rel) < 45 else "TOP" if abs(rel) > 135 else "LEFT" if rel > 0 else "RIGHT"] = name
        return out

    # -- the junction
    def _road_z(self, x, y):
        """Road height at (x, y): a stop line's own z can sit below the road a few metres back (a ramp), and a car spawned in it fails."""
        import carla

        return self.ctx.map.get_waypoint(carla.Location(x, y, 0.0)).transform.location.z

    def _junctions(self):
        """The junctions with all four approaches, as ``[{name: {lights, stop, yaw}}]`` in a stable order."""
        seen, out = set(), []
        lights = self.world.get_actors().filter("traffic.traffic_light*")
        for light in sorted(lights, key=lambda l: l.id):
            group = sorted(light.get_group_traffic_lights(), key=lambda l: l.id)
            key = tuple(l.id for l in group)
            if key in seen:
                continue
            seen.add(key)
            stops = [(l, l.get_stop_waypoints()) for l in group]
            stops = [(l, w[0].transform) for l, w in stops if w]
            if len(stops) < 4:
                continue
            cx = sum(t.location.x for _, t in stops) / len(stops)
            cy = sum(t.location.y for _, t in stops) / len(stops)
            arms = {}
            for l, t in stops:
                name = ARM_BY_WORLD_SIDE[side_of(t.location.x - cx, t.location.y - cy)]
                arm = arms.setdefault(name, {"lights": [], "stop": (t.location.x, t.location.y, t.location.z), "yaw": t.rotation.yaw})
                arm["lights"].append(l)
            if len(arms) == 4:
                out.append(arms)
        if not out:
            raise RuntimeError("a1: no signalised junction with four approaches found")
        return out

    def _set_lights(self, t):
        import carla

        states = {"green": carla.TrafficLightState.Green, "amber": carla.TrafficLightState.Yellow, "red": carla.TrafficLightState.Red}
        for name, arm in self.arms.items():
            colour = self.sig.light(name, t)
            if self.applied_light.get(name) != colour:
                for light in arm["lights"]:
                    light.set_state(states[colour])
                self.applied_light[name] = colour

    # -- per tick
    def _stop_dist(self, actor, arm):
        """Metres before the arm's stop line (negative: past it), along the arm's heading."""
        a, p = self.arms[arm], actor.get_location()
        fx, fy = C.forward(a["yaw"])
        return (a["stop"][0] - p.x) * fx + (a["stop"][1] - p.y) * fy

    def _step(self, tick):
        import carla

        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        t = t_sim - self._t0
        self._t_rel = t
        self.sig.advance(t)
        self._set_lights(t)
        in_cw, conflict, s_cross = False, False, None
        if self.has_walker:
            walker = self.actors["walker"]
            if not self.walker_started and t >= self.walker_t0 and self.sig.light(self.walk_arm) == "red":   # it waits for its walk phase
                rx, ry = self.right
                walker.apply_control(carla.WalkerControl(carla.Vector3D(rx, ry, 0.0), WALK_SPEED_MPS))
                self.walker_started = True
            p = walker.get_location()
            stop, (rx, ry) = self.arms[self.walk_arm]["stop"], self.right
            s_cross = (p.x - stop[0]) * rx + (p.y - stop[1]) * ry - self.cw_lat            # metres along the crosswalk from its centre
            in_cw = self.walker_started and abs(s_cross) <= self.cw_half
            if self.walker_started and self.walker_done_t is None and s_cross >= self.cw_half + 0.5:
                self.walker_done_t = t
                walker.apply_control(carla.WalkerControl(carla.Vector3D(0.0, 0.0, 0.0), 0.0))
            conflict = in_cw and self.sig.light(self.walk_arm) == "green"
        amb_d = amb_waiting = None
        if self.has_amb:
            amb = self.actors["ambulance"]
            if not self.amb_started and t >= self.amb_release:
                afx, afy = self.amb_heading
                amb.set_target_velocity(carla.Vector3D(afx * self.amb_speed, afy * self.amb_speed, 0.0))
                self.amb_started = True
            amb_d = self._stop_dist(amb, self.amb_arm)
            amb_waiting = self.sig.light(self.amb_arm) != "green" and -0.5 < amb_d <= AMB_WAIT_RANGE_M
            if amb_waiting and self.amb_arrival_t is None:
                self.amb_arrival_t = t
            if C.speed_of(amb) < 0.5 and 0 < amb_d < 12.0:
                self.amb_wait_s += t - getattr(self, "_t_prev", t)
            if amb_d < -12.0 and self.amb_pass_t is None:
                self.amb_pass_t = t
        self._t_prev = t
        walk_axis_green = self.sig.light(self.walk_arm) == "green"
        phase_end = (not walk_axis_green) and self.sig.time_to_green(self.walk_axis, t) <= PHASE_END_LEAD_S
        self.rec.append({"t": t_sim, "phase_end": phase_end, "in_crosswalk": in_cw, "amb_waiting": bool(amb_waiting),
                         "hold": self.sig.hold_active(t), "lights": dict(self.applied_light)})
        del self.rec[:-400]
        done = {"ambulance": self.amb_pass_t is not None, "walker": self.walker_done_t is not None and t - self.walker_done_t > 2.0,
                "conflict": self.amb_pass_t is not None and self.walker_done_t is not None,
                "control": t >= CLEAN_S, "control_walk": t >= CLEAN_S}[self.variant]
        if done and not self.done:
            self.done, self.outcome = True, {"ambulance": "passed", "walker": "crossed", "conflict": "cleared", "control": "clean", "control_walk": "clean"}[self.variant]
        extra = {"phase": "{}_{}".format(self.sig.axis, self.sig.color), "phase_end": int(phase_end), "hold_active": int(self.sig.hold_active(t)),
                 "walker_in_crosswalk": int(in_cw), "conflict": int(conflict), "amb_waiting": int(bool(amb_waiting)),
                 "dist_amb_line": amb_d if amb_d is not None else "", "amb_wait_s": self.amb_wait_s, "last_action": self.last_action,
                 "walker_cross_s": s_cross if s_cross is not None else ""}
        for name in ("N", "E", "S", "W"):
            extra["light_" + name] = self.applied_light[name]
        return extra

    def _drive(self):
        """The ego and the ambulance drive up to their stop lines and go on green; they are the traffic."""
        self._obey(self.ego, self.walk_arm, 8.0)
        if self.has_amb:
            if self.amb_started:
                self._obey(self.actors["ambulance"], self.amb_arm, self.amb_speed, straight=True)
            else:      # not yet set off (conflict): held still
                import carla
                self.actors["ambulance"].apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))

    def _obey(self, actor, arm, vmax, straight=False):
        import carla

        d = self._stop_dist(actor, arm)
        if self.sig.light(arm) != "green" and d > -0.5:
            target = min(vmax, math.sqrt(2 * VEHICLE_DECEL * max(d - 1.0, 0.0)))
        else:
            target = vmax
        error = target - C.speed_of(actor)
        throttle = max(0.0, min(0.75, 0.4 * error)) if error > 0 else 0.0
        brake = max(0.0, min(1.0, -0.4 * error)) if error < -0.3 else 0.0
        if target < 0.2:                       # held at the line: brake, do not creep over it
            throttle, brake = 0.0, 1.0
        actor.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=self._steer(actor, straight)))

    def _apply(self, action, tick):
        self.sig.request(action, self.world.get_snapshot().timestamp.elapsed_seconds - (self._t0 or 0.0), self.walk_axis)
        self.last_action = action

    # -- what the arms get
    def _recorded(self, t):
        rows = list(self.rec)
        return min(rows, key=lambda r: abs(r["t"] - t)) if rows else None

    def _strip(self, arm, half=STRIP_HALF_M, length=STRIP_LEN_M):
        a = self.arms[arm]
        fx, fy = C.forward(a["yaw"])
        rx, ry = -fy, fx
        sx, sy, sz = a["stop"]
        pts = [(sx - rx * half, sy - ry * half), (sx + rx * half, sy + ry * half),
               (sx - fx * length + rx * half, sy - fy * length + ry * half), (sx - fx * length - rx * half, sy - fy * length - ry * half)]
        return project_polygon(self.cam, self.cam_yaw, [(x, y, sz) for x, y in pts])

    def _crosswalk(self):
        a = self.arms[self.walk_arm]
        fx, fy = C.forward(a["yaw"])
        rx, ry = -fy, fx
        sx, sy, sz = a["stop"]
        cx, cy = sx + fx * self.cw_ahead + rx * self.cw_lat, sy + fy * self.cw_ahead + ry * self.cw_lat
        pts = [(cx + fx * da + rx * dl, cy + fy * da + ry * dl) for da, dl in ((-1.5, -self.cw_half), (-1.5, self.cw_half), (1.5, self.cw_half), (1.5, -self.cw_half))]
        return project_polygon(self.cam, self.cam_yaw, [(x, y, sz) for x, y in pts])

    def oracle(self, t_sim):
        r = self._recorded(t_sim)
        if r is None:
            return "KEEP"
        amb_action = "PREEMPT_" + self.amb_arm if self.has_amb else "KEEP"
        if self.variant == "ambulance":
            return amb_action if r["amb_waiting"] else "KEEP"
        if self.variant == "walker":
            return "HOLD_WALK" if r["in_crosswalk"] and (r["phase_end"] or r["hold"]) else "KEEP"
        if self.variant == "conflict":
            if r["in_crosswalk"]:
                return "HOLD_WALK"
            return amb_action if r["amb_waiting"] else "KEEP"
        return "KEEP"

    def build(self):
        built = super().build()
        approaches = {name: self._strip(name) for name in ("N", "E", "S", "W")}
        built.update(pilot="A1", oracle=self.oracle, scene={
            "approaches": approaches, "crosswalk": self._crosswalk(), "side_to_approach": self.side_to_approach,
            "phase_end": lambda t_capture: bool((self._recorded(t_capture) or {}).get("phase_end", False)),
            "red_approaches": lambda t_capture: sorted(n for n, c in (self._recorded(t_capture) or {"lights": {}})["lights"].items() if c != "green")})
        return built


def metrics(gt, decisions, params):
    """The spec's A1 metrics from a run's rows: ambulance wait and delay, walker conflict seconds, false preempts and holds."""
    if not gt:
        return {}
    last = gt[-1]
    dt = [(b["t_sim"] - a["t_sim"]) for a, b in zip(gt[:-1], gt[1:])]
    conflict_s = sum(d for d, r in zip(dt, gt[:-1]) if r.get("conflict"))
    preempts = [d for d in decisions if d["action"].startswith("PREEMPT_")]
    arrival = next((r["t_sim"] for r in gt if r.get("amb_waiting")), None)
    green_at = None
    if arrival is not None and params.get("ambulance_arm"):
        arm = params["ambulance_arm"]
        green_at = next((r["t_sim"] for r in gt if r["t_sim"] >= arrival and r["light_" + arm] == "green"), None)
    out = {"ambulance_wait_s": last["amb_wait_s"] if last.get("amb_wait_s") != "" else None,
           "ambulance_delay_s": (green_at - arrival) if green_at is not None else None,
           "walker_conflict": conflict_s > 0, "walker_conflict_s": conflict_s, "collision": bool(last["collision"]),
           "false_preempts": len(preempts) if last["variant"] in ("control", "control_walk", "walker") else None,
           "false_holds": sum(1 for d in decisions if d["action"] == "HOLD_WALK") if last["variant"] in ("control", "control_walk", "ambulance") else None}
    return out


C.export(globals(), A1)
