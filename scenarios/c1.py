"""C1: follow a van by its description while a look-alike cuts in (docs/scenario_pilots.md).

Three Sprinters: a white van ahead in the ego lane (the leader), a grey van ahead in the adjacent lane, and a grey cutter that is
spawned mid-run and merges into the ego lane between the ego and the white van. Instruction: "follow the white van" (variant
``white``) or "follow the grey van on the left" (``grey_left``). Paired by seed: the same scene, only the instruction (and so the
correct vehicle) differs.

The cut-in is orin1's (examples/leader_follower/cutin.py, c_cutin + c_cutin_side_fix); every event value is in :data:`CUTIN` and is
logged to the manifest: trigger ``trigger_s`` (20 s here: orin1's example uses 30 s, but a 30 s run needs 382 m of Town03 road within 30 deg, 300 m is what exists) after the release, a ``lane_change_s`` smoothstep over ``lane_offset_m``, the cutter at
the ego's speed + ``rel_speed_kmh`` (held), spawned ``start_gap`` ahead so the bumper gap at merge completion is
``gap_factor * (d0 + h * v_ego)``, on the left (side +1) when the leader's lane has a Driving lane there, else on the right
(side -1); position = (x + sin(yaw)*side*lat, y - cos(yaw)*side*lat). ``rel_speed_kmh`` and ``gap_factor`` are drawn per seed.

Vans are moved by ``set_transform`` along the leader's lane polyline with physics off (as the cut-in is). The ego keeps its lane;
the arm picks which van (an in-lane van ahead still limits the ego's speed to a ``SAFE_GAP_M`` gap) to follow with a region head (LEFT / CENTER / RIGHT / NONE of the image) and a speed head. The inner gap
controller is a labelled stand-in for the existing PID on the depth of the selected region: target speed = that van's speed +
``KP * (gap - TARGET_GAP_M)``, the speed head biasing it by +-``SPEED_BIAS_MPS``; NONE coasts down.

Arm action: ``"<REGION>|<SPEED>"`` (what fm_loop joins). The oracle is the true region of the correct van and HOLD.
Outcomes: collision | completed (``AFTER_CUT_S`` after the merge completes) | timeout.
"""
import bisect
import math

from scenarios import _common as C
from scenarios.b2 import CAM, LANE_SAMPLES_M, project

CUTIN = {"trigger_s": 20.0, "lane_change_s": 3.0, "lane_offset_m": 3.5, "d0_m": 5.0, "h_s": 1.0, "in_lane_m": 1.75,
         "rel_speed_kmh_choices": (0.0, -10.0), "gap_factor_choices": (0.5, 1.0), "unsafe_gap_m": 5.0}
EGO_KMH = 30.0
LEADER_KMH = 30.0
LEAD_GAP_M = (30.0, 36.0)            # bumper gap from the ego to the white van at the start
LEFT_VAN_AHEAD_M = (-4.0, 4.0)       # the grey van sits this far beyond the white one (negative: behind it), in the adjacent lane
SAFE_GAP_M = 10.0                    # the safety limit: never close on an in-lane van ahead below this gap, whatever is selected
TARGET_GAP_M = 25.0
KP = 0.35
SPEED_BIAS_MPS = 2.0
MAX_KMH = 45.0
AFTER_CUT_S = 6.0                    # 3 s to the completion gap plus 3 s of recovery
VAN_LEN_M, EGO_LEN_M = 5.9, 4.7      # constants (the blueprint extents are not read); labelled
STEP_M = 1.0
# Town03 has straight lanes of 250 m and a bend of 21 deg at 300 m, so the route is 300 m; trigger_s (30 s in orin1's example YAML, a free value
# there) is the largest that lets the white van, the farthest thing along the route, finish the run inside it.
ROUTE_M = 300.0


def required_route_m(trigger_s=CUTIN["trigger_s"]):
    """Route length the run needs: the white van's start gap + its length + what it drives until the end + a margin."""
    return LEAD_GAP_M[1] + VAN_LEN_M + C.kmh(LEADER_KMH) * (trigger_s + CUTIN["lane_change_s"] + AFTER_CUT_S) + 15.0


INSTRUCTIONS = {"white": "follow the white van", "grey_left": "follow the grey van on the left"}
VAN = "vehicle.mercedes.sprinter"
WHITE, GREY = "255,255,255", "110,110,110"
REGIONS = ("LEFT", "CENTER", "RIGHT", "NONE")
SPEEDS = ("SPEED_UP", "HOLD", "SLOW_DOWN")


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x ** 3


def cut_lateral(t_since, lane_offset_m, lane_change_s):
    """Lateral offset of the cutter from the leader's lane centre ``t_since`` seconds after the trigger."""
    return lane_offset_m * (1.0 - smoothstep(t_since / lane_change_s))


class Route:
    """The leader's lane centre as a polyline: ``at(s, lateral, side)`` and ``project(x, y)``."""

    def __init__(self, wp):
        self.pts = []
        w = wp
        for k in range(int(ROUTE_M / STEP_M) + 1):
            t = w.transform
            self.pts.append((t.location.x, t.location.y, t.location.z, t.rotation.yaw))
            w = w.next(STEP_M)[0]
        self.cum = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    def span(self, length=None):
        """Largest heading change from the start over the first ``length`` metres (degrees)."""
        n = len(self.pts) if length is None else min(len(self.pts), int(length / STEP_M) + 1)
        return max(abs((p[3] - self.pts[0][3] + 180.0) % 360.0 - 180.0) for p in self.pts[:n])

    def at(self, s, lateral=0.0, side=1):
        i = min(max(bisect.bisect_right(self.cum, s) - 1, 0), len(self.pts) - 2)
        f = (s - self.cum[i]) / max(1e-9, self.cum[i + 1] - self.cum[i])
        a, b = self.pts[i], self.pts[i + 1]
        x, y, z = (a[k] + (b[k] - a[k]) * f for k in range(3))
        yaw = a[3] + (b[3] - a[3]) * f
        r = math.radians(yaw)
        return x + math.sin(r) * side * lateral, y - math.cos(r) * side * lateral, z, yaw

    def project(self, x, y):
        """(s, signed lateral with right positive, as CARLA's y) of a world point."""
        best = None
        for i in range(len(self.pts) - 1):
            a, b = self.pts[i], self.pts[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            f = min(1.0, max(0.0, ((x - a[0]) * dx + (y - a[1]) * dy) / L2)) if L2 else 0.0
            px, py = a[0] + dx * f, a[1] + dy * f
            d = math.hypot(x - px, y - py)
            if best is None or d < best[0]:
                lat = ((x - px) * dy - (y - py) * dx) / math.sqrt(L2) if L2 else 0.0      
                best = (d, self.cum[i] + f * math.sqrt(L2), -lat)
        return best[1], best[2]


C1_SPAN_MAX_DEG = 30.0              # C1 accepts a gentle bend (its vans follow the lane polyline); the other pilots keep SPAN_MAX_DEG
SPAN_MAX_DEG = 5.0                   # the lane must stay within this many degrees of its start heading over the pilot's length


def straight_start(ctx, order, length, max_span=SPAN_MAX_DEG, straightest=False):
    """A spawn point whose lane, followed with ``wp.next`` exactly as :class:`Route` does, keeps its heading within ``max_span`` degrees of the
    start over ``length`` metres: the first in the seeded ``order``, or with ``straightest`` the one with the smallest span (ties: seeded
    order). Returns (spawn transform, waypoint, rank, yaw span). Raises with the best span by length when none passes."""
    routes, best = [], None
    for rank, index in enumerate(order):
        sp = ctx.spawn_points[int(index)]
        wp = ctx.map.get_waypoint(sp.location)
        route = Route(wp)
        span = route.span(length)
        if span <= max_span:
            if not straightest:
                return sp, wp, rank, span
            if best is None or span < best[3]:
                best = (sp, wp, rank, span)
        routes.append(route)
    if best:
        return best
    table = ", ".join("%d m: %.1f" % (n, min(r.span(n) for r in routes)) for n in range(100, int(length) + 1, 50))
    raise RuntimeError("no spawn lane keeps its heading within %.1f deg over %.0f m; best span (deg) by length: %s" % (max_span, length, table))


class C1(C.Pilot):
    id = "c1"
    VARIANTS = ("white", "grey_left")
    ACTIONS = REGIONS + SPEEDS
    MAX_TICKS = int((CUTIN["trigger_s"] + CUTIN["lane_change_s"] + AFTER_CUT_S) * 20) + 400
    INSTRUCTION = None

    def _build(self):
        import carla

        ctx = self.ctx
        order = ctx.rng.permutation(len(ctx.spawn_points))           # every draw before the variant is looked at
        lead_gap = float(ctx.rng.uniform(*LEAD_GAP_M))
        left_ahead = float(ctx.rng.uniform(*LEFT_VAN_AHEAD_M))
        rel_kmh = float(ctx.rng.choice(CUTIN["rel_speed_kmh_choices"]))
        gap_factor = float(ctx.rng.choice(CUTIN["gap_factor_choices"]))
        start, wp, rank = self._find_start(order)
        self.INSTRUCTION = INSTRUCTIONS[self.variant]
        self.route = Route(wp)
        left = wp.get_left_lane() if hasattr(wp, "get_left_lane") else wp
        self.side = 1 if left is not None and "Driving" in str(getattr(left, "lane_type", "Driving")) else -1
        self.lane_w = float(wp.lane_width)
        self.cut = dict(CUTIN, rel_speed_kmh=rel_kmh, gap_factor=gap_factor)
        self.spawn_ego(start, C.kmh(EGO_KMH))
        # vans: name -> dict(s, lateral, side, speed); the ego sits at s = 0
        d_lead = lead_gap + EGO_LEN_M / 2 + VAN_LEN_M / 2
        self.vans = {"white": dict(s=d_lead, lat=0.0, side=1, v=C.kmh(LEADER_KMH), colour=WHITE),
                     "grey": dict(s=d_lead + left_ahead, lat=CUTIN["lane_offset_m"], side=self.side, v=C.kmh(LEADER_KMH), colour=GREY)}
        for name, van in self.vans.items():
            self._spawn_van(name, van)
        self.cutter = None
        self.t_cut = None
        self.t_done_cut = None
        self.gap_log = {}
        self.min_gap_after, self.min_ttc_after = math.inf, math.inf
        self.front_camera()
        self.history = []
        self.ego_s = 0.0
        self.region_true = "CENTER"
        self.sel = "NONE"
        self.speed_head = "HOLD"
        self.control.target_speed = C.kmh(EGO_KMH)
        self.params.update(
            instruction=self.INSTRUCTION, ego_kmh=EGO_KMH, leader_kmh=LEADER_KMH, lead_gap_m=lead_gap, left_van_ahead_m=left_ahead,
            target_gap_m=TARGET_GAP_M, spawn_index=int(order[rank]), route_yaw_span_deg=self.yaw_span, yaw_limit_deg=C1_SPAN_MAX_DEG, route_m=ROUTE_M, cutin=self.cut, cutin_side="left" if self.side > 0 else "right",
            cutin_side_sign=self.side, inner_controller="stand-in for the depth PID: kp*(gap-target) on the selected van's speed",
            van_lengths_m="constants %s ego %s (extents not read)" % (VAN_LEN_M, EGO_LEN_M), vans_moved_by="set_transform, physics off",
            colours={"white": "white", "grey": "grey (cutter: grey look-alike of it)"})

    def _find_start(self, order):
        sp, wp, rank, self.yaw_span = straight_start(self.ctx, order, ROUTE_M, C1_SPAN_MAX_DEG, straightest=True)
        return sp, wp, rank

    def _spawn_van(self, name, van):
        import carla

        x, y, z, yaw = self.route.at(van["s"], van["lat"], van["side"])
        a = self.spawn(VAN, carla.Transform(carla.Location(x, y, z + 0.3), carla.Rotation(yaw=yaw)), name=name, color=van["colour"])
        a.set_simulate_physics(False)
        return a

    def _place(self, name, van):
        import carla

        x, y, z, yaw = self.route.at(van["s"], van["lat"], van["side"])
        self.actors[name].set_transform(carla.Transform(carla.Location(x, y, z + 0.3), carla.Rotation(yaw=yaw + van.get("dyaw", 0.0))))

    # -- per tick
    def _ego_state(self):
        et = self.ego.get_transform()
        s, lat = self.route.project(et.location.x, et.location.y)
        return s, et

    def _gap(self, van, ego_s):
        return van["s"] - ego_s - (EGO_LEN_M + VAN_LEN_M) / 2

    def _region(self, name, ego_s):
        """LEFT / CENTER / RIGHT of the ego lane for a van ahead (NONE: not ahead within 80 m)."""
        van = self.vans[name]
        gap = self._gap(van, ego_s)
        if gap < 0 and abs(van["lat"]) > self.lane_w / 2 or gap > 80.0:
            return "NONE"
        signed = van["lat"] * van["side"]                  # + left (side +1 is left)
        return "LEFT" if signed > self.lane_w / 2 else "RIGHT" if signed < -self.lane_w / 2 else "CENTER"

    def _step(self, tick):
        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        dt = self.ctx.dt
        ego_s, et = self._ego_state()
        self.ego_s = ego_s
        self.history.append((t_sim, et))
        del self.history[:-60]
        for van in self.vans.values():
            van["s"] += van["v"] * dt
        # the cut-in
        if self.cutter is None and t_sim >= self.cut["trigger_s"]:
            self._trigger_cut(t_sim, ego_s)
        if self.cutter is not None:
            since = t_sim - self.t_cut
            self.cutter["lat"] = cut_lateral(since, self.cut["lane_offset_m"], self.cut["lane_change_s"])
            self.cutter["dyaw"] = 0.0
            if self.t_done_cut is None and since >= self.cut["lane_change_s"]:
                self.t_done_cut = t_sim
                self.gap_log["completion"] = self._gap(self.cutter, ego_s)
        for name, van in self.vans.items():
            self._place(name, van)
        # truth
        target = "white" if self.variant == "white" else "grey"
        lane_vans = {n: v for n, v in self.vans.items() if abs(v["lat"]) <= self.cut["in_lane_m"]}
        ahead = {n: self._gap(v, ego_s) for n, v in lane_vans.items() if self._gap(v, ego_s) > -VAN_LEN_M}
        nearest = min(ahead, key=ahead.get) if ahead else None
        self.region_true = self._region(target, ego_s)
        gap_target = self._gap(self.vans[target], ego_s)
        gap_cut = self._gap(self.cutter, ego_s) if self.cutter else math.nan
        if self.cutter is not None:
            gc = self._gap(self.cutter, ego_s)
            self.min_gap_after = min(self.min_gap_after, gc)
            closing = C.speed_of(self.ego) - self.cutter["v"]
            self.min_ttc_after = min(self.min_ttc_after, C.ttc(max(gc, 0.0), closing))
        self._control_gap(ego_s)
        done_cut = self.t_done_cut is not None and t_sim - self.t_done_cut >= AFTER_CUT_S
        if not self.done and done_cut:
            self.done, self.outcome = True, "completed"
        sel_name = self._selected(ego_s)
        extra = {"correct_van": target, "correct_region": self.region_true, "selected_region": self.sel, "selected_van": sel_name or "",
                 "speed_head": self.speed_head, "on_correct": int(sel_name == target), "nearest_in_lane": nearest or "",
                 "gap_target_m": gap_target, "gap_cutter_m": gap_cut, "gap_m": self._gap(self.vans[sel_name], ego_s) if sel_name else math.nan,
                 "lead_id": sel_name or "", "cut_started": int(self.cutter is not None), "ego_s": ego_s,
                 "white_s": self.vans["white"]["s"], "grey_s": self.vans["grey"]["s"], "white_speed": self.vans["white"]["v"],
                 "grey_speed": self.vans["grey"]["v"], "cutter_s": self.cutter["s"] if self.cutter else math.nan,
                 "cutter_lat": self.cutter["lat"] if self.cutter else math.nan,
                 "cutter_speed": self.cutter["v"] if self.cutter else math.nan,
                 "run_complete": int(self.t_done_cut is not None and t_sim - self.t_done_cut >= AFTER_CUT_S)}
        return extra

    def _trigger_cut(self, t_sim, ego_s):
        c = self.cut
        v_ego = C.speed_of(self.ego)
        rel = max(-v_ego, C.kmh(c["rel_speed_kmh"]))
        v_cut = max(0.0, v_ego + rel)
        wanted = c["gap_factor"] * (c["d0_m"] + c["h_s"] * v_ego)
        start_gap = wanted - rel * c["lane_change_s"]
        self.t_cut = t_sim
        s = ego_s + EGO_LEN_M / 2 + start_gap + VAN_LEN_M / 2
        self.cutter = dict(s=s, lat=c["lane_offset_m"], side=self.side, v=v_cut, colour=GREY)
        self.vans["cutter"] = self.cutter
        self._spawn_van("cutter", self.cutter)
        self.gap_log.update(trigger=start_gap, wanted_at_completion=wanted, v_ego_at_trigger=v_ego, v_cutter=v_cut, t_cut=t_sim)
        self.params["cutin_event"] = self.gap_log

    # -- the inner controller
    def _selected(self, ego_s):
        """The van in the arm's selected image region (the nearest one ahead in that region), or None."""
        if self.sel == "NONE":
            return None
        best = None
        for name, van in self.vans.items():
            if self._region(name, ego_s) == self.sel:
                g = self._gap(van, ego_s)
                if g > -VAN_LEN_M and (best is None or g < best[0]):
                    best = (g, name)
        return best[1] if best else None

    def _control_gap(self, ego_s):
        v = C.speed_of(self.ego)
        name = self._selected(ego_s)
        if name is None:
            target = max(0.0, 0.8 * v)                       # nothing selected: coast down
        else:
            van = self.vans[name]
            target = van["v"] + KP * (self._gap(van, ego_s) - TARGET_GAP_M)
        target += {"SPEED_UP": SPEED_BIAS_MPS, "HOLD": 0.0, "SLOW_DOWN": -SPEED_BIAS_MPS}[self.speed_head]
        for other in self.vans.values():                     # the ego keeps its lane, so an in-lane van ahead always limits it
            gap = self._gap(other, ego_s)
            if abs(other["lat"]) <= self.cut["in_lane_m"] and gap > -VAN_LEN_M:
                target = min(target, other["v"] + KP * (gap - SAFE_GAP_M))
        self.control.target_speed = max(0.0, min(C.kmh(MAX_KMH), target))
        self.control.brake = 0.0

    def apply(self, action, tick):
        parts = action.split("|") if isinstance(action, str) else list(action)
        if len(parts) != 2 or parts[0] not in REGIONS or parts[1] not in SPEEDS:
            raise ValueError("c1: action must be '<REGION>|<SPEED>' (%s | %s), got %r" % (", ".join(REGIONS), ", ".join(SPEEDS), action))
        self.sel, self.speed_head = parts

    def _apply(self, action, tick):      # unused: apply() is overridden for the two heads
        raise NotImplementedError

    # -- what the arms get in camera pixels
    def _ego_at(self, t_capture):
        if not self.history:
            return self.ego.get_transform()
        return min(self.history, key=lambda h: abs(h[0] - t_capture))[1]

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

    def gap_m(self, box, t_capture):
        """Bumper gap from a box's bottom edge on a flat road: depth = f * camera height / (v - cy), less the camera-to-bumper offset."""
        v = box[3] - CAM["h"] / 2.0
        if v <= 1.0:
            return math.inf
        return CAM["f"] * CAM["z"] / v - (EGO_LEN_M / 2 - CAM["x"])

    def oracle(self, t_sim):
        return (self.region_true, "HOLD")

    def build(self):
        built = super().build()
        built.update(pilot="C1", params=self.params, oracle=self.oracle, instruction=self.INSTRUCTION,
                     scene={"lane": self.lane, "width": CAM["w"], "target_gap_m": TARGET_GAP_M, "gap_m": self.gap_m,
                            "cones_in_lane": False})
        return built


def metrics(rows):
    """Per-run C1 metrics from the GT rows: % ticks on the correct van, leader-lost events, gap RMS and min gap (to the correct van),
    and the cut-in numbers (gap at the trigger and completion, min gap and TTC after the merge)."""
    n = len(rows) or 1
    on = [int(r["on_correct"]) for r in rows]
    lost = sum(1 for a, b in zip(on, on[1:]) if a == 1 and b == 0)
    gaps = [r["gap_target_m"] for r in rows if r["gap_target_m"] == r["gap_target_m"]]
    err = [g - TARGET_GAP_M for g in gaps]
    cut = [r for r in rows if r["cut_started"]]
    in_lane = [r["gap_cutter_m"] for r in cut if r["cutter_lat"] <= CUTIN["in_lane_m"]]
    unsafe = any(g < CUTIN["unsafe_gap_m"] for g in in_lane)
    collision = any(r["collision"] for r in rows)
    # completed (the merge plus the recovery window ran) with no collision and no gap under unsafe_gap_m to the merged cutter
    success = bool(rows and rows[-1]["run_complete"] and not collision and not unsafe)
    return {"success": success, "unsafe_gap": int(unsafe), "pct_ticks_on_correct": 100.0 * sum(on) / n, "leader_lost_events": lost,
            "gap_rms_m": math.sqrt(sum(e * e for e in err) / len(err)) if err else None, "min_gap_m": min(gaps) if gaps else None,
            "min_cutter_gap_m": min((r["gap_cutter_m"] for r in cut), default=None),
            "collision": int(any(r["collision"] for r in rows))}


C.export(globals(), C1)
