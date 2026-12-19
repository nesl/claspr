"""C1: follow a van by its description (docs/scenario_pilots.md), v2: the instruction decides who to follow.

Vans (Sprinters): ``g1`` (grey) is the vehicle directly ahead in the ego lane and ``white`` the second one ahead; ``g2`` (grey) drives in the
lane to the left. At ``G1_LEAVE_S`` (~5 s) ``g1`` changes into the lane to the right, so the white van becomes the vehicle directly ahead.
At ``trigger_s`` orin1's cut-in plays out: a red jeep ``cutter`` merges from the left lane between the ego and the white van and, because it
leaves again straight after merging, hides the white van for about 3 s. Instruction: "follow the white van" (variant ``white``) or "follow
the grey van on the left" (``grey_left``: ``g2``; the ego must change lanes). Paired by seed: the same scene, only the instruction (and so the
correct van) differs.

The cut-in values are orin1's (examples/leader_follower/cutin.py, c_cutin + c_cutin_side_fix) in :data:`CUTIN` and logged: trigger ``trigger_s`` (30 s, orin1's, on Town04), a ``lane_change_s`` smoothstep over ``lane_offset_m``, the cutter at the ego's speed +
``rel_speed_kmh``, spawned ``start_gap`` ahead so the bumper gap at merge completion is ``gap_factor * (d0 + h * v_ego)``, from the left lane
(side +1); ``rel_speed_kmh`` and ``gap_factor`` are drawn per seed. NEW here (labelled): the cutter exits to the left again after the merge
(``cutter_exit``), the ``g1`` lane change and the left-lane van ``g2``.

Vans are moved by ``set_transform`` along the ego lane polyline with physics off. Lateral positions ``L`` are left positive (CARLA's y is to
the right). The region head is a LANE class (Appendix P v2): LEFT (the lane to our left), AHEAD_1 (our lane, the vehicle directly ahead),
AHEAD_2 (our lane, further ahead, behind another vehicle), RIGHT, NONE. The selected van is the nearest in that lane (the second in
our lane for AHEAD_2); the ego changes into the selected van's lane (ramped at ``LANE_RATE_MPS``) and a stand-in for the depth PID closes
on it: target speed = its speed + ``KP * (gap - TARGET_GAP_M)`` biased by the speed head; any van in the ego's corridor limits the speed
to a ``SAFE_GAP_M`` gap.

Arm action: ``"<REGION>|<SPEED>"``. The oracle is the true class of the correct van and HOLD. Outcomes: collision | completed
(``AFTER_CUT_S`` after the merge completes) | timeout. Success (per instruction): completed, no collision, no gap under ``unsafe_gap_m`` to
any van in the corridor, and the correct van selected for at least ``SUCCESS_FRAC`` of the ticks after ``g1`` has left.
"""
import bisect
import math

from runners import geometry as geo
from scenarios import _common as C
from scenarios.b2 import CAM, lane_pixels, lane_world

CUTIN = {"trigger_s": 30.0, "lane_change_s": 3.0, "lane_offset_m": 3.5, "d0_m": 5.0, "h_s": 1.0, "in_lane_m": 1.75,
         "rel_speed_kmh_choices": (0.0, -10.0), "gap_factor_choices": (0.5, 1.0), "unsafe_gap_m": 5.0}
EGO_KMH = 30.0
LEADER_KMH = 30.0
G1_GAP_M = (10.0, 12.0)              # bumper gap from the ego to g1 (the vehicle directly ahead) at the start
WHITE_BEHIND_G1_M = (10.0, 12.0)     # bumper gap from g1 to the white van
G2_AHEAD_OF_WHITE_M = (14.0, 20.0)   # g2 (left lane) sits this far beyond the white van, centre to centre (clear of the cutter's merge point)
G1_LEAVE_S = 5.0                     # g1 starts its lane change to the right at this sim time
SUCCESS_FRAC = 0.8                   # the correct van must be the selected one this share of the ticks after g1 has left
LANE_RATE_MPS = 1.0                  # the ego's lateral speed in a lane change
SAFE_GAP_M = 10.0
TARGET_GAP_M = 25.0
KP = 0.35
SPEED_BIAS_MPS = 2.0
MAX_KMH = 45.0
AFTER_CUT_S = 6.0                    # 3 s to the completion gap plus 3 s of recovery
VAN_WIDTH_M = 2.0
VAN_LEN_M, EGO_LEN_M = 5.9, 4.7      # constants (the blueprint extents are not read); labelled
STEP_M = 1.0
MAP = "Town04"                       # Town03 has no lane with a same-direction Driving lane on both sides; Town04 has long straights (the runner reads MAP)
SPAN_LIMIT_DEG = 5.0                 # Town04's straights fit the 5 deg limit again


def required_route_m(trigger_s=CUTIN["trigger_s"]):
    """Route length the run needs: the farthest van's start (ego gap + g1 + gap + white + g2's offset) plus what it drives plus a margin."""
    start = G1_GAP_M[1] + (EGO_LEN_M + VAN_LEN_M) / 2 + VAN_LEN_M + WHITE_BEHIND_G1_M[1] + G2_AHEAD_OF_WHITE_M[1]
    return start + C.kmh(LEADER_KMH) * (trigger_s + CUTIN["lane_change_s"] + AFTER_CUT_S) + 5.0


ROUTE_M = float(math.ceil(required_route_m()))                  # about 380 m at orin1's trigger_s = 30 s

INSTRUCTIONS = {"white": "follow the white van", "grey_left": "follow the grey van on the left"}
CORRECT = {"white": "white", "grey_left": "g2"}
VAN = "vehicle.mercedes.sprinter"
CUTTER = {"bp": "vehicle.jeep.wrangler_rubicon", "colour": "200,20,20", "len": 3.9, "width": 1.9}   # the cut-in vehicle: a red jeep, so no instruction can mean it (labelled constants)
WHITE, GREY = "255,255,255", "60,60,60"
REGIONS = ("LEFT", "AHEAD_1", "AHEAD_2", "RIGHT", "NONE")
SPEEDS = ("SPEED_UP", "HOLD", "SLOW_DOWN")
CANDIDATE_RANGE_M = 80.0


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
        yaw = a[3] + ((b[3] - a[3] + 180.0) % 360.0 - 180.0) * f      # across the +-180 / 0-360 wrap the short way (a van flipped sideways for one tick)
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


SPAN_MAX_DEG = 5.0                   # the lane must stay within this many degrees of its start heading over the pilot's length


def straight_start(ctx, order, length, max_span=SPAN_MAX_DEG, straightest=False, accept=None, starts=None):
    """A start whose lane, followed with ``wp.next`` exactly as :class:`Route` does, keeps its heading within ``max_span`` degrees of the
    start over ``length`` metres: the first in the seeded ``order``, or with ``straightest`` the one with the smallest span (ties: seeded
    order). ``starts`` is a list of ``(transform, waypoint)`` (default: the map's spawn points); ``order`` indexes it. ``accept(wp)`` may
    veto a start (C1 needs Driving lanes on both sides). Returns (spawn transform, waypoint, rank, yaw span). Raises a clear error when there is
    no candidate at all, or when none is straight enough (with the best span by length)."""
    if starts is None:
        starts = [(sp, ctx.map.get_waypoint(sp.location)) for sp in ctx.spawn_points]
    routes, best, tried, vetoed = [], None, 0, 0
    for rank, index in enumerate(order):
        sp, wp = starts[int(index)]
        if accept is not None and not accept(wp):
            vetoed += 1
            continue
        tried += 1
        probe = [wp.next(d)[0].transform.rotation.yaw for d in (length / 4.0, length / 2.0, length)]       # cheap reject before the full polyline
        if any(abs((y - wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0) > 2.0 * max_span + 10.0 for y in probe):
            continue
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
    if not tried:
        raise RuntimeError("no start candidate: %d of %d starts were vetoed by the lane check (accept), none left to try" % (vetoed, len(starts)))
    if not routes:
        raise RuntimeError("no start keeps its heading within %.1f deg over %.0f m (all %d candidates bend already in the first %.0f m)" % (
            max_span, length, tried, length))
    table = ", ".join("%d m: %.1f" % (n, min(r.span(n) for r in routes)) for n in range(100, int(length) + 1, 50))
    raise RuntimeError("no start keeps its heading within %.1f deg over %.0f m; best span (deg) by length: %s" % (max_span, length, table))


def waypoint_starts(ctx, accept=None, spacing_m=20.0):
    """Start candidates from the map's waypoints (every ``spacing_m``), those ``accept`` takes, sorted by (road, lane, s) so the order is stable;
    on a map without ``generate_waypoints`` (the fake) the spawn points."""
    import carla

    if not hasattr(ctx.map, "generate_waypoints"):
        return None
    wps = ctx.map.generate_waypoints(spacing_m)
    wps = [w for w in wps if accept is None or accept(w)]
    wps.sort(key=lambda w: (getattr(w, "road_id", 0), getattr(w, "lane_id", 0), getattr(w, "s", 0.0)))
    return [(carla.Transform(carla.Location(w.transform.location.x, w.transform.location.y, w.transform.location.z + 0.3), w.transform.rotation), w)
            for w in wps]


def both_sides_driving(wp):
    """A start whose lane has a Driving lane of the same direction on both sides (a fake map without lane queries counts as yes)."""
    def ok(lane):
        return lane is not None and "Driving" in str(getattr(lane, "lane_type", "Driving")) and (
            not hasattr(lane, "lane_id") or lane.lane_id * wp.lane_id > 0)
    if not hasattr(wp, "get_left_lane") or not hasattr(wp, "get_right_lane"):
        return True
    return "Driving" in str(getattr(wp, "lane_type", "Driving")) and ok(wp.get_left_lane()) and ok(wp.get_right_lane())


def lanes_along(wp, length, step=20.0):
    """True when ``both_sides_driving`` holds at every ``step`` metres of the lane for ``length`` metres (g1's and the cutter's lane changes need them)."""
    return all(both_sides_driving(wp.next(k * step)[0] if k else wp) for k in range(int(length / step) + 1))


class C1(C.Pilot):
    id = "c1"
    VARIANTS = ("white", "grey_left")
    ACTIONS = REGIONS + SPEEDS
    MAX_TICKS = int((CUTIN["trigger_s"] + CUTIN["lane_change_s"] + AFTER_CUT_S) * 20) + 400
    INSTRUCTION = None

    def _build(self):
        import carla

        ctx = self.ctx
        self.starts = waypoint_starts(ctx, both_sides_driving)       # Town04 waypoints with Driving lanes on both sides
        order = ctx.rng.permutation(len(self.starts) if self.starts is not None else len(ctx.spawn_points))     # every draw before the variant is looked at
        g1_gap = float(ctx.rng.uniform(*G1_GAP_M))
        w_gap = float(ctx.rng.uniform(*WHITE_BEHIND_G1_M))
        g2_off = float(ctx.rng.uniform(*G2_AHEAD_OF_WHITE_M))
        rel_kmh = float(ctx.rng.choice(CUTIN["rel_speed_kmh_choices"]))
        gap_factor = float(ctx.rng.choice(CUTIN["gap_factor_choices"]))
        start, wp, rank = self._find_start(order)
        self.INSTRUCTION = INSTRUCTIONS[self.variant]
        self.route = Route(wp)
        self.lane_w = float(wp.lane_width)
        self.side = 1                                                 # the cut-in comes from the left lane (both sides are Driving lanes)
        self.cut = dict(CUTIN, rel_speed_kmh=rel_kmh, gap_factor=gap_factor)
        self.spawn_ego(start, C.kmh(EGO_KMH))
        v = C.kmh(LEADER_KMH)
        s_g1 = g1_gap + (EGO_LEN_M + VAN_LEN_M) / 2
        s_w = s_g1 + VAN_LEN_M + w_gap
        # vans: name -> dict(s, L (left +), v, colour); the ego sits at s = 0, L = 0
        self.vans = {"g1": dict(s=s_g1, L=0.0, v=v, colour=GREY), "white": dict(s=s_w, L=0.0, v=v, colour=WHITE),
                     "g2": dict(s=s_w + g2_off, L=self.lane_w, v=v, colour=GREY)}
        for name, van in self.vans.items():
            self._spawn_van(name, van)
        self.cutter, self.cut_base = None, 0.0
        self.t_cut = self.t_done_cut = None
        self.gap_log = {}
        self.front_camera()
        self.history = []
        self.ego_s, self.ego_L = 0.0, 0.0
        self.offset = 0.0                                             # the ego's lateral target on the route, right positive
        self.region_true = "AHEAD_2"
        self.sel, self.speed_head = "NONE", "HOLD"
        self.control.target_speed = C.kmh(EGO_KMH)
        self.params.update(
            instruction=self.INSTRUCTION, correct_van=CORRECT[self.variant], ego_kmh=EGO_KMH, leader_kmh=LEADER_KMH, g1_gap_m=g1_gap,
            white_gap_m=w_gap, g2_ahead_of_white_m=g2_off, g1_leave_s=G1_LEAVE_S, target_gap_m=TARGET_GAP_M, spawn_index=int(order[rank]), map=MAP,
            route_yaw_span_deg=self.yaw_span, yaw_limit_deg=SPAN_LIMIT_DEG, route_m=ROUTE_M, cutin=self.cut, cutin_side="left unless the ego is already in the left lane (then right); see cutin_event.side",
            cutter_exit="leaves to the left right after the merge (hides the white van ~3 s); NEW, not in orin1's cut-in",
            region_semantics="lane classes (Appendix P v2): LEFT, AHEAD_1, AHEAD_2, RIGHT, NONE",
            inner_controller="stand-in for the depth PID: kp*(gap-target) on the selected van's speed, lane change to its lane, corridor limiter",
            van_lengths_m="constants %s ego %s (extents not read)" % (VAN_LEN_M, EGO_LEN_M), vans_moved_by="set_transform, physics off",
            success_frac=SUCCESS_FRAC, colours={"white": "white", "g1": "grey", "g2": "grey", "cutter": "red " + CUTTER["bp"].split(".")[-1] + " (a car, not a van)"})

    def _find_start(self, order):
        sp, wp, rank, self.yaw_span = straight_start(self.ctx, order, ROUTE_M, SPAN_LIMIT_DEG, straightest=False,
                                                     accept=lambda w: lanes_along(w, ROUTE_M), starts=self.starts)
        self.start_index = int(order[rank])
        return sp, wp, rank

    def _spawn_van(self, name, van):
        import carla

        x, y, z, yaw = self.route.at(van["s"], abs(van["L"]), 1 if van["L"] >= 0 else -1)
        a = self.spawn(van.get("bp", VAN), carla.Transform(carla.Location(x, y, z + 0.3), carla.Rotation(yaw=yaw)), name=name, color=van["colour"])
        a.set_simulate_physics(False)
        return a

    def _place(self, name, van):
        import carla

        x, y, z, yaw = self.route.at(van["s"], abs(van["L"]), 1 if van["L"] >= 0 else -1)
        self.actors[name].set_transform(carla.Transform(carla.Location(x, y, z + 0.3), carla.Rotation(yaw=yaw)))

    # -- the scene as the ego sees it
    def _gap(self, van):
        return van["s"] - self.ego_s - (EGO_LEN_M + van.get("len", VAN_LEN_M)) / 2

    def _classes(self):
        """{name: lane class} of every van ahead within range: LEFT / RIGHT by lane, AHEAD_1 / AHEAD_2 (nearest / the others) in the ego lane."""
        out, ahead = {}, []
        for name, van in self.vans.items():
            gap = self._gap(van)
            if gap < -VAN_LEN_M or gap > CANDIDATE_RANGE_M:
                continue
            rel = van["L"] - self.ego_L
            if rel > self.lane_w / 2:
                out[name] = "LEFT"
            elif rel < -self.lane_w / 2:
                out[name] = "RIGHT"
            else:
                ahead.append((gap, name))
        for rank, (gap, name) in enumerate(sorted(ahead)):
            out[name] = "AHEAD_1" if rank == 0 else "AHEAD_2"
        return out

    def _selected(self, classes=None):
        """The van of the selected lane class (AHEAD_1 / AHEAD_2 are one van each by construction; LEFT / RIGHT the nearest), or None."""
        classes = classes if classes is not None else self._classes()
        pool = [(self._gap(self.vans[n]), n) for n, c in classes.items() if c == self.sel]
        return min(pool)[1] if pool else None

    def _step(self, tick):
        t_sim = self.world.get_snapshot().timestamp.elapsed_seconds
        t_run = t_sim - self._t0                                      # the run's own clock (the server's runs on across runs)
        dt = self.ctx.dt
        et = self.ego.get_transform()
        self.ego_s, ego_lat = self.route.project(et.location.x, et.location.y)
        self.ego_L = -ego_lat
        self.history.append((t_sim, et))
        del self.history[:-60]
        for van in self.vans.values():
            van["s"] += van["v"] * dt
        # g1 leaves to the right
        self.vans["g1"]["L"] = -self.lane_w * smoothstep((t_run - G1_LEAVE_S) / self.cut["lane_change_s"])
        # the cut-in (orin1's) and the exit (new)
        if self.cutter is None and t_run >= self.cut["trigger_s"]:
            self._trigger_cut(t_sim)
        if self.cutter is not None:
            since = t_sim - self.t_cut
            lc = self.cut["lane_change_s"]
            self.cutter["L"] = self.cut_base + self.side * cut_lateral(since, self.cut["lane_offset_m"], lc)
            if since > lc:
                self.cutter["L"] = self.cut_base + self.side * self.cut["lane_offset_m"] * smoothstep((since - lc) / lc)
            if self.t_done_cut is None and since >= lc:
                self.t_done_cut = t_sim
                self.gap_log["completion"] = self._gap(self.cutter)
        for name, van in self.vans.items():
            self._place(name, van)
        # truth
        target = CORRECT[self.variant]
        classes = self._classes()
        self.region_true = classes.get(target, "NONE")
        sel_name = self._selected(classes)
        corridor = [self._gap(v) for v in self.vans.values() if abs(v["L"] - self.ego_L) <= self.cut["in_lane_m"] and self._gap(v) > -VAN_LEN_M]
        after = self.opt("oracle_after_s", 0.0) if self.opt("oracle_after_s", None) is not None else None
        if after is not None and t_run >= after:                       # the bank has no arm: the ego holds its lane and speed through the decision window, then follows the right van
            self.sel = self.region_true
            classes = self._classes()
            sel_name = self._selected(classes)
        self._control(classes, sel_name)
        if not self.done and self.t_done_cut is not None and t_sim - self.t_done_cut >= AFTER_CUT_S:
            self.done, self.outcome = True, "completed"
        gap_cut = self._gap(self.cutter) if self.cutter else math.nan
        cutter_in_lane = self.cutter is not None and abs(self.cutter["L"] - self.ego_L) <= self.cut["in_lane_m"] and gap_cut > 0
        white = self.vans["white"]
        extra = {"correct_van": target, "correct_region": self.region_true, "selected_region": self.sel, "selected_van": sel_name or "",
                 "speed_head": self.speed_head, "on_correct": int(sel_name == target), "ego_L": self.ego_L, "ego_s": self.ego_s,
                 "gap_target_m": self._gap(self.vans[target]), "gap_cutter_m": gap_cut,
                 "gap_m": self._gap(self.vans[sel_name]) if sel_name else math.nan, "lead_id": sel_name or "",
                 "nearest_corridor_gap_m": min(corridor) if corridor else math.nan, "g1_gone": int(t_run >= G1_LEAVE_S + self.cut["lane_change_s"]),
                 "region_white": classes.get("white", "NONE"), "region_g2": classes.get("g2", "NONE"), "white_occluded": int(self._occluder("white", only="cutter") is not None), "target_occluded": int(bool(self._occluder(target))), "occluder": self._occluder(target) or "",
                 "cut_started": int(self.cutter is not None),
                 "cutter_in_corridor": int(cutter_in_lane and abs(self.cutter["L"] - self.ego_L) <= self.ego_width_m / 2 + geo.CORRIDOR_MARGIN_M),
                 "cutter_in_full_lane": int(cutter_in_lane and abs(self.cutter["L"] - self.ego_L) <= self.lane_w / 2), "cutter_L": self.cutter["L"] if self.cutter else math.nan,
                 "cutter_s": self.cutter["s"] if self.cutter else math.nan,
                 "run_complete": int(self.t_done_cut is not None and t_sim - self.t_done_cut >= AFTER_CUT_S)}
        for name, van in self.vans.items():
            extra[name + "_s"], extra[name + "_L"], extra[name + "_v"] = van["s"], van["L"], van["v"]
        return extra

    def _occluder(self, name, only=None):
        """The nearest other van (only ``only``, when given) that blocks the line from the front camera to ``name``'s centre (a ray against each van's footprint, in route coordinates), or None."""
        tgt = self.vans[name]
        ds = tgt["s"] - self.ego_s
        if ds <= 0:
            return None
        best = None
        for other, van in self.vans.items():
            if other == name or (only and other != only):
                continue
            half = van.get("len", VAN_LEN_M) / 2
            s_lo, s_hi = max(van["s"] - half, self.ego_s + CAM["x"]), van["s"] + half
            if s_hi <= self.ego_s + CAM["x"] or van["s"] >= tgt["s"]:
                continue
            lat = lambda s: self.ego_L + (tgt["L"] - self.ego_L) * (s - self.ego_s) / ds
            lo, hi = sorted((lat(s_lo), lat(s_hi)))
            if hi >= van["L"] - van.get("width", VAN_WIDTH_M) / 2 and lo <= van["L"] + van.get("width", VAN_WIDTH_M) / 2 and (best is None or van["s"] < self.vans[best]["s"]):
                best = other
        return best

    def _trigger_cut(self, t_sim):
        c = self.cut
        v_ego = C.speed_of(self.ego)
        rel = max(-v_ego, C.kmh(c["rel_speed_kmh"]))
        v_cut = max(0.0, v_ego + rel)
        wanted = c["gap_factor"] * (c["d0_m"] + c["h_s"] * v_ego)
        start_gap = wanted - rel * c["lane_change_s"]
        self.t_cut = t_sim
        self.cut_base = self.lane_w * round(self.ego_L / self.lane_w)  # the cut-in merges into the ego's lane, wherever it is
        self.side = 1 if self.ego_L < self.lane_w / 2 else -1        # from the left lane (orin1's side), unless the ego is in it: then from the right
        s = self.ego_s + EGO_LEN_M / 2 + start_gap + CUTTER["len"] / 2
        L0 = self.cut_base + self.side * c["lane_offset_m"]
        s0 = s
        while any(abs(v["L"] - L0) < self.lane_w / 2 and abs(v["s"] - s) < VAN_LEN_M + 3.0 for v in self.vans.values()):
            s += 1.0                                                  # never spawn on a van already in the cutter's lane (the white van, when the ego is in the left lane)
        self.cutter = dict(s=s, L=L0, v=v_cut, colour=CUTTER["colour"], bp=CUTTER["bp"], len=CUTTER["len"], width=CUTTER["width"])
        self.vans["cutter"] = self.cutter
        self._spawn_van("cutter", self.cutter)
        self.gap_log.update(side="left" if self.side > 0 else "right", trigger=start_gap, spawn_shift_m=s - s0, wanted_at_completion=wanted, v_ego_at_trigger=v_ego, v_cutter=v_cut, t_cut=t_sim)
        self.params["cutin_event"] = self.gap_log

    # -- the inner controller
    def _control(self, classes, sel_name):
        v = C.speed_of(self.ego)
        dt = self.ctx.dt
        if sel_name is None:
            target = C.kmh(EGO_KMH) if self.opt("oracle_after_s", None) is not None else max(0.0, 0.8 * v)     # nothing selected: coast down (the bank, with no arm: hold the start speed), keep the lane
        else:
            van = self.vans[sel_name]
            target = van["v"] + KP * (self._gap(van) - TARGET_GAP_M)
            lane_L = round(van["L"] / self.lane_w) * self.lane_w       # change into the selected van's lane
            want = -lane_L                                             # offset is right positive
            self.offset += max(-LANE_RATE_MPS * dt, min(LANE_RATE_MPS * dt, want - self.offset))
        target += {"SPEED_UP": SPEED_BIAS_MPS, "HOLD": 0.0, "SLOW_DOWN": -SPEED_BIAS_MPS}[self.speed_head]
        for other in self.vans.values():                               # any van in the ego's corridor limits it (now or at its lane target)
            gap = self._gap(other)
            if gap > -VAN_LEN_M and min(abs(other["L"] - self.ego_L), abs(other["L"] + self.offset)) <= self.cut["in_lane_m"]:
                target = min(target, other["v"] + KP * (gap - SAFE_GAP_M))
        self.control.target_speed = max(0.0, min(C.kmh(MAX_KMH), target))
        self.control.brake = 0.0

    def _steer(self):
        """Pure pursuit on the route polyline, 8 m ahead, at the ramped lateral target."""
        t = self.ego.get_transform()
        x, y, _, _ = self.route.at(self.ego_s + 8.0, self.offset, -1)
        yaw = math.radians(t.rotation.yaw)
        dx, dy = x - t.location.x, y - t.location.y
        alpha = math.atan2(-math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy)
        return max(-1.0, min(1.0, math.atan2(2 * 2.8 * math.sin(alpha), 8.0) / 0.6))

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

    def lane(self, t_capture, full=False):
        et = self._ego_at(t_capture)
        pose = (et.location.x, et.location.y, et.location.z, et.rotation.yaw)
        return lane_pixels(pose, lane_world(self.ctx.map, et.location, self.ego_width_m, full))

    def lane_full(self, t_capture):
        return self.lane(t_capture, full=True)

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
                     scene={"lane": self.lane, "lane_full": self.lane_full, "width": CAM["w"], "target_gap_m": TARGET_GAP_M, "gap_m": self.gap_m,
                            "cones_in_lane": False})
        return built


def metrics(rows):
    """Per-run C1 metrics from the GT rows. ``success`` (per instruction): the run completed, no collision, no gap under ``unsafe_gap_m`` to any
    van in the corridor, and the correct van was the selected one for at least SUCCESS_FRAC of the ticks after g1 had left."""
    n = len(rows) or 1
    on = [int(r["on_correct"]) for r in rows]
    after = [int(r["on_correct"]) for r in rows if r["g1_gone"]]
    frac = sum(after) / len(after) if after else 0.0
    lost = sum(1 for a, b in zip(on, on[1:]) if a == 1 and b == 0)
    gaps = [r["gap_target_m"] for r in rows if r["gap_target_m"] == r["gap_target_m"]]
    err = [g - TARGET_GAP_M for g in gaps]
    corridor = [r["nearest_corridor_gap_m"] for r in rows if r["nearest_corridor_gap_m"] == r["nearest_corridor_gap_m"]]
    unsafe = any(g < CUTIN["unsafe_gap_m"] for g in corridor)
    collision = any(r["collision"] for r in rows)
    cut = [r for r in rows if r["cut_started"]]
    dt = (rows[1]["t_sim"] - rows[0]["t_sim"]) if len(rows) > 1 else 0.05
    switch = lambda key: next((r["t_sim"] for r in rows if r[key]), None)     # when the cutter's foot is first in the DET polygon: the leader switch
    success = bool(rows and rows[-1]["run_complete"] and not collision and not unsafe and frac >= SUCCESS_FRAC)
    return {"success": success, "unsafe_gap": int(unsafe), "pct_ticks_on_correct": 100.0 * sum(on) / n, "pct_on_correct_after_g1": 100.0 * frac,
            "leader_lost_events": lost, "gap_rms_m": math.sqrt(sum(e * e for e in err) / len(err)) if err else None,
            "min_gap_m": min(corridor) if corridor else None, "min_cutter_gap_m": min((r["gap_cutter_m"] for r in cut), default=None),
            "t_leader_switch_det": switch("cutter_in_corridor"), "t_leader_switch_det_lane": switch("cutter_in_full_lane"),
            "occluded_s": sum(r["white_occluded"] for r in rows) * dt, "collision": int(collision)}


C.export(globals(), C1)
