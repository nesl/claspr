"""Empirical decision table for the EMERGENCY phase: MEASURED trigger distances per (rung, placement, network, speed) from the SB / SB_long /
Orin screens (never from SD episodes unless asked), a loader, and the arbiter_emp selection rule.

Raw runs: every directory with run_meta.json + summary.json of scenario SB found under the roots given to `scan_runs` (results/SB of the main
checkout and the worktrees, orin_* run dirs). A run's trigger distance is `brake_received_distance_m` (distance to the obstacle when the brake
command reached the ego, i.e. after the trigger rule fired and the answer travelled back), the quantity that decides whether the ego can still
stop; `first_detection_distance_m` (first positive frame) is kept as a second column. Runs that never braked have no trigger distance
(`braked` = 0): they count as a failure to trigger before any X (P(brake before X) counts them as "no").
Cell key = (model, placement, network, obstacle, mph, trigger k). `placement` is the SD placement name: edge_a6000 (tiers edge_a6000 /
cloud_a6000 with network none/wifi/5g), device_orin (tier device_orin_real, the real Orin TRT service; the emulated `device_emul` runs
are NOT used because their latency is not the Orin's).
"""
import csv
import glob
import json
import math
import os
import statistics as st

TIER_TO_PLACEMENT = {"edge_a6000": "edge_a6000", "cloud_a6000": "edge_a6000", "cloud_shared_a6000": "edge_a6000",
                     "device_orin_real": "device_orin", "device_orin": "device_orin"}
MODEL_TO_RUNG = {"yolo11m": "yolo11m", "yolo11x": "yolo11x", "yoloworld": "yoloworld", "yolo11m-orin-trt": "yolo11m", "yolo11m_trt": "yolo11m",
                 "gdino_tiny": "gdino_tiny", "yolo11n": "yolo11n"}
FIELDS = ["run_id", "rung", "placement", "network", "obstacle", "mph", "trigger", "k", "window_s", "rule", "braked", "trigger_dist_m", "first_det_m", "lag_s",
          "collided", "source"]
LAG_GRID_S = [round(0.05 * i, 2) for i in range(2, 21)]      # 0.10 .. 1.00 s
GRID_M = list(range(20, 85, 5))


def scan_runs(roots, include_emulated=False, replay=True):
    """Collect one row per SB run dir (deduplicated by run_id; first root wins)."""
    seen, rows = set(), []
    for root in roots:
        for sm in glob.glob(os.path.join(root, "**", "summary.json"), recursive=True):
            d = os.path.dirname(sm)
            rm = os.path.join(d, "run_meta.json")
            if not os.path.exists(rm):
                continue
            try:
                meta, summ = json.load(open(rm)), json.load(open(sm))
            except (OSError, ValueError):
                continue
            if meta.get("scenario") != "SB" or meta["run_id"] in seen:
                continue
            tier = meta.get("tier", "")
            if tier not in TIER_TO_PLACEMENT or (meta.get("emulated") and not include_emulated):
                continue
            rung = MODEL_TO_RUNG.get(meta.get("model"))
            if rung is None:
                continue
            seen.add(meta["run_id"])
            br, rule = summ.get("brake_received_distance_m"), "logged"
            lag = summ.get("time_first_detection_to_brake_sim_s") if br is not None else None   # first positive frame -> brake received (s)
            if replay and br is not None:
                try:
                    from analysis.trigger_resummary import process_run
                    res = process_run(d, rules=[(2, 0.5)])
                    if res and not res[1][0].get("censored"):
                        br, rule = res[1][0]["brake_rx_m"], "k2w05_replay"      # same frames, common rule (k=2, W=0.5 s)
                        lag = res[1][0]["t_det_to_brake_s"]
                    elif res and res[1][0].get("censored"):
                        br, rule = None, "k2w05_censored"
                except Exception:
                    pass
            rows.append({"run_id": meta["run_id"], "rung": rung, "placement": TIER_TO_PLACEMENT[tier], "network": meta.get("network", "none"),
                         "obstacle": meta.get("obstacle"), "mph": float(meta.get("speed_mph", 0)), "trigger": meta.get("trigger"),
                         "k": 2 if rule.startswith("k2w05") else meta.get("trigger_k"), "window_s": 0.5 if rule.startswith("k2w05") else meta.get("trigger_window_s"),
                         "rule": rule, "braked": int(br is not None),
                         "trigger_dist_m": br, "first_det_m": summ.get("first_detection_distance_m"), "lag_s": lag,
                         "collided": int(bool(summ.get("collided"))), "source": root})
    return rows


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def build_table(rows, obstacle="car", grid=GRID_M):
    """Per cell (rung, placement, network, mph, k): n, braked, mean/p10/p50/p90 of the trigger distance and P(trigger before X m)
    for X in grid (a run counts as success when it braked and the brake was received at distance >= X)."""
    cells = {}
    for r in rows:
        if r["obstacle"] != obstacle or not str(r.get("rule", "")).startswith("k2w05"):
            continue            # only runs replayed under the common rule k=2, W=0.5 s (the logged-rule runs that could not be replayed are listed in the report)
        cells.setdefault((r["rung"], r["placement"], r["network"], r["mph"], r["k"]), []).append(r)
    out = []
    for (rung, pl, net, mph, k), v in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        d = [float(r["trigger_dist_m"]) for r in v if r["trigger_dist_m"] is not None]
        row = {"rung": rung, "placement": pl, "network": net, "obstacle": obstacle, "mph": mph, "k": k, "n": len(v), "n_braked": len(d),
               "mean_m": st.mean(d) if d else None, "sd_m": st.stdev(d) if len(d) > 1 else None,
               "p10_m": _pct(d, 0.1), "p50_m": _pct(d, 0.5), "p90_m": _pct(d, 0.9)}
        for X in grid:
            row["p_before_%d" % X] = sum(1 for x in d if x >= X) / len(v)
        lg = [float(r["lag_s"]) for r in v if r.get("lag_s") is not None]
        row.update({"lag_mean_s": st.mean(lg) if lg else None, "lag_p10_s": _pct(lg, 0.1), "lag_p50_s": _pct(lg, 0.5), "lag_p90_s": _pct(lg, 0.9)})
        for T in LAG_GRID_S:
            row["p_lag_le_%d" % round(T * 100)] = sum(1 for x in lg if x <= T) / len(v)      # no-brake runs count as failures
        out.append(row)
    return out


def write_table(path, table):
    if not table:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(table[0].keys()))
        w.writeheader()
        w.writerows(table)


def load_table(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in list(r.items()):
            if k in ("rung", "placement", "network", "obstacle"):
                continue
            r[k] = None if v in ("", "None") else float(v)
    return rows


class EmpiricalTable:
    """Measured trigger behaviour of (rung, placement) choices at the ego speed, for the EMERGENCY selection of policy `arbiter_emp`.

    Two measured statistics per cell (rung, placement, network, mph; common rule k=2 W=0.5 s, see scan_runs):
      * brake-received distance D (m) and P(D >= X): saturates for every YOLO-class rung at the late-reveal ranges of SD (85 to 100 m at
        40 to 60 mph, far above a 45 to 60 m reveal) so it cannot rank choices there; kept for the report.
      * trigger lag L (s) = first positive frame -> brake received: the time the choice needs once the obstacle is visible; independent
        of the range at which the obstacle first becomes detectable, so it transfers to a late reveal. THE SELECTION STATISTIC.
    Selection (`select`): with the current gap g and speed v, the brake must be received within t_crit = (g - v^2/(2a) - margin) / v
    (a = decel, margin = safety distance); score = shrunk P(L <= t_crit) where no-brake runs count as L = infinity. Highest score wins; ties
    (for example all 1.0 or all 0.0) by lower mean lag. If t_crit <= 0 the stop is already infeasible and the lowest mean lag wins.
    Shrinkage: score = (n*p + m*prior)/(n + m), prior = mean P over all cells of the table at that t_crit and speed, m = shrink_n (3),
    so a 4-run cell cannot beat a 10-run cell on a lucky streak. Minimum-n rule: choices with n_eff < min_n (3) are used only if no choice has
    enough data. Speed: linear interpolation in mph between the two nearest measured speeds of the same (rung, placement, network), flagged
    `extrapolated` outside the measured range (SD cruise 24 m/s = 53.7 mph lies between the 40 and 60 mph cells). Network: exact match, else
    the cell of any network of that (rung, placement) (the Orin runs are local, their network label only labels the uplink emulation).
    No deadline-feasibility gating anywhere.
    """

    def __init__(self, rows, shrink_n=3.0, min_n=3, decel=6.0, margin_m=3.0):
        self.rows, self.shrink_n, self.min_n, self.decel, self.margin = rows, shrink_n, min_n, decel, margin_m
        self._by = {}
        for r in rows:
            self._by.setdefault((r["rung"], r["placement"], r["network"]), []).append(r)
        for v in self._by.values():
            v.sort(key=lambda r: r["mph"])

    def cell(self, rung, placement, network, mph):
        v = self._by.get((rung, placement, network))
        if not v:
            alt = sorted(k for k in self._by if k[0] == rung and k[1] == placement)
            if not alt:
                return None
            v = self._by[alt[0]]
        lo = max((r for r in v if r["mph"] <= mph), key=lambda r: r["mph"], default=None)
        hi = min((r for r in v if r["mph"] >= mph), key=lambda r: r["mph"], default=None)
        extr = lo is None or hi is None
        lo, hi = lo or hi, hi or lo
        w = 0.0 if hi["mph"] == lo["mph"] else (mph - lo["mph"]) / (hi["mph"] - lo["mph"])
        return lo, hi, w, extr

    @staticmethod
    def _interp(r, prefix, x, scale=1.0):
        """Piecewise-linear value of the cumulative columns <prefix><int(x*scale)> at x."""
        xs = sorted(int(k[len(prefix):]) for k in r if k.startswith(prefix))
        xv = x * scale
        if xv <= xs[0]:
            return r["%s%d" % (prefix, xs[0])] if xv >= 0 else 0.0
        if xv >= xs[-1]:
            return r["%s%d" % (prefix, xs[-1])]
        a = max(v for v in xs if v <= xv)
        b = min(v for v in xs if v >= xv)
        fa, fb = r["%s%d" % (prefix, a)], r["%s%d" % (prefix, b)]
        return fa if a == b else fa + (fb - fa) * (xv - a) / (b - a)

    def p_lag_le(self, rung, placement, network, mph, t_s):
        c = self.cell(rung, placement, network, mph)
        if c is None:
            return None
        lo, hi, w, extr = c
        f = lambda r: self._interp(r, "p_lag_le_", t_s, 100.0) if t_s >= 0.10 else 0.0
        return f(lo) * (1 - w) + f(hi) * w, lo["n"] * (1 - w) + hi["n"] * w, extr

    def p_before(self, rung, placement, network, mph, x_m):
        c = self.cell(rung, placement, network, mph)
        if c is None:
            return None
        lo, hi, w, extr = c
        f = lambda r: self._interp(r, "p_before_", x_m)
        return f(lo) * (1 - w) + f(hi) * w, lo["n"] * (1 - w) + hi["n"] * w, extr

    def mean_lag(self, rung, placement, network, mph):
        c = self.cell(rung, placement, network, mph)
        if c is None:
            return None
        lo, hi, w, _ = c
        if lo["lag_mean_s"] is None or hi["lag_mean_s"] is None:
            return None
        return lo["lag_mean_s"] * (1 - w) + hi["lag_mean_s"] * w

    def t_crit(self, gap_m, speed_mps):
        return (gap_m - speed_mps ** 2 / (2.0 * self.decel) - self.margin) / max(speed_mps, 0.1)

    def select(self, candidates, network, speed_mps, gap_m):
        """candidates: iterable of (rung, placement). Returns ((rung, placement) or None, details)."""
        mph = speed_mps / 0.44704
        tc = self.t_crit(gap_m, speed_mps)
        pri = [self.p_lag_le(k[0], k[1], k[2], mph, max(tc, 0.0)) for k in self._by]
        pri = [x[0] for x in pri if x]
        prior = sum(pri) / len(pri) if pri else 0.5
        det = []
        for (rung, pl) in candidates:
            r = self.p_lag_le(rung, pl, network, mph, max(tc, 0.0))
            if r is None:
                continue
            p, n, extr = r
            ml = self.mean_lag(rung, pl, network, mph)
            det.append({"rung": rung, "placement": pl, "p_raw": p, "score": (n * p + self.shrink_n * prior) / (n + self.shrink_n), "n": n,
                        "extrapolated": extr, "mean_lag_s": ml, "t_crit_s": tc})
        if not det:
            return None, det
        pool = [d for d in det if d["n"] >= self.min_n] or det
        if tc <= 0:
            key = lambda d: (d["mean_lag_s"] if d["mean_lag_s"] is not None else 9e9, d["rung"], d["placement"])
        else:
            key = lambda d: (-d["score"], d["mean_lag_s"] if d["mean_lag_s"] is not None else 9e9, d["rung"], d["placement"])
        b = min(pool, key=key)
        return (b["rung"], b["placement"]), det
