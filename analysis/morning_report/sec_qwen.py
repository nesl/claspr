"""Qwen decision rung: 7B on edge/cloud (A6000, SB label qwen7b_dec) and 3B on the real Orin (5-rep cells)."""
import csv
import glob
import json
import os
from . import common as C
from runners.paths import RESULTS

SB_ROOTS = [os.path.join(C.WT, "sb", "results", "SB"), RESULTS + "/SB", os.path.join(C.WT, "rep", "results", "SB")]
LABEL = "qwen7b_dec"


def set_roots(r):
    global SB_ROOTS
    SB_ROOTS = r


def _cond(m):
    n = m.get("trigger_name") or m.get("trigger")
    return "dnn_era (W=0.5 s)" if n in ("dnn_era", "time_window") else ("rate-aware" if n == "time_window_rate" else str(n))


def _wmax(d):
    try:
        with open(os.path.join(d, "server_frames.csv"), newline="") as fh:
            w = [C.num(r.get("trigger_W_s")) for r in csv.DictReader(fh)]
        w = [x for x in w if x is not None]
        return max(w) if w else None
    except OSError:
        return None


def runs7b():
    seen, out = set(), []
    for root in SB_ROOTS:
        for d in sorted(glob.glob(os.path.join(root, "SB_*_%s" % LABEL)) + glob.glob(os.path.join(root, "SB_*_%s_*" % LABEL))):
            b = os.path.basename(d)
            if b in seen:
                continue
            try:
                s = json.load(open(os.path.join(d, "summary.json")))
                m = json.load(open(os.path.join(d, "run_meta.json")))
            except (OSError, ValueError):
                continue
            seen.add(b)
            pl = "edge" if str(m.get("tier", "")).startswith("edge") else "cloud-" + str(m.get("network"))
            out.append(dict(obstacle=m.get("obstacle"), mph=int(m.get("speed_mph", 0)), pl=pl, cond=_cond(m),
                            braked=s.get("brake_received_distance_m") is not None, col=bool(s.get("collided")),
                            fd=s.get("first_detection_distance_m"), rx=s.get("brake_received_distance_m"), stop=s.get("stop_distance_m"),
                            e2e=s.get("e2e_ms_p50"), srv=s.get("server_total_ms_p50"), W=_wmax(d)))
    return out


def table7b(runs):
    g = {}
    for r in runs:
        g.setdefault((r["obstacle"] != "car", r["mph"], r["pl"], r["cond"]), []).append(r)
    rows = []
    for k in sorted(g):
        v = g[k]
        br = [x for x in v if x["braked"]]
        rows.append(["%s %d mph" % (v[0]["obstacle"], k[1]), k[2], k[3], len(v), C.kn(len(br), len(v)), C.kn(sum(x["col"] for x in v), len(v)),
                     C.f(C.mean([x["fd"] for x in br]), 1), C.f(C.mean([x["rx"] for x in br]), 1), C.f(C.mean([x["stop"] for x in br]), 1),
                     C.f(C.mean([x["W"] for x in v]), 2), C.f(C.mean([x["e2e"] for x in v]), 0), C.f(C.mean([x["srv"] for x in v]), 0), "n/a"])
    return rows


def build():
    out = ["## Qwen decision rungs\n", "### Qwen2.5-VL-7B decision, edge / cloud (A6000), SB label %s (target 5 reps per cell)\n" % LABEL]
    out.append(C.md(["scenario", "placement", "trigger", "n", "braked", "collided", "first det (m)", "brake rx (m)", "stop (m)", "W max (s)",
                     "e2e p50 (ms)", "server p50 (ms)", "phantom"], table7b(runs7b())))
    out.append("Decision mode has no boxes, so the box-based phantom check does not apply (n/a). Cells with n<5 are partial.\n")
    out.append("### Qwen2.5-VL-3B decision, real Orin (device), 5-rep cells\n")
    rows = [[r["cell"], r["condition"], r["n"], C.kn(int(C.num(r["braked"]) or 0), int(C.num(r["n"]) or 0)),
             C.kn(int(C.num(r["collided"]) or 0), int(C.num(r["n"]) or 0)), C.f(r.get("first_trigger_m")), C.f(r.get("brake_rx_m")),
             C.f(r.get("stop_m")), C.f(r.get("W_at_fire_s"), 2), C.f(r.get("e2e_p50_ms"), 0), C.f(r.get("server_total_p50_ms"), 0), "n/a"]
            for r in C.load("orin_qwen3b_cells.csv")]
    out.append(C.md(["cell", "trigger", "n", "braked", "collided", "first trigger (m)", "brake rx (m)", "stop (m)", "W at fire (s)",
                     "e2e p50 (ms)", "server p50 (ms)", "phantom"], rows))
    out.append("Means over braked runs for distances; W is the window at the firing frame. Phantom: not applicable to decision mode (synthetic full-frame box). "
               "Rate-aware and dnn_era rows are listed per cell where both exist.\n")
    out.append(C.src("orin_qwen3b_cells.csv") + "\n")
    out.append(C.NARR + " (reading: 7B edge/cloud vs 3B device braking outcome; rate-aware vs dnn_era)\n")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
