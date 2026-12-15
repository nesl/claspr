"""Class B cross-check table: original Ch3 pipeline (CARLA 0.9.10.1) vs CLASPR runner (CARLA 0.9.15).

usage: python analysis/compare_xcheck.py --orig ~/xcheck_orig --claspr results/SB --out results/summaries/xcheck_B_40mph_car.md
"""
import argparse
import glob
import json
import os
import re

import numpy as np

# Ch3 stored data, audi.tt 40 mph car obstacle, final/p50 (10 reps); see docs/internal/ch3_errata.md
CH3 = {
    "cloud": {"first": 116.1, "brake": 95.7, "stop": 68.4, "srv": 47.0, "e2e": 100.0},
    "device": {"first": 97.8, "brake": 73.0, "stop": 46.4, "srv": 73.0, "e2e": 350.0},
}


def load_claspr(root):
    out = {"cloud": [], "device": []}
    for p in sorted(glob.glob(os.path.join(root, "*", "summary.json"))):
        s = json.load(open(p))
        cond = "device" if "yolo11m" in s["run_id"] else "cloud"
        out[cond].append(s)
    return out


def ms(xs, d=1):
    xs = [x for x in xs if x is not None]
    return "%.*f (sd %.*f)" % (d, np.mean(xs), d, np.std(xs)) if xs else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--claspr", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    orig = json.load(open(os.path.join(os.path.expanduser(a.orig), "summary.json")))
    md_orig = open(os.path.join(os.path.expanduser(a.orig), "summary.md")).read()
    cl = load_claspr(a.claspr)

    def o(cond, key):
        return orig[cond]["aggregate"][key]["per_rep"]

    rows = []
    for cond in ("cloud", "device"):
        c = cl[cond]
        g = lambda k: [s.get(k) for s in c]
        m = re.search(r"\| %s [^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\| ([\d.]+)/([\d.]+) \|" % cond, md_orig)
        orig_all = "%s/%s" % (m.group(1), m.group(2)) if m else "n/a"
        rows.append((cond, "original (0.9.10.1)", o(cond, "first_detection_distance_m"), o(cond, "brake_received_distance_m"),
                     o(cond, "stop_distance_m"), o(cond, "server_processing_time_ms"), o(cond, "e2e_latency_ms"),
                     orig_all, o(cond, "sim_wall_ratio"), o(cond, "speed_at_trigger_mph"), None, None))
        rows.append((cond, "CLASPR (0.9.15)", g("first_detection_distance_m"), g("brake_received_distance_m"),
                     g("stop_distance_m"), g("server_processing_ms_trigger"), g("e2e_latency_ms_trigger"),
                     "%.1f/%.1f" % (np.median(g("server_total_ms_p50")), np.median(g("server_total_ms_p90"))),
                     g("sim_wall_ratio"), g("speed_mph_at_trigger"), g("send_fps"), g("server_queue_wait_ms_p90")))

    L = ["| condition | pipeline | n | first detection m | brake received m | stop m | server ms (trigger) | server ms all frames p50/p90 | e2e ms | sim/wall | speed mph | send fps | queue wait p90 ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond, name, fd, br, st, srv, e2e, allf, sw, sp, fps, qw in rows:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %.3f (%.3f-%.3f) | %s | %s | %s |" % (
            cond, name, len(fd), ms(fd), ms(br), ms(st), ms(srv), allf, ms(e2e, 0), np.mean(sw), min(sw), max(sw),
            ms(sp), ms(fps) if fps else "n/a", ms(qw, 0) if qw else "n/a"))
    for cond in ("cloud", "device"):
        r = CH3[cond]
        L.append("| %s | Ch3 stored (final/p50) | 10 | %.1f | %.1f | %.1f | %.0f | | %.0f | | | | |" % (
            cond, r["first"], r["brake"], r["stop"], r["srv"], r["e2e"]))

    # trend: cloud minus device
    L += ["", "Trend (cloud minus device, mean):", "", "| pipeline | first detection m | brake received m | stop m |", "|---|---|---|---|"]
    def trend(f):
        return [np.mean(f("cloud", k)) - np.mean(f("device", k)) for k in ("fd", "br", "st")]
    keys = {"fd": ("first_detection_distance_m",), "br": ("brake_received_distance_m",), "st": ("stop_distance_m",)}
    fo = lambda c, k: [x for x in o(c, keys[k][0])]
    fc = lambda c, k: [s[keys[k][0]] for s in cl[c]]
    for name, f in (("original (0.9.10.1)", fo), ("CLASPR (0.9.15)", fc)):
        L.append("| %s | %+.1f | %+.1f | %+.1f |" % ((name,) + tuple(trend(f))))
    L.append("| Ch3 stored | %+.1f | %+.1f | %+.1f |" % (
        CH3["cloud"]["first"] - CH3["device"]["first"], CH3["cloud"]["brake"] - CH3["device"]["brake"],
        CH3["cloud"]["stop"] - CH3["device"]["stop"]))
    text = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
