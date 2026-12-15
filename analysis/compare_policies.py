"""Send-policy comparison for one condition. usage: python analysis/compare_policies.py results/SB --out file.md"""
import argparse
import glob
import json
import os
import re

import numpy as np

LABELS = [("tw_latest", "latest_only, warm-up 10", "time_window k=3 W=0.3 s"),
          ("tw_fifo", "fifo_all, warm-up 10", "time_window k=3 W=0.3 s"),
          ("f3_latest", "latest_only, warm-up 10", "frames_3"),
          ("dev_latest", "latest_only, warm-up 10", "frames_3"), ("dev_fifo", "fifo_all, warm-up 10", "frames_3"),
          ("dev_fifo_w0", "fifo_all, warm-up 0 (Ch3 parity)", "frames_3")]


def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return np.percentile(xs, q) if xs else float("nan")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {}
    for p in sorted(glob.glob(os.path.join(a.root, "*", "summary.json"))):
        s = json.load(open(p))
        m = re.search(r"_rep\d+_(\w+)$", s["run_id"])
        rows.setdefault(m.group(1), []).append(s)
    L = ["| config | trigger | n | e2e p50/p90 (ms) | queue wait p90 (ms) | frames dropped / sent | frame age at actuation (ms) | first detection (m) | brake received (m) | stop (m) | first det to brake (s) | TTC at brake (s) | speed at first det (mph) | send fps | warm-up (ms) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, name, trg in LABELS:
        r = rows.get(lab, [])
        if not r:
            continue
        g = lambda k: [x.get(k) for x in r]
        e2e = g("e2e_latency_ms_trigger")
        sd = lambda k: np.std([x for x in g(k) if x is not None])
        L.append("| %s | %s | %d | %.0f / %.0f | %.0f | %.0f / %.0f | %.0f | %.1f (sd %.1f) | %.1f (sd %.1f) | %.1f (sd %.1f) | %.2f | %.2f | %.1f | %.1f | %s |" % (
            name, trg, len(r), pct(e2e, 50), pct(e2e, 90), mean(g("server_queue_wait_ms_p90")), mean(g("frames_dropped")),
            mean(g("frames_sent")), mean(g("frame_age_at_actuation_ms")),
            mean(g("first_detection_distance_m")), sd("first_detection_distance_m"),
            mean(g("brake_received_distance_m")), sd("brake_received_distance_m"),
            mean(g("stop_distance_m")), sd("stop_distance_m"), mean(g("time_first_detection_to_brake_wall_s")),
            mean(g("ttc_at_brake_s")), mean(g("ego_speed_mph_at_first_detection")), mean(g("send_fps")),
            "%.0f" % mean(g("warmup_ms")) if any(x is not None for x in g("warmup_ms")) else "0"))
    text = "\n".join(L) + "\n"
    open(a.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
