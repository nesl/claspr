"""Ch3 re-validation by frame replay (Classes A and B) under the recorded-trace links of analysis/net_traces.py.

Recorded runs supply the camera frames, detections and server times; the cloud tier's network is replaced by a link,
payload = JPEG q90 (B) or JPEG q90 + 16-bit depth PNG (A); device and edge tiers keep their recorded real link.
Per replay one row is written: 5 recordings x N trace seeds. Class B stopping gaps are given for two braking curves:
"unpaced" (curve of the recorded runs) and "paced" (10 Hz control loop, provisional, see PACED_EXTRA_S).

    python -m analysis.ch3_replay --sb-cloud ROOT --sb-device ROOT --sa-cloud-edge ROOT --sa-device ROOT [ROOT] \
        --series 5g_irish_driving.csv --out results/summaries/ch3_replay_runs.csv
"""
import argparse
import csv
import glob
import os
import statistics as st
import subprocess

from analysis import net_traces as N
from analysis import replay_eval as R

SMALL = 100                    # reply and control messages (bytes)
B_PAYLOAD = 68649              # 800x600 JPEG q90, median of 49 saved 40 mph car frames
A_PAYLOAD = 68000 + 166000     # JPEG q90 (200-frame set median) + depth PNG (old Class C log, inferred)
PACED_EXTRA_S = 0.415          # brake response added by pacing to 10 Hz: (27.0 - 19.66) m / 17.6 m/s, Ch3 stored 27.3 / 26.6 vs our curve
CURVE = os.path.join(os.path.dirname(__file__), "..", "configs", "braking_curve.csv")
NETS = ["none", "wifi", "5g_raw", "5g_norm", "5g"]


def cell_runs(root, pattern):
    return sorted(glob.glob(os.path.join(root, pattern)))


def replay_one(d, net, seed, curve, series=None, cap=None, rate_trigger=False):
    seq = (R.load_sb if os.path.exists(os.path.join(d, "ticks_raw.csv")) else R.load_sa)(d)
    m, log = seq["meta"], seq["logged"]
    trig = ("frames_3", 3, 0.5) if seq["kind"] == "A" else (m.get("trigger", "frames_3"), m.get("trigger_k", 3), m.get("trigger_window_s", 0.5))
    if rate_trigger and seq["kind"] == "B":
        trig = ("time_window_rate", 2, 0.5)          # D-008 default; the recorded screen2 runs used time_window k=3 W=0.3 s
    payload = A_PAYLOAD if seq["kind"] == "A" else B_PAYLOAD
    up, svc, down = R.sources(seq, "recorded")
    lk = None
    if net != "none":
        lk = N.link(net, seed, series, cap)
        up = lambda t: lk.delay(t, payload, "up")          # noqa: E731
        down = lambda t: lk.delay(t, SMALL, "down")        # noqa: E731
    r = R.replay(seq, up, svc, down, trigger=trig, pickup_s=log.get("pickup_s") or 0.0, curve=curve,
                 send_lag_s=log.get("send_lag_s", R.SEND_LAG_S))
    if not r["fired"]:
        return r, seq, lk
    j0 = r["first_det_cap_idx"] - int(seq["ids"][0])
    if seq["kind"] == "A":
        r["first_det_m"] = float(seq["dist"][j0])
    else:
        tt, gap, _ = seq["traj"]
        r["first_det_m"] = float(N.np.interp(seq["t"][j0], tt, gap))
    return r, seq, lk


def run(cells, curve, seeds, series, cap, rate_trigger=False):
    rows = []
    for (cls, tier, cond, dirs, nets) in cells:
        for net in nets:
            for d in dirs:
                for seed in (range(seeds) if net != "none" else [0]):
                    try:
                        r, seq, lk = replay_one(d, net, seed, curve, series, cap if net == "5g" else None, rate_trigger)
                    except ValueError as e:
                        r, lk = {"fired": False, "error": str(e)}, None
                    row = {"class": cls, "tier": tier, "cell": cond, "net": net, "trigger": "rate_k2_w0.5" if rate_trigger and cls == "B" else "recorded", "run": os.path.basename(d), "seed": seed,
                           "cap_mbps": cap if (net == "5g" and cap) else "", "fired": int(r["fired"]),
                           "n_requests": r.get("n_requests", ""), "first_det_m": r.get("first_det_m", ""),
                           "dist_at_reply_m": r.get("dist_at_reply_m", ""), "reply_rx_s": r.get("reply_rx_s", ""),
                           "outage_s": getattr(lk, "outage_s", ""), "rtt_borrowed": int(getattr(lk, "used_borrowed", False))}
                    if r["fired"] and cls == "B":
                        row.update({"brake_rx_m": r["gap_at_brake_m"], "speed_mps": r["speed_at_brake_mps"],
                                    "stop_unpaced_m": r["stop_gap_m"], "stop_paced_m": r["stop_gap_m"] - r["speed_at_brake_mps"] * PACED_EXTRA_S})
                    rows.append(row)
    return rows


def summarize(rows, keys=("first_det_m", "brake_rx_m", "stop_unpaced_m", "stop_paced_m", "dist_at_reply_m")):
    out = {}
    for r in rows:
        out.setdefault((r["class"], r["tier"], r["cell"], r["net"], r["cap_mbps"], r["trigger"]), []).append(r)
    lines = []
    for k, rs in sorted(out.items(), key=lambda kv: str(kv[0])):
        f = [r for r in rs if r["fired"]]
        cols = []
        for key in keys:
            v = [float(r[key]) for r in f if r.get(key, "") != ""]
            cols.append("%.1f +- %.1f" % (st.mean(v), st.pstdev(v)) if v else "-")
        coll = sum(1 for r in f if r.get("stop_unpaced_m", "") != "" and float(r["stop_unpaced_m"]) < 0)
        lines.append("| %s | %s | %s | %s | %s | %s | %d/%d | %s | %d |" % (k[0], k[1], k[2], k[3] + ("+cap%s" % k[4] if k[4] else ""), k[5], len(rs), len(f), len(rs),
                                                                  " | ".join(cols), coll))
    return lines


def logged(cells):
    """Logged values of the recordings themselves (summary.json), for the replay-versus-logged offset of the none rows."""
    import json
    lines = []
    for cls, tier, cond, dirs, _ in cells:
        if cls != "B":
            continue
        v = [json.load(open(os.path.join(d, "summary.json"))) for d in dirs]
        cols = []
        for k in ("first_detection_distance_m", "brake_received_distance_m", "stop_distance_m"):
            x = [s[k] for s in v if s.get(k) is not None]
            cols.append("%.1f +- %.1f" % (st.mean(x), st.pstdev(x)) if x else "-")
        lines.append("| B | %s | %s | logged | %d | %s |" % (tier, cond, len(v), " | ".join(cols)))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sb-cloud"); ap.add_argument("--sb-device"); ap.add_argument("--sb-edge")
    ap.add_argument("--sa-cloud-edge"); ap.add_argument("--sa-device", nargs="+")
    ap.add_argument("--series", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    curve = R.load_curve(CURVE)
    cells = []
    for spd, obs in (("20", "car"), ("40", "car"), ("60", "car"), ("20", "person"), ("40", "person"), ("60", "person")):
        cells.append(("B", "cloud_yolo11x", "%smph_%s" % (spd, obs), cell_runs(a.sb_cloud, "SB_cloud_a6000_yolo11x_%smph_%s_none_rep*_screen2" % (spd, obs)), NETS))
    for spd, obs in (("20", "person"), ("40", "car"), ("60", "car")):
        cells.append(("B", "device_orin_yolo11m", "%smph_%s" % (spd, obs), cell_runs(a.sb_device, "SB_device_orin_real_yolo11m_%smph_%s_none_rep*_screen2" % (spd, obs)), ["none"]))
    if a.sb_edge:
        cells.append(("B", "edge_yolo11m", "40mph_car", cell_runs(a.sb_edge, "SB_edge_a6000_yolo11m_40mph_car_none_rep*_device"), ["none"]))
    cells.append(("A", "cloud_yolo11x", "approach", cell_runs(a.sa_cloud_edge, "SA_cloud_yolo11x_rep*_eq"), NETS))
    cells.append(("A", "edge_yolo11l", "approach", cell_runs(a.sa_cloud_edge, "SA_edge_yolo11l_rep*_eq"), ["edge"]))
    for m in ("yolo11m", "yolo11n"):
        cells.append(("A", "device_orin_" + m, "approach", [d for r in a.sa_device for d in cell_runs(r, "SA_device_%s_rep*_eq" % m)], ["none"]))
    rows = run(cells, curve, a.seeds, a.series, None)
    bcells = [c for c in cells if c[0] == "B"]
    rows += run(bcells, curve, a.seeds, a.series, None, rate_trigger=True)
    cap = [(c[0], c[1], c[2], c[3], ["5g"]) for c in bcells if c[1] == "cloud_yolo11x" and c[2] == "40mph_car"]
    rows += run(cap, curve, a.seeds, a.series, 50.0) + run(cap, curve, a.seeds, a.series, 50.0, rate_trigger=True)
    cols = list(rows[0]) + [k for k in ("brake_rx_m", "speed_mps", "stop_unpaced_m", "stop_paced_m") if k not in rows[0]]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(rows)
    print("| class | tier | cell | net | trigger | replays | fired | first detection m | brake rx m | stop unpaced m | stop paced m | dist at reply m | collisions (unpaced) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(summarize(rows)))
    print("\nLogged values of the recordings (distance to the obstacle as logged by the runs):\n")
    print("| class | tier | cell | source | n | first detection m | brake rx m | stop m |\n|---|---|---|---|---|---|---|---|")
    print("\n".join(logged(cells)))


if __name__ == "__main__":
    main()
