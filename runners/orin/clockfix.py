"""Correct the cross-host clock offset in SB run summaries produced with the model server on the Orin.

postprocess computes per-frame e2e = server t_reply - client send_wall (+ down delay) and queue wait = server t_recv - client send_wall
(- up delay); with the server on another host both contain the (constant) clock offset between flash and the Orin. The offset is
calibrated on the brake-trigger frame, whose true e2e (client clock only) is events.brake_received.e2e_latency_ms:
    offset = e2e_formula(trigger frame) - e2e_latency_ms(trigger)
and subtracted from every frame. Idempotent; the raw values are kept under *_uncorrected.
  python -m runners.orin.clockfix RUN_DIR...
"""
import csv, json, os, sys
import numpy as np


def fix(d):
    sp = os.path.join(d, "summary.json")
    s = json.load(open(sp))
    if "clock_offset_ms" in s:
        return s["clock_offset_ms"]
    ev = json.load(open(os.path.join(d, "events.json")))
    br = ev.get("brake_received")
    if not br:
        return None
    rd = lambda f: {int(r["frame_id"]): r for r in csv.DictReader(open(os.path.join(d, f)))}
    srv, fr = rd("server_frames.csv"), rd("frames.csv")
    down = {}
    for r in csv.DictReader(open(os.path.join(d, "delays.csv"))):
        if r["direction"] == "down":
            m = str(r["msg_id"]); down[int(m[3:] if m.startswith("ack") else m)] = float(r["delay_ms"])
    f = lambda x: float(x)
    e2e = {i: (f(srv[i]["t_reply"]) - f(fr[i]["send_wall"])) * 1000 + down.get(i, 0.0) for i in srv if i in fr}
    tid = br["frame_id"]
    off = e2e[tid] - br["e2e_latency_ms"]
    v = np.array([x - off for x in e2e.values()])
    q = np.array([(f(srv[i]["t_recv"]) - f(fr[i]["send_wall"])) * 1000 - (f(fr[i].get("net_delay_up_ms") or 0.0)) - off for i in srv if i in fr])
    s["e2e_ms_p50_uncorrected"], s["e2e_ms_p90_uncorrected"] = s.get("e2e_ms_p50"), s.get("e2e_ms_p90")
    s["server_queue_wait_ms_p50_uncorrected"], s["server_queue_wait_ms_p90_uncorrected"] = s.get("server_queue_wait_ms_p50"), s.get("server_queue_wait_ms_p90")
    s["e2e_ms_p50"], s["e2e_ms_p90"] = float(np.percentile(v, 50)), float(np.percentile(v, 90))
    s["server_queue_wait_ms_p50"], s["server_queue_wait_ms_p90"] = float(np.percentile(q, 50)), float(np.percentile(q, 90))
    s["clock_offset_ms"] = float(off)
    json.dump(s, open(sp, "w"), indent=1)
    return off


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(os.path.basename(d), fix(d))
