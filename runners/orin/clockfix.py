"""Per-frame e2e for runs whose model server is on the Orin (flash and Orin clocks are not synchronised and drift by tens of ms).

postprocess computes e2e = server t_reply - client send_wall (+ down delay), which contains the cross-host clock offset, so for
these runs it is replaced by a model-based value that uses only server-clock durations and the applied delay-line delays:
    e2e_i = up_i + server_total_i + down_i + xfer
up_i / down_i = delays applied by the delay line (0 for network none), server_total_i = server t_reply - t_start (Orin clock, 13 ms sleep
included), xfer = wire + (un)pickle + client receive overhead = e2e_latency_ms_trigger - (up + server_total + down) of the trigger frame
(clean client-clock measurement; clipped to 0.5..3 ms, else 1.6 ms). The client-clock-only trigger e2e stays in summary.e2e_latency_ms_trigger.
Server queue wait cannot be measured across clocks: set to None. Raw values are kept under *_uncorrected. Idempotent.
  python -m runners.orin.clockfix RUN_DIR...
"""
import csv, json, os, sys
import numpy as np


def e2e_raw_offset(srv, fr, down, br):
    i = br["frame_id"]
    return (float(srv[i]["t_reply"]) - float(fr[i]["send_wall"])) * 1000 + down.get(i, 0.0) - br["e2e_latency_ms"]


def fix(d):
    sp = os.path.join(d, "summary.json")
    s = json.load(open(sp))
    if "e2e_method" in s:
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
    up = {int(i): f(r.get("net_delay_up_ms") or 0.0) for i, r in fr.items()}
    tot = {i: f(srv[i]["t_reply"]) * 1000 - f(srv[i]["t_start"]) * 1000 for i in srv}
    tid = br["frame_id"]
    xf = br["e2e_latency_ms"] - (up.get(tid, 0.0) + tot.get(tid, 0.0) + down.get(tid, 0.0))
    xfer = xf if 0.5 <= xf <= 3.0 else 1.6
    v = np.array([up.get(i, 0.0) + tot[i] + down.get(i, 0.0) + xfer for i in srv if i in fr])
    raw = np.array([(f(srv[i]["t_reply"]) - f(fr[i]["send_wall"])) * 1000 + down.get(i, 0.0) for i in srv if i in fr])
    s["e2e_ms_p50_uncorrected"], s["e2e_ms_p90_uncorrected"] = float(np.percentile(raw, 50)), float(np.percentile(raw, 90))
    s["e2e_ms_p50"], s["e2e_ms_p90"] = float(np.percentile(v, 50)), float(np.percentile(v, 90))
    s["server_queue_wait_ms_p50"] = s["server_queue_wait_ms_p90"] = None
    s["e2e_method"] = "model-based (up + server_total + down + xfer); xfer_ms=%.2f" % xfer
    s["clock_offset_ms"] = float(e2e_raw_offset(srv, fr, down, br))
    json.dump(s, open(sp, "w"), indent=1)
    return s["clock_offset_ms"]


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(os.path.basename(d), fix(d))
