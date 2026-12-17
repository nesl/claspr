"""CPU replay of a recorded run under another model latency and network delay (Classes A and B).

    python -m analysis.replay_eval RUN_DIR [--mode recorded|sampled] [--latency-file F --trace F --seed N]
                                   [--curve braking_curve.csv] [--trigger time_window_rate --k 2 --window-s 0.5]
    python -m analysis.replay_eval --make-curve RUN_DIR... --out braking_curve.csv

Input: the saved sequence of a run (one entry per camera frame: capture time, ground distance, positive detection),
a per-request server time, and a per-message network delay. The send rule is latest_only: a request leaves when the
previous reply has arrived and carries the newest captured frame not yet sent; the server handles one request at a time.
The trigger is runners.trigger.Trigger fed in server order with capture times (and result times for the rate window).
Detection flags exist only for frames the recorded run processed; every other captured frame takes the flag of the nearest
processed frame in capture time (this is the approximation, see docs/replay_eval.md).

mode recorded: each request takes the recorded up time, server time and ack delay of the same request number, wrapping around if the replay needs more requests than the run made (reproduces the
    run, used to validate the replay). mode sampled: up and down are one-way delays from a NetWaggle-style trace
    (runners.netdelay.DelayTrace, seeded), server time is drawn from a latency file (ms per line) plus --overhead-ms.
Class B (a brake rule): the brake is received at reply arrival + pickup; the bumper gap at that moment comes from the recorded
    approach (constant speed, extrapolated if the replay brakes later than the run did); the stopping gap is that gap minus the
    braking distance for the speed at that moment, read from a braking-curve file (columns speed_mps, brake_dist_m).
Class A (no brake): the result is the firing frame and the ground distance at capture and at reply arrival.
"""
import argparse
import csv
import glob
import json
import os
import random
from itertools import cycle

import numpy as np

from analysis import phantom as PH
from runners.netdelay import DelayTrace
from runners.trigger import Trigger

MPH = 0.44704
SEND_LAG_S = 0.065     # client pick-to-send time: reply arrival to next send is 58 to 84 ms in the recorded runs


def _rd(p):
    return list(csv.DictReader(open(p)))


def _nearest_flags(t_all, t_proc, flags):
    """Flag of the nearest processed frame (by capture time) for every captured frame."""
    t_proc = np.asarray(t_proc)
    j = np.searchsorted(t_proc, t_all).clip(1, len(t_proc) - 1)
    j -= (t_all - t_proc[j - 1]) < (t_proc[j] - t_all)
    return np.asarray(flags)[j]


def load_sb(d):
    """Sequence of a recorded SB run: dict with per-camera-frame arrays and the recorded approach."""
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    ev = json.load(open(os.path.join(d, "client_events.json")))
    sm = json.load(open(os.path.join(d, "summary.json")))
    fr = {int(r["frame_id"]): r for r in _rd(os.path.join(d, "frames.csv"))}
    sv = {int(r["frame_id"]): r for r in _rd(os.path.join(d, "server_frames.csv"))}
    ids = sorted(i for i in sv if i in fr)
    th = {f["frame_id"]: f["true_hit"] for f in PH.run_frames(d)[1]}
    cap = np.array([int(fr[i]["cap_idx"]) for i in ids])
    tc = np.array([float(fr[i]["capture_wall"]) for i in ids])
    fps = float(meta["camera_fps"])
    idx = np.arange(cap[0], int(ev["frames"]["captured"]))
    t0 = tc[0]
    t = np.where(idx <= cap[-1], np.interp(idx, cap, tc), tc[-1] + (idx - cap[-1]) / fps)
    hit = _nearest_flags(t, tc, [sv[i]["hit"] == "1" for i in ids])
    thit = _nearest_flags(t, tc, [bool(th.get(i)) for i in ids])
    tk = _rd(os.path.join(d, "ticks_raw.csv"))
    tw = np.array([float(r["wall_time"]) for r in tk])
    gap = np.array([float(r["bumper_gap"]) for r in tk])
    spd = np.array([float(r["ego_speed"]) for r in tk])
    br = ev.get("brake_received")
    pre = tw < br["wall_time"] if br else np.ones(len(tw), bool)
    up = [float(sv[i]["t_recv"]) - float(fr[i]["send_wall"]) for i in ids]
    sv_t = [float(sv[i]["t_reply"]) - float(sv[i]["t_recv"]) for i in ids]
    down = {}
    for r in _rd(os.path.join(d, "delays.csv")):
        if r["direction"] == "down" and r["msg_id"].startswith("ack"):
            down[int(r["msg_id"][3:])] = float(r["delay_ms"]) / 1000.0
    return {"meta": meta, "t": t - t0, "hit": hit, "true_hit": thit, "ids": idx, "kind": "B",
            "traj": (tw[pre] - t0, gap[pre], spd[pre]),
            "recorded": {"up": up, "service": sv_t, "down": [down.get(i, 0.0) for i in ids]},
            "logged": {"brake_rx_s": br["wall_time"] - t0 if br else None, "stop_gap_m": sm["stop_bumper_gap_m"],
                       "fire_cap_idx": int(fr[int(br["frame_id"])]["cap_idx"]) if br else None,
                       "pickup_s": (br["wall_time"] - float(sv[int(br["frame_id"])]["t_reply"])
                                    - down.get(int(br["frame_id"]), 0.0)) if br else None,
                       "send_lag_s": float(np.median([float(fr[b]["send_wall"]) - float(sv[a]["t_reply"]) - down.get(a, 0.0)
                                              for a, b in zip(ids[:-1], ids[1:])]))}}


def load_sa(d):
    """Sequence of a recorded SA run (every sensor frame has a capture time and a ground distance)."""
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    fr = _rd(os.path.join(d, "frames.csv"))
    sv = {int(r["frame_id"]): r for r in _rd(os.path.join(d, "server_frames.csv"))}
    t = np.array([float(r["capture_wall"]) for r in fr])
    dist = np.array([float(r["dist_surface"]) for r in fr])
    proc = [i for i, r in enumerate(fr) if r["sent_id"] != "" and int(r["sent_id"]) in sv]
    flags = []
    for i in proc:
        r, s = fr[i], sv[int(fr[i]["sent_id"])]
        gt = [float(r[k]) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")] if r["gt_x1"] != "" else None
        flags.append(PH.frame_true_hit(json.loads(s["detections"] or "[]"), gt)[0])
    hit = _nearest_flags(t, t[proc], flags)
    sent = {int(r["sent_id"]): r for r in fr if r["sent_id"] != ""}
    ids = sorted(i for i in sv if i in sent and sent[i]["ack_wall"] != "")
    rec = {"up": [float(sv[i]["t_recv"]) - float(sent[i]["send_wall"]) for i in ids],
           "service": [float(sv[i]["t_reply"]) - float(sv[i]["t_recv"]) for i in ids],
           "down": [float(sent[i]["ack_wall"]) - float(sv[i]["t_reply"]) for i in ids]}
    ev = json.load(open(os.path.join(d, "events.json")))
    return {"meta": meta, "t": t - t[0], "hit": hit, "true_hit": hit, "ids": np.arange(len(t)), "kind": "A", "dist": dist,
            "recorded": rec, "logged": {"fire_frame_dist_m": ev.get("confirmed_detection", {}).get("dist_surface"),
                                                           "send_lag_s": float(np.median([float(sent[b]["send_wall"]) - float(sent[a]["ack_wall"])
                                                                                          for a, b in zip(ids[:-1], ids[1:])]))}}


def curve_rows(run_dirs):
    """Braking distance (receipt to rest) against speed at receipt of finished SB runs, averaged per whole m/s."""
    by = {}
    for d in run_dirs:
        s = json.load(open(os.path.join(d, "summary.json")))
        if s.get("bumper_gap_at_brake_m") is None or s.get("stop_bumper_gap_m") is None or s.get("collided"):
            continue
        by.setdefault(round(s["speed_mph_at_trigger"] * MPH), []).append((s["speed_mph_at_trigger"] * MPH,
                                                                          s["bumper_gap_at_brake_m"] - s["stop_bumper_gap_m"]))
    return sorted(tuple(np.mean(v, axis=0)) for v in by.values())


def load_curve(path):
    """speed_mps, brake_dist_m file -> function speed -> distance (linear, through the origin, error outside the range)."""
    rows = sorted((float(r["speed_mps"]), float(r["brake_dist_m"])) for r in _rd(path))
    v, dd = np.array([0.0] + [r[0] for r in rows]), np.array([0.0] + [r[1] for r in rows])

    def dist(s):
        if s > v[-1] + 1.0:
            raise ValueError("speed %.1f m/s is above the braking curve (max %.1f)" % (s, v[-1]))
        return float(np.interp(s, v, dd))
    return dist


def sources(seq, mode, latency_file=None, trace=None, seed=0, overhead_ms=13.0):
    """Iterators of up, service and down times (s) for request 0, 1, 2, ..."""
    if mode == "recorded":
        rec = seq["recorded"]
        return cycle(rec["up"]), cycle(rec["service"]), cycle(rec["down"] or [0.0])
    rng = random.Random(seed)
    lat = [float(x) for x in open(latency_file).read().split()]
    tr = DelayTrace(trace, seed)
    up = (tr.next("up")[0] / 1000.0 for _ in iter(int, 1))
    down = (tr.next("down")[0] / 1000.0 for _ in iter(int, 1))
    svc = ((rng.choice(lat) + overhead_ms) / 1000.0 for _ in iter(int, 1))
    return up, svc, down


def _pull(src, t):
    """Next delay (s) from an iterator, or from a callable of the message time (a time-varying link)."""
    return src(t) if callable(src) else next(src)


def replay(seq, up, service, down, trigger=("time_window_rate", 2, 0.5), pickup_s=0.0, curve=None, send_lag_s=SEND_LAG_S):
    """Run the latest_only loop over the sequence. Returns a result dict (fired False when the frames run out).
    The client takes the newest captured frame when it is free and the frame leaves send_lag_s later (serialisation)."""
    t, tr = seq["t"], Trigger(*trigger)
    free, last = t[0], -1                    # time the client may send again, last captured index sent
    n = 0
    while True:
        j = int(np.searchsorted(t, free, "right")) - 1
        if j <= last:
            j = last + 1
        if j >= len(t):
            return {"fired": False, "n_requests": n}
        send = max(free, t[j]) + send_lag_s
        last = j
        try:
            u, s = _pull(up, send), next(service)
            done = send + u + s
            dn = _pull(down, done)
        except StopIteration:
            return {"fired": False, "n_requests": n}
        n += 1
        if tr.update(t[j], bool(seq["hit"][j]), j, now=done):
            break
        free = done + dn
    rx = done + dn
    hits = tr.hit_ids()
    res = {"fired": True, "n_requests": n, "fire_cap_idx": int(seq["ids"][j]), "first_det_cap_idx": int(seq["ids"][min(hits)]),
           "reply_rx_s": rx, "t_first_det_to_rx_s": rx - t[min(hits)],
           "phantom_nomatch": PH.phantom_flags(hits, dict(enumerate(seq["true_hit"])))["phantom_nomatch"]}
    if seq["kind"] == "A":
        res["dist_at_capture_m"] = float(seq["dist"][j])
        res["dist_at_reply_m"] = float(np.interp(rx, t, seq["dist"]))
        return res
    tb = rx + pickup_s
    tt, gap, spd = seq["traj"]
    v = float(spd[-1])
    g = float(np.interp(tb, tt, gap)) if tb <= tt[-1] else float(gap[-1] - v * (tb - tt[-1]))
    res.update({"brake_rx_s": tb, "gap_at_brake_m": g, "speed_at_brake_mps": float(np.interp(tb, tt, spd)) if tb <= tt[-1] else v})
    if curve is not None:
        res["brake_dist_m"] = curve(res["speed_at_brake_mps"])
        res["stop_gap_m"] = g - res["brake_dist_m"]
        res["collided"] = res["stop_gap_m"] < 0
    return res


def recorded_check(d, curve, pickup_s=None):
    """Replay run d from its own recorded delays and compare with what the run logged."""
    seq = (load_sb if os.path.exists(os.path.join(d, "ticks_raw.csv")) else load_sa)(d)
    m = seq["meta"]
    trig = (m.get("trigger", "frames_3"), m.get("trigger_k", 3), m.get("trigger_window_s", 0.5))
    if seq["kind"] == "A":
        trig = ("frames_3", 3, 0.5)
    log = seq["logged"]
    pk = log.get("pickup_s") if pickup_s is None else pickup_s
    r = replay(seq, *sources(seq, "recorded"), trigger=trig, pickup_s=pk or 0.0, curve=curve,
               send_lag_s=log.get("send_lag_s", SEND_LAG_S))
    return seq, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--make-curve", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--curve")
    ap.add_argument("--mode", default="recorded", choices=("recorded", "sampled"))
    ap.add_argument("--latency-file")
    ap.add_argument("--overhead-ms", type=float, default=13.0)
    ap.add_argument("--trace")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trigger", help="default time_window_rate (frames_3 for Class A)")
    ap.add_argument("--k", type=int)
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--pickup-s", type=float, default=0.0)
    ap.add_argument("--send-lag-s", type=float, default=SEND_LAG_S)
    a = ap.parse_args()
    if a.make_curve:
        rows = curve_rows([x for p in a.run_dirs for x in sorted(glob.glob(p))])
        with open(a.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["speed_mps", "brake_dist_m"])
            w.writerows(("%.3f" % s, "%.3f" % b) for s, b in rows)
        print(len(rows), "runs")
        return
    curve = load_curve(a.curve) if a.curve else None
    for d in a.run_dirs:
        seq = (load_sb if os.path.exists(os.path.join(d, "ticks_raw.csv")) else load_sa)(d)
        r = replay(seq, *sources(seq, a.mode, a.latency_file, a.trace, a.seed, a.overhead_ms),
                   trigger=(a.trigger or ("frames_3" if seq["kind"] == "A" else "time_window_rate"),
                            a.k or (3 if seq["kind"] == "A" else 2), a.window_s), pickup_s=a.pickup_s, curve=curve, send_lag_s=a.send_lag_s)
        print(os.path.basename(d.rstrip("/")), json.dumps(r, default=float))


if __name__ == "__main__":
    main()
