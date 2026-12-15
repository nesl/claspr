"""Merge client/server logs of one SB run into the unified schema and compute summary metrics."""
import csv
import json
import os

import numpy as np

from runners.route import along_dist

MPH = 0.44704


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else None


def postprocess(out, scn, video_every=5):
    ticks = _read(os.path.join(out, "ticks.csv"))
    frames = {int(r["frame_id"]): r for r in _read(os.path.join(out, "frames.csv"))}
    srv = {int(r["frame_id"]): r for r in _read(os.path.join(out, "server_frames.csv"))}
    delays = _read(os.path.join(out, "delays.csv"))
    ev = json.load(open(os.path.join(out, "client_events.json")))
    meta = json.load(open(os.path.join(out, "run_meta.json"))) if os.path.exists(os.path.join(out, "run_meta.json")) else {}
    down = {}
    for d in delays:
        if d["direction"] == "down" and str(d["msg_id"]).lstrip("-").isdigit():   # acks are logged as ack<id>
            down[int(d["msg_id"])] = float(d["delay_ms"])

    # ---- events ------------------------------------------------------
    events = {"phases": []}
    if "speed_forced" in ev:
        events["phases"].append({"name": "speed_forced", **ev["speed_forced"]})
    br = ev.get("brake_received")
    trig = int(br["frame_id"]) if br and br.get("frame_id") is not None else None
    summary = {"run_id": meta.get("run_id"), "trigger": meta.get("trigger"), "end_reason": ev.get("end", {}).get("reason")}
    if trig is not None and trig in frames:
        fr = frames[trig]
        events["trigger_frame"] = {"frame_id": trig, "capture_wall": _f(fr["capture_wall"]),
                                   "capture_sim": _f(fr["capture_sim"]), "capture_y": _f(fr["capture_y"]),
                                   "send_rel": _f(fr["send_rel"])}
        # first detection = first frame of the consecutive-hit streak that ended at the trigger
        fd = trig
        th = srv.get(trig, {}).get("trigger_hit_frames")
        if th:
            fd = min(json.loads(th))              # earliest positive frame of the firing set
        else:                                     # older logs: streak of consecutive hits
            while (fd - 1) in srv and srv[fd - 1]["hit"] == "1":
                fd -= 1
        if fd in frames:
            events["first_detection"] = {"frame_id": fd, "capture_y": _f(frames[fd]["capture_y"]),
                                         "capture_wall": _f(frames[fd]["capture_wall"]),
                                         "capture_sim": _f(frames[fd]["capture_sim"]),
                                         "distance_m": along_dist(scn, _f(frames[fd].get("capture_x"), 0.0), _f(frames[fd]["capture_y"])),
                                         "detections": json.loads(srv[fd]["detections"]) if fd in srv else None}
            summary["first_detection_distance_m"] = events["first_detection"]["distance_m"]
        events["brake_received"] = {**br, "distance_m": along_dist(scn, br.get("x", 0.0), br["y"]),
                                    "e2e_latency_ms": (br["rel_time"] - _f(fr["send_rel"])) * 1000.0,
                                    "e2e_raw_ms": (br["t_server_reply_recv"] - _f(fr["send_wall"])) * 1000.0,
                                    "net_delay_down_ms": down.get(trig, 0.0)}
        summary["brake_received_distance_m"] = events["brake_received"]["distance_m"]
        summary["e2e_latency_ms_trigger"] = events["brake_received"]["e2e_latency_ms"]
        summary["server_processing_ms_trigger"] = br.get("server_processing_time", 0) * 1000.0
        summary["speed_mph_at_trigger"] = _f(fr["speed_mph"])
    if "stopped" in ev:
        events["stopped"] = {**ev["stopped"], "distance_m": along_dist(scn, ev["stopped"].get("x", 0.0), ev["stopped"]["y"])}
        summary["stop_distance_m"] = events["stopped"]["distance_m"]
    # ---- time-based metrics (independent of ego speed differences) -------
    fev = ev.get("frames", {})
    summary.update({"send_policy": fev.get("policy"), "camera_fps": fev.get("camera_fps"),
                    "frames_captured": fev.get("captured"), "frames_sent": fev.get("sent"),
                    "frames_dropped": fev.get("dropped")})
    ages = [_f(r.get("age_at_send_ms")) for r in frames.values() if r.get("age_at_send_ms") not in (None, "")]
    summary["frame_age_at_send_ms_p50"], summary["frame_age_at_send_ms_p90"] = _pct(ages, 50), _pct(ages, 90)
    if trig is not None and trig in frames:
        fr = frames[trig]
        summary["frame_age_at_actuation_ms"] = (br["wall_time"] - _f(fr["capture_wall"])) * 1000.0
        summary["ego_speed_mph_at_trigger_frame_send"] = _f(fr["speed_mph"])
        if "first_detection" in events:
            fd0 = events["first_detection"]
            summary["time_first_detection_to_brake_wall_s"] = br["wall_time"] - fd0["capture_wall"]
            summary["time_first_detection_to_brake_sim_s"] = br["sim_time"] - fd0["capture_sim"]
            summary["ego_speed_mph_at_first_detection"] = _f(frames[fd0["frame_id"]]["speed_mph"])
        prev = [r for r in ticks if _f(r["wall_time"]) <= br["wall_time"] and r["bumper_gap"] != ""]
        if prev:
            g, v = _f(prev[-1]["bumper_gap"]), _f(prev[-1]["ego_speed"])
            summary["bumper_gap_at_brake_m"] = g
            summary["ttc_at_brake_s"] = g / v if v and v > 0.1 else None
    # per-frame e2e: send (before the uplink delay) to the reply reaching the client (server reply time + downlink delay)
    down_f = {}
    for d in delays:
        if d["direction"] == "down":
            m = str(d["msg_id"])
            down_f[int(m[3:] if m.startswith("ack") else m)] = float(d["delay_ms"])
    e2e = [(_f(srv[i]["t_reply"]) - _f(frames[i]["send_wall"])) * 1000.0 + down_f.get(i, 0.0)
           for i in srv if i in frames]
    summary["e2e_ms_p50"], summary["e2e_ms_p90"] = _pct(e2e, 50), _pct(e2e, 90)
    # ---- applied network delays (one-way, ms) -----------------------------
    for dirn in ("up", "down"):
        dv = [float(d["delay_ms"]) for d in delays if d["direction"] == dirn]
        summary["delay_%s_n" % dirn] = len(dv)
        summary["delay_%s_ms_mean" % dirn] = float(np.mean(dv)) if dv else None
        summary["delay_%s_ms_p90" % dirn] = _pct(dv, 90) if dv else None
    # ---- safety: collision, impact speed, minimum gap, unsafe stop ----------------
    if "safety" in ev:
        summary.update(ev["safety"])
        events["collisions"] = ev.get("collisions", [])
    sm = os.path.join(out, "server_meta.json")
    if os.path.exists(sm):
        summary["warmup_ms"] = json.load(open(sm)).get("warmup_ms")
    json.dump(events, open(os.path.join(out, "events.json"), "w"), indent=1)

    # ---- per-frame statistics -----------------------------------------
    tot = [_f(r["total_ms"]) for r in srv.values()]
    inf = [_f(r["infer_ms"]) for r in srv.values()]
    pad = [_f(r["pad_ms"]) for r in srv.values()]
    summary.update({"n_frames_processed": len(srv), "server_total_ms_p50": _pct(tot, 50),
                    "server_total_ms_p90": _pct(tot, 90), "infer_ms_p50": _pct(inf, 50),
                    "infer_ms_p90": _pct(inf, 90), "pad_ms_mean": float(np.mean(pad)) if pad else None})
    first_frame = srv[min(srv)] if srv else None
    summary["server_first_frame_ms"] = _f(first_frame["total_ms"]) if first_frame else None
    sends = sorted(_f(r["send_wall"]) for r in frames.values())
    gaps = np.diff(sends) * 1000.0 if len(sends) > 1 else []
    summary["send_interval_ms_p50"] = _pct(gaps, 50)
    summary["send_fps"] = 1000.0 / summary["send_interval_ms_p50"] if summary["send_interval_ms_p50"] else None
    # e2e per frame is only defined by the reply; queueing shows in server t_recv - client send_wall
    # (the uplink delay applied by the delay line is subtracted: it is network, not queueing)
    q = [(_f(srv[i]["t_recv"]) - _f(frames[i]["send_wall"])) * 1000.0 - (_f(frames[i].get("net_delay_up_ms"), 0.0) or 0.0)
         for i in srv if i in frames]
    summary["server_queue_wait_ms_p50"] = _pct(q, 50)
    summary["server_queue_wait_ms_p90"] = _pct(q, 90)

    # ---- ticks: jerk, sim/wall ratio, merged schema --------------------
    sim = np.array([_f(r["sim_time"]) for r in ticks]); wall = np.array([_f(r["wall_time"]) for r in ticks])
    acc = np.array([_f(r["ego_accel"], 0.0) for r in ticks])
    if len(ticks) > 5:
        slope = float(np.polyfit(wall - wall[0], sim - sim[0], 1)[0])
        summary["sim_wall_ratio"] = slope
    idx = [0] + [i for i in range(1, len(ticks)) if sim[i] > sim[i - 1]]
    jerk = np.full(len(ticks), np.nan)
    for a_, b_ in zip(idx[:-1], idx[1:]):
        jerk[b_] = (acc[b_] - acc[a_]) / (sim[b_] - sim[a_])
    ctrl = np.array([_f(r["throttle"], 0.0) - _f(r["brake"], 0.0) for r in ticks])
    legacy = np.full(len(ticks), np.nan)
    for i in range(1, len(ticks)):
        dt = wall[i] - wall[i - 1]
        legacy[i] = abs(ctrl[i] - ctrl[i - 1]) / dt if dt > 0 else np.nan
    brk = [i for i, r in enumerate(ticks) if _f(r["brake"], 0.0) > 0]
    seg = [j for j in range(len(ticks)) if not np.isnan(jerk[j])]
    if seg:
        summary["jerk_mean_abs_m_s3"] = float(np.nanmean(np.abs(jerk[seg])))
        summary["jerk_max_abs_m_s3"] = float(np.nanmax(np.abs(jerk[seg])))
    if len(ticks) > 1:
        summary["ctrl_rate_legacy_mean"] = float(np.nanmean(legacy))
    cols = ["sim_time", "wall_time", "frame_id", "ego_x", "ego_y", "ego_z", "ego_yaw", "ego_speed", "ego_accel",
            "ego_jerk", "tgt_x", "tgt_y", "tgt_z", "tgt_speed", "bumper_gap", "detections", "perceived_dist",
            "perception_err", "throttle", "steer", "brake", "ctrl_rate_legacy", "infer_latency_ms", "pad_ms",
            "e2e_latency_ms", "net_delay_up_ms", "net_delay_down_ms", "tier", "model"]
    raw = os.path.join(out, "ticks.csv")
    os.replace(raw, os.path.join(out, "ticks_raw.csv"))
    with open(raw, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, r in enumerate(ticks):
            fid = int(r["frame_id"]) if r["frame_id"] != "" else -1
            s = srv.get(fid) if fid >= 0 else None
            f = frames.get(fid) if fid >= 0 else None
            w.writerow([r["sim_time"], r["wall_time"], r["frame_id"] if fid >= 0 else "", r["ego_x"], r["ego_y"],
                        r["ego_z"], r["ego_yaw"], r["ego_speed"], r["ego_accel"],
                        "" if np.isnan(jerk[i]) else "%.4f" % jerk[i], r["tgt_x"], r["tgt_y"], r["tgt_z"],
                        r["tgt_speed"], r["bumper_gap"], s["detections"] if s else "", "", "",
                        r["throttle"], r["steer"], r["brake"],
                        "" if np.isnan(legacy[i]) else "%.4f" % legacy[i],
                        s["infer_ms"] if s else "", s["pad_ms"] if s else "", "",
                        f["net_delay_up_ms"] if f else "", "", meta.get("tier", ""), meta.get("model", "")])

    # ---- video: every Nth annotated frame ------------------------------
    try:
        import cv2
        det_dir = os.path.join(out, "server_detections")
        imgs = [os.path.join(det_dir, "frame_%05d.jpg" % i) for i in sorted(srv) if i % video_every == 0]
        imgs = [p for p in imgs if os.path.exists(p)]
        if imgs:
            h, w_ = cv2.imread(imgs[0]).shape[:2]
            vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w_, h))
            for p in imgs:
                vw.write(cv2.imread(p))
            vw.release()
    except Exception as e:  # video is best-effort
        summary["video_error"] = str(e)

    # ---- phantom brake (rule A: a firing-set frame has no GT-matching detection), see analysis/phantom.py ----
    try:
        from analysis import phantom
        _m, _fr, ph = phantom.run_phantom(out)
        if ph:
            summary.update({"phantom_brake": ph["phantom_nomatch"], "phantom_n_fire_matched": ph["n_fire_matched"],
                            "phantom_n_fire_unmatched": ph["n_fire_unmatched"]})
    except Exception as e:                          # needs run_meta.json, frames.csv, server_frames.csv
        summary["phantom_error"] = str(e)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    return summary
