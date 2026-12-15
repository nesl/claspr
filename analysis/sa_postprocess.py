"""Class A post-processing: detection events, speed estimate, per-frame logs, summary, video.

Reads results/SA/<run>/{frames.csv, server_frames.csv, ticks.csv, client_events.json, run_meta.json}
and writes events.json, speed_est.csv, summary.json, video.mp4.
"""
import csv
import json
import os

import numpy as np

from runners.sa.geom import Camera, SpeedWindow, ground_point, iou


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


def _stats(xs):
    xs = np.array([x for x in xs if x is not None and np.isfinite(x)], float)
    if not xs.size:
        return {"n": 0}
    return {"n": int(xs.size), "mean": float(xs.mean()), "p50": float(np.percentile(xs, 50)),
            "p90": float(np.percentile(xs, 90)), "p99": float(np.percentile(xs, 99)), "max": float(xs.max())}


def match_frames(frames, srv, det_cfg):
    """Per processed frame (sent_id >= 0): best car detection by IoU with the GT projected box."""
    out = []
    for fr in frames:
        sid = fr.get("sent_id", "-1")
        if sid in ("", "-1") or int(sid) not in srv:
            continue
        sid = int(sid)
        dets = [d for d in json.loads(srv[sid]["detections"]) if d["conf"] >= det_cfg["conf"]]
        gt = [_f(fr.get(k)) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")]
        best, best_iou = None, 0.0
        if None not in gt:
            for d in dets:
                v = iou(gt, (d["x1"], d["y1"], d["x2"], d["y2"]))
                if v > best_iou:
                    best, best_iou = d, v
        matched = best is not None and best_iou >= det_cfg["iou_gt"]
        out.append({"fr": fr, "sid": sid, "dets": dets, "best": best if matched else None, "iou": best_iou if matched else best_iou,
                    "matched": matched})
    return out


def postprocess(out, scn, video_every=5):
    frames = _read(os.path.join(out, "frames.csv"))
    srv = {int(r["frame_id"]): r for r in _read(os.path.join(out, "server_frames.csv"))}
    ticks = _read(os.path.join(out, "ticks.csv"))
    ev = json.load(open(os.path.join(out, "client_events.json")))
    meta = json.load(open(os.path.join(out, "run_meta.json"))) if os.path.exists(os.path.join(out, "run_meta.json")) else {}
    det_cfg, sp = scn["detector"], scn["speed"]
    summary = {"run_id": meta.get("run_id"), "tier": meta.get("tier"), "rep": meta.get("rep"),
               "end_reason": ev.get("end", {}).get("reason")}

    proc = match_frames(frames, srv, det_cfg)
    events = {}

    def ev_row(p):
        fr = p["fr"]
        return {"frame_id": p["sid"], "sensor_frame": int(fr["frame"]), "sim_time": _f(fr["capture_sim"]),
                "capture_wall": _f(fr["capture_wall"]), "dist_centre": _f(fr.get("dist_centre")),
                "dist_surface": _f(fr.get("dist_surface")), "tgt_x": _f(fr.get("tgt_x")),
                "dist_centre_at_reply": _f(fr.get("dist_centre_at_reply")),
                "dist_surface_at_reply": _f(fr.get("dist_surface_at_reply")),
                "iou": p["iou"], "conf": p["best"]["conf"] if p["best"] else None,
                "e2e_ms": _f(fr.get("e2e_ms"))}

    first_i = next((i for i, p in enumerate(proc) if p["matched"]), None)
    if first_i is not None:
        events["first_detection"] = ev_row(proc[first_i])
    n = det_cfg["confirm_frames"]
    for i in range(len(proc) - n + 1):
        if all(p["matched"] for p in proc[i:i + n]):
            events["confirmed_detection"] = ev_row(proc[i + n - 1])    # frame completing the streak
            events["confirmed_detection"]["streak_start_frame_id"] = proc[i]["sid"]
            events["confirmed_detection"]["streak_start_dist_centre"] = _f(proc[i]["fr"].get("dist_centre"))
            events["confirmed_detection"]["streak_start_dist_surface"] = _f(proc[i]["fr"].get("dist_surface"))
            break
    events["run_start"] = ev.get("run_start")
    events["end"] = ev.get("end")
    json.dump(events, open(os.path.join(out, "events.json"), "w"), indent=1, default=str)

    # ---- speed estimate: only detections matching the GT box, after the first detection ------------
    rows = []
    win = SpeedWindow(sp["window"])
    win_gc = SpeedWindow(sp["window"])
    win_gm = SpeedWindow(sp["window"])      # plane = road mesh surface (world.ground_projection)
    win_gg = SpeedWindow(sp["window"])      # plane = GT bbox bottom z of the frame
    bb = meta.get("target_bbox_extent_offset")
    bb_bottom_off = (bb[3][2] - bb[2]) if bb else 0.0     # bbox bottom relative to the actor origin
    gz_map = sp.get("ground_z_mesh", 0.22)
    cam = Camera.from_cfg(scn["camera"])
    gz = sp.get("ground_z", 0.0)
    first_t = events["first_detection"]["sim_time"] if "first_detection" in events else None
    if first_i is not None:
        for p in proc[first_i:]:
            fr = p["fr"]
            est = None
            pos = (None, None, None)
            if p["matched"] and p["best"]["depth_m"] is not None:
                b = p["best"]
                pos = (b["wx"], b["wy"], b["wz"])
                est = win.add(_f(fr["capture_sim"]), pos)
            true_v = _f(fr.get("tgt_speed"))
            est_gc, gpos = None, (None, None, None)
            if p["matched"]:
                b = p["best"]
                gp = ground_point(cam, (b["x1"] + b["x2"]) / 2.0, b["y2"], gz)
                if gp is not None:
                    gpos = tuple(float(x) for x in gp)
                    est_gc = win_gc.add(_f(fr["capture_sim"]), gpos)
            est_gm = est_gg = None
            if p["matched"]:
                b = p["best"]
                uu, vv = (b["x1"] + b["x2"]) / 2.0, b["y2"]
                gpm = ground_point(cam, uu, vv, gz_map)
                if gpm is not None:
                    est_gm = win_gm.add(_f(fr["capture_sim"]), tuple(float(x) for x in gpm))
                gzg = _f(fr.get("tgt_z"))
                gpg = ground_point(cam, uu, vv, gzg + bb_bottom_off) if gzg is not None else None
                if gpg is not None:
                    est_gg = win_gg.add(_f(fr["capture_sim"]), tuple(float(x) for x in gpg))
            rows.append({"frame_id": p["sid"], "sim_time": _f(fr["capture_sim"]),
                         "t_since_first_s": _f(fr["capture_sim"]) - first_t, "matched": int(p["matched"]),
                         "n_window": len(win.t), "est_speed": est, "true_speed": true_v,
                         "error": None if est is None else est - true_v,
                         "dist_centre": _f(fr.get("dist_centre")), "dist_surface": _f(fr.get("dist_surface")),
                         "depth_m": p["best"]["depth_m"] if p["best"] else None,
                         "est_x": pos[0], "est_y": pos[1], "est_z": pos[2],
                         "tgt_x": _f(fr.get("tgt_x")), "tgt_y": _f(fr.get("tgt_y")), "tgt_z": _f(fr.get("tgt_z")),
                         "est_speed_gc": est_gc, "error_gc": None if est_gc is None else est_gc - true_v,
                         "est_speed_gm": est_gm, "error_gm": None if est_gm is None else est_gm - true_v,
                         "est_speed_gg": est_gg, "error_gg": None if est_gg is None else est_gg - true_v,
                         "gc_x": gpos[0], "gc_y": gpos[1], "gc_z": gpos[2],
                         "est_speed_online": _f(srv[p["sid"]].get("est_speed_online"))})
    cols = ["frame_id", "sim_time", "t_since_first_s", "matched", "n_window", "est_speed", "true_speed", "error",
            "dist_centre", "dist_surface", "depth_m", "est_x", "est_y", "est_z", "tgt_x", "tgt_y", "tgt_z",
            "est_speed_gc", "error_gc", "est_speed_gm", "error_gm", "est_speed_gg", "error_gg", "gc_x", "gc_y", "gc_z", "est_speed_online"]
    with open(os.path.join(out, "speed_est.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    errs = [r["error"] for r in rows if r["error"] is not None]
    summary["speed"] = {"n_est": len(errs), "mae": float(np.mean(np.abs(errs))) if errs else None,
                        "bias": float(np.mean(errs)) if errs else None,
                        "rmse": float(np.sqrt(np.mean(np.square(errs)))) if errs else None}

    egc = [r["error_gc"] for r in rows if r["error_gc"] is not None]
    summary["speed_gc"] = {"n_est": len(egc), "mae": float(np.mean(np.abs(egc))) if egc else None,
                           "bias": float(np.mean(egc)) if egc else None,
                           "rmse": float(np.sqrt(np.mean(np.square(egc)))) if egc else None}

    for key, ek in (("speed_gc_mesh", "error_gm"), ("speed_gc_gtbottom", "error_gg")):
        e_ = [r[ek] for r in rows if r[ek] is not None]
        summary[key] = {"n_est": len(e_), "mae": float(np.mean(np.abs(e_))) if e_ else None,
                        "bias": float(np.mean(e_)) if e_ else None,
                        "rmse": float(np.sqrt(np.mean(np.square(e_)))) if e_ else None}

    # ---- detection summary ------------------------------------------------------------------------
    for k in ("first_detection", "confirmed_detection"):
        if k in events:
            summary[k] = {x: events[k].get(x) for x in ("dist_centre", "dist_surface", "dist_centre_at_reply",
                                                         "dist_surface_at_reply", "sim_time", "frame_id")}
    summary["n_processed"] = len(proc)
    summary["n_matched"] = int(sum(p["matched"] for p in proc))

    # ---- ground-truth speed enforcement (client ticks) ----------------------------------------------
    cmd = scn["target"]["speed_mps"]
    sv = [_f(t["target_speed_gt"]) for t in ticks]
    # ticks repeat a snapshot until the next one arrives; deduplicate by snapshot frame
    seen, gt_speeds = set(), []
    for t in ticks:
        sf = t["snap_frame"]
        if sf not in seen:
            seen.add(sf)
            gt_speeds.append(_f(t["target_speed_gt"]))
    # the first two snapshots precede the first applied velocity (ramp-in) and are excluded
    gt_speeds = gt_speeds[2:]
    t_first = _f(ticks[0]["sim_time"]) if ticks else 0.0
    dev = np.array([abs(v - cmd) for v in gt_speeds if v is not None])
    summary["speed_enforcement"] = {
        "client_iterations": len(ticks), "snapshots": len(gt_speeds),
        "mean_abs_dev_mps": float(dev.mean()) if dev.size else None,
        "max_abs_dev_mps": float(dev.max()) if dev.size else None,
        "mean_speed_mps": float(np.mean([v for v in gt_speeds if v is not None])) if dev.size else None,
        "frac_within_0p1": float((dev <= 0.1).mean()) if dev.size else None}
    # per-frame dev (sensor frames)
    fdev = [abs(_f(f["tgt_speed"]) - cmd) for f in frames
            if _f(f.get("tgt_speed")) is not None and _f(f["capture_sim"]) >= t_first + 0.15]
    summary["speed_enforcement"]["frame_mean_abs_dev_mps"] = float(np.mean(fdev)) if fdev else None
    summary["speed_enforcement"]["frame_max_abs_dev_mps"] = float(np.max(fdev)) if fdev else None
    iters = [_f(t["iter_dt_ms"]) for t in ticks]
    summary["client_iter_dt_ms"] = _stats(iters)

    # ---- latency / throughput / real-time ratio -------------------------------------------------------
    sent = [f for f in frames if f.get("sent_id") not in ("", "-1")]
    e2e = [_f(f.get("e2e_ms")) for f in sent]
    srvms = [_f(srv[int(f["sent_id"])]["total_ms"]) for f in sent if int(f["sent_id"]) in srv]
    infer = [_f(srv[int(f["sent_id"])]["infer_ms"]) for f in sent if int(f["sent_id"]) in srv]
    summary["latency_e2e_ms"] = _stats(e2e)
    summary["latency_server_ms"] = _stats(srvms)
    summary["latency_infer_ms"] = _stats(infer)
    summary["serialise_ms"] = _stats([_f(f.get("serialise_ms")) for f in sent])
    summary["age_at_send_ms"] = _stats([_f(f.get("age_at_send_ms")) for f in sent])
    summary["pairing"] = ev.get("pairing")
    summary["sent_pairs_identical_frac"] = (float(np.mean([int(f.get("pair_identical") or 0) for f in sent]))
                                            if sent else None)
    sw = [_f(f["send_wall"]) for f in sent if _f(f.get("send_wall"))]
    if len(sw) > 1:
        summary["send_fps"] = (len(sw) - 1) / (max(sw) - min(sw))
    summary["frames"] = ev.get("frames")
    summary["captured_frames"] = len(frames)
    if ticks:
        d_sim = _f(ticks[-1]["sim_time"]) - _f(ticks[0]["sim_time"])
        d_wall = _f(ticks[-1]["wall_time"]) - _f(ticks[0]["wall_time"])
        summary["sim_wall_ratio"] = d_sim / d_wall if d_wall > 0 else None
        summary["sim_duration_s"] = d_sim
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)

    # ---- video: every Nth annotated frame with GT box and text ----------------------------------------
    try:
        import cv2
        det_dir = os.path.join(out, "server_detections")
        vw = None
        by_sid = {p["sid"]: p for p in proc}
        est_by = {r["frame_id"]: r for r in rows}
        for sid in sorted(by_sid):
            if sid % video_every:
                continue
            img = cv2.imread(os.path.join(det_dir, "frame_%05d.jpg" % sid))
            if img is None:
                continue
            fr = by_sid[sid]["fr"]
            g = [_f(fr.get(k)) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")]
            if None not in g:
                cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 255), 1)
            r = est_by.get(sid)
            txt = "f%d d=%.1fm v_true=%.1f" % (sid, _f(fr.get("dist_centre"), 0.0), _f(fr.get("tgt_speed"), 0.0))
            if r and r["est_speed"] is not None:
                txt += " v_est=%.1f" % r["est_speed"]
            cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if vw is None:
                h, w_ = img.shape[:2]
                vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w_, h))
            vw.write(img)
        if vw is not None:
            vw.release()
    except Exception as e:
        summary["video_error"] = str(e)
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    return summary
