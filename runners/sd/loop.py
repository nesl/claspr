"""SD run loop over an Env (KinEnv for CPU tests, CarlaEnv for live runs): driver + arbiter + ticks.csv + episode metrics."""
import collections
import csv
import json
import os
import time

from runners.sd.driver import SDDriver, bumper_gap
from runners.sd.phases import PhaseInputs
from runners.trigger import Trigger

TICK_COLS = ["sim_time", "wall_time", "frame_id", "ego_y", "ego_speed", "gap_m", "gap_obstacle_m", "tgt_speed", "watch_dist_m",
             "throttle", "brake", "stage", "zone", "phase", "rung", "placement", "action", "hazard_hit", "triggered"]
EXTRA_COLS = ["target_dist_m", "det_any", "gap_ctrl_m", "net_profile", "rtt_obs_p50", "rtt_obs_p90", "rtt_applied_ms"]   # only with a scene flag / network schedule
TARGETS = {"car", "truck", "bus", "motorcycle", "bicycle", "person"}


def detections_hazard(dets, roi=(300, 500), conf=0.3):
    return any(d["cls"] in TARGETS and roi[0] <= (d["x1"] + d["x2"]) / 2 <= roi[1] and d["conf"] > conf for d in dets or [])


def run_loop(cfg, env, arbiter, out_dir, dt=0.1, realtime=False, max_steps=100000, coupled=False, trigger=None,
             hazard_fn=None, net_emu=None, net_obs=None, cond=None):
    """coupled=True: hazard flag and brake trigger come from the served detections (reply['detections']);
    the in-lane gap given to the phase detector stays ground truth (stand-in for a range sensor).
    Additive options (default off, logs unchanged): cfg["scene_flags"] (e.g. follow_perception: the follower acts on the leader position of the
    last frame whose served detections contain it), net_emu/net_obs (dynamic network, runners/sd/netsched.py)."""
    os.makedirs(out_dir, exist_ok=True)
    drv = SDDriver(cfg, env)
    det_cfg = cfg.get("detector", {})
    roi = tuple(det_cfg.get("roi_center_x_px", (300, 500)))
    conf = det_cfg.get("conf", 0.3)
    trig = trigger or Trigger("time_window", 2, 0.5)
    fh = open(os.path.join(out_dir, "ticks.csv"), "w", newline="")
    flags = cfg.get("scene_flags") or {}
    extra = bool(flags) or net_emu is not None or cond is not None
    w = csv.DictWriter(fh, TICK_COLS + (EXTRA_COLS if extra else []) + (cond.COLS if cond is not None else []))
    net0 = arbiter.net
    perc_leader = None
    lead_hist = collections.deque()
    det_any_last = False
    w.writeheader()
    obs = env.obs()
    thr = brk = 0.0
    rows = []
    hazard_last = False
    triggered = False
    trigger_info = None
    t_wall0 = time.time()
    min_gap = None
    for i in range(max_steps):
        t = obs["t"]
        if net_emu is not None:
            net_emu.update(drv.s.stage, t)
            net_obs.maybe_probe(t, net_emu)
            arbiter.set_network(net_obs.state(t))
        if cond is not None:                   # runners/sd/conditions.py: edge_contention / fog (the arbiter only sees observed latency)
            cond.update(env, drv.s.stage, t)
            arbiter.set_network(cond.adjust(net0, t))
        gap, tv, kind = drv.nearest_in_lane(obs)
        gob = None if obs["obstacle"] is None else bumper_gap(obs["ego_y"], obs["obstacle"], "obstacle")
        if gob is not None and (min_gap is None or gob < min_gap):
            min_gap = gob
        wd = drv.watch_distance(obs)
        if hazard_fn:
            hazard = hazard_fn(obs, gap)
        elif coupled:
            hazard = hazard_last
        else:
            hazard = gap is not None and gap < 80.0
        x = PhaseInputs(t=t, ego_speed=obs["ego_speed"], gap_m=gap, target_speed=tv,
                        n_dets=int(hazard), hazard_in_roi=bool(hazard), brake_cmd=brk,
                        ctx={"zone": drv.zone, "watch_dist_m": wd})
        row = arbiter.step(x, now=t, frame=obs["frame"], frame_id=i, wall=time.time())
        rep = arbiter.last_reply
        hit = False
        det_any = False
        if coupled and rep is not None and "detections" in rep:
            hit = detections_hazard(rep["detections"], roi, conf)
            hazard_last = hit
            det_any = any(d["cls"] in TARGETS and d["conf"] > conf for d in rep["detections"] or [])
            if net_obs is not None and row.get("actual_ms") not in (None, "") and "server_processing_time" in rep:
                pl = arbiter.table.placements.get(row["placement"])
                if pl is not None and pl.link == "remote":
                    net_obs.observe_rtt(t, float(row["actual_ms"]) - 1000.0 * rep["server_processing_time"])
            if cond is not None:
                cond.observe_reply(t, row, rep, arbiter)
            if not triggered and drv.s.stage == "cruise" and t - drv.s.t_stage >= 0.8 and trig.update(t, hit, i):   # arm 0.8 s after the leader is gone (older frames still show it)
                triggered = True
                trigger_info = {"t": t, "frame_id": i, "gap_obstacle_m": gob, "ego_speed": obs["ego_speed"]}
        obs_ctrl = obs
        if flags.get("follow_perception") and obs["leader"] is not None:
            lead_hist.append((t, obs["leader"]))
            if hit or perc_leader is None:
                # the measurement is as old as the time the answer took (capture -> result): leader position at t - actual latency
                age = (float(row["actual_ms"]) / 1000.0) if row.get("actual_ms") not in (None, "") else 0.0
                old = [lh for lh in lead_hist if lh[0] <= t - age]
                perc_leader = old[-1][1] if old else lead_hist[0][1]
            while len(lead_hist) > 100:
                lead_hist.popleft()
            obs_ctrl = dict(obs, leader=perc_leader)         # stale leader position when the frame carried no detection of it
        thr, brk, done = drv.update(obs_ctrl, row["phase"], triggered=triggered, coupled=coupled)
        rec = {"sim_time": t, "wall_time": row["wall_time"], "frame_id": i, "ego_y": obs["ego_y"],
               "ego_speed": obs["ego_speed"], "gap_m": gap, "gap_obstacle_m": gob, "tgt_speed": tv, "watch_dist_m": wd,
               "throttle": thr, "brake": brk, "stage": drv.s.stage, "zone": drv.zone, "phase": row["phase"],
               "rung": row["rung"], "placement": row["placement"], "action": row["action"],
               "hazard_hit": int(hit), "triggered": int(triggered)}
        if extra:
            tg = obs.get("target")
            rec.update({"target_dist_m": None if tg is None else obs["ego_y"] - tg[0],
                        "det_any": int(det_any), "gap_ctrl_m": None if obs_ctrl is obs or obs_ctrl["leader"] is None
                        else bumper_gap(obs["ego_y"], obs_ctrl["leader"][0], "leader"),
                        "net_profile": net_emu.profile if net_emu else "", "rtt_applied_ms": net_emu.last_rtt if net_emu else None,
                        "rtt_obs_p50": net_obs.state(t).rtt_p50_ms if net_obs else None,
                        "rtt_obs_p90": net_obs.state(t).rtt_p90_ms if net_obs else None})
        if cond is not None:
            rec.update(cond.fields(t))
        w.writerow({k: ("" if v is None else v) for k, v in rec.items()})
        rows.append(rec)
        if done:
            break
        if realtime:
            time.sleep(max(0.0, dt - (time.time() - t_wall0 - i * dt)))
        obs = env.step(dt, thr, brk)
    fh.close()
    arbiter.log and arbiter.log.close()
    ev = {"stages": drv.events, "phase_history": arbiter.det.history,
          "switches": [e.as_row() for e in arbiter.mgr.events], "steps": len(rows), "coupled": coupled,
          "trigger": trigger_info, "min_gap_obstacle_m": min_gap}
    json.dump(ev, open(os.path.join(out_dir, "events.json"), "w"), indent=1, default=str)
    return rows, ev
