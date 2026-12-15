"""SD run loop over an Env (KinEnv for CPU tests, CarlaEnv for live runs): driver + arbiter + ticks.csv + episode metrics."""
import csv
import json
import os
import time

from runners.sd.driver import SDDriver, bumper_gap
from runners.sd.phases import PhaseInputs
from runners.trigger import Trigger

TICK_COLS = ["sim_time", "wall_time", "frame_id", "ego_y", "ego_speed", "gap_m", "gap_obstacle_m", "tgt_speed", "watch_dist_m",
             "throttle", "brake", "stage", "zone", "phase", "rung", "placement", "action", "hazard_hit", "triggered"]
TARGETS = {"car", "truck", "bus", "motorcycle", "bicycle", "person"}


def detections_hazard(dets, roi=(300, 500), conf=0.3):
    return any(d["cls"] in TARGETS and roi[0] <= (d["x1"] + d["x2"]) / 2 <= roi[1] and d["conf"] > conf for d in dets or [])


def run_loop(cfg, env, arbiter, out_dir, dt=0.1, realtime=False, max_steps=100000, coupled=False, trigger=None,
             hazard_fn=None):
    """coupled=True: hazard flag and brake trigger come from the served detections (reply['detections']);
    the in-lane gap given to the phase detector stays ground truth (stand-in for a range sensor)."""
    os.makedirs(out_dir, exist_ok=True)
    drv = SDDriver(cfg, env)
    det_cfg = cfg.get("detector", {})
    roi = tuple(det_cfg.get("roi_center_x_px", (300, 500)))
    conf = det_cfg.get("conf", 0.3)
    trig = trigger or Trigger("time_window", 2, 0.5)
    fh = open(os.path.join(out_dir, "ticks.csv"), "w", newline="")
    w = csv.DictWriter(fh, TICK_COLS)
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
        if coupled and rep is not None and "detections" in rep:
            hit = detections_hazard(rep["detections"], roi, conf)
            hazard_last = hit
            if not triggered and drv.s.stage == "cruise" and t - drv.s.t_stage >= 0.8 and trig.update(t, hit, i):   # arm 0.8 s after the leader is gone (older frames still show it)
                triggered = True
                trigger_info = {"t": t, "frame_id": i, "gap_obstacle_m": gob, "ego_speed": obs["ego_speed"]}
        thr, brk, done = drv.update(obs, row["phase"], triggered=triggered, coupled=coupled)
        rec = {"sim_time": t, "wall_time": row["wall_time"], "frame_id": i, "ego_y": obs["ego_y"],
               "ego_speed": obs["ego_speed"], "gap_m": gap, "gap_obstacle_m": gob, "tgt_speed": tv, "watch_dist_m": wd,
               "throttle": thr, "brake": brk, "stage": drv.s.stage, "zone": drv.zone, "phase": row["phase"],
               "rung": row["rung"], "placement": row["placement"], "action": row["action"],
               "hazard_hit": int(hit), "triggered": int(triggered)}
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
