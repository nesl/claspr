"""SD run loop over an Env (KinEnv for CPU tests, CarlaEnv for live runs): driver + arbiter + ticks.csv."""
import csv
import json
import os
import time

from runners.sd.driver import SDDriver, bumper_gap
from runners.sd.phases import PhaseInputs

TICK_COLS = ["sim_time", "wall_time", "frame_id", "ego_y", "ego_speed", "gap_m", "tgt_speed", "watch_dist_m",
             "throttle", "brake", "stage", "zone", "phase", "rung", "placement", "action"]


def run_loop(cfg, env, arbiter, out_dir, dt=0.1, realtime=False, max_steps=100000, hazard_fn=None):
    os.makedirs(out_dir, exist_ok=True)
    drv = SDDriver(cfg, env)
    fh = open(os.path.join(out_dir, "ticks.csv"), "w", newline="")
    w = csv.DictWriter(fh, TICK_COLS)
    w.writeheader()
    obs = env.obs()
    thr = brk = 0.0
    phase = None
    rows = []
    t_wall0 = time.time()
    for i in range(max_steps):
        t = obs["t"]
        gap, tv, kind = drv.nearest_in_lane(obs)
        wd = drv.watch_distance(obs)
        hazard = hazard_fn(obs, gap) if hazard_fn else (gap is not None and gap < 80.0)
        x = PhaseInputs(t=t, ego_speed=obs["ego_speed"], gap_m=gap, target_speed=tv,
                        n_dets=int(hazard), hazard_in_roi=bool(hazard), brake_cmd=brk,
                        ctx={"zone": drv.zone, "watch_dist_m": wd})
        row = arbiter.step(x, now=t, frame=obs["frame"], frame_id=i, wall=time.time())
        phase = row["phase"]
        thr, brk, done = drv.update(obs, phase)
        rec = {"sim_time": t, "wall_time": row["wall_time"], "frame_id": i, "ego_y": obs["ego_y"],
               "ego_speed": obs["ego_speed"], "gap_m": gap, "tgt_speed": tv, "watch_dist_m": wd,
               "throttle": thr, "brake": brk, "stage": drv.s.stage, "zone": drv.zone, "phase": phase,
               "rung": row["rung"], "placement": row["placement"], "action": row["action"]}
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
          "switches": [e.as_row() for e in arbiter.mgr.events], "steps": len(rows)}
    json.dump(ev, open(os.path.join(out_dir, "events.json"), "w"), indent=1, default=str)
    return rows, ev
