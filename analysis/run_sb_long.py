"""SB_long batch driver: 5 rungs x 3 reps on the edge placement (model on the A6000, no network), 40 mph car.

    python -m analysis.run_sb_long [--reps 3] [--port 2700] [--server-port 10700] [--stop-after 14:45]

Rep-major order (rung order inside a rep fixed), frames saved for rep 1 only. Every run executes under
`flock -x /tmp/claspr_a6000.lock` including CARLA readiness and model-server start-up. A failed run is retried
(CARLA restarted) up to 3 times; completed runs (summary.json present) are skipped, so the driver can be restarted.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from analysis.run_screen import ensure_carla
from analysis.run_screen import ROOT, LOCK
import signal

RUNGS = ["yolo11x", "yoloworld", "gdino_tiny", "gdino_base", "qwen7b_decision"]
LABEL = "long1"
RUN_CAP_S = 80          # 400 m at 40 mph is about 25 s of sim time plus acceleration and braking


def run_id(model, rep):
    return "SB_long_edge_a6000_%s_40mph_car_none_rep%d_%s" % (model, rep, LABEL)


def build(reps):
    return [{"model": m, "rep": r, "seed": 1000 + r, "save_frames": r == 1} for r in range(1, reps + 1) for m in RUNGS]


def run_cmd(r, py, out_root, port, server_port):
    cmd = [py, "-m", "runners.run_experiment", "--scenario", "SB_long", "--tier", "edge_a6000", "--model", r["model"],
           "--network", "none", "--speed-mph", "40", "--obstacle", "car", "--rep", str(r["rep"]),
           "--seed", str(r["seed"]), "--label", LABEL, "--send-policy", "latest_only", "--camera-fps", "10",
           "--warmup", "10", "--vehicle", "audi.tt", "--carla-port", str(port), "--server-port", str(server_port),
           "--timeout-s", str(RUN_CAP_S), "--out-root", out_root]
    if r["save_frames"]:
        cmd.append("--save-frames")
    return cmd


def exec_one(spec_json, state_path):
    spec = json.loads(spec_json)
    r, port = spec["run"], spec["port"]
    st = json.load(open(state_path)) if os.path.exists(state_path) else {"since_restart": 0}
    force = spec["force_restart"] or st["since_restart"] >= spec["restart_every"]
    if not ensure_carla(port, force):
        print("CARLA_NOT_READY", flush=True)
        return 3
    st["since_restart"] = 0 if force else st["since_restart"]
    st["since_restart"] += 1
    json.dump(st, open(state_path, "w"))
    p = subprocess.Popen(run_cmd(r, sys.executable, spec["out_root"], port, spec["server_port"]), cwd=ROOT,
                         start_new_session=True)
    try:
        return p.wait(timeout=spec["timeout"])
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        return 124


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port", type=int, default=2700)
    ap.add_argument("--server-port", type=int, default=10700)
    ap.add_argument("--restart-every", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--only", default=None, help="comma list of rungs")
    ap.add_argument("--stop-after", default="14:45", help="HH:MM local time: do not start runs after this")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--state", default="/tmp/claspr_sbl_carla_state.json")
    ap.add_argument("--exec-one", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.exec_one:
        sys.exit(exec_one(a.exec_one, a.state))
    runs = build(a.reps)
    if a.only:
        runs = [r for r in runs if r["model"] in a.only.split(",")]
    sb = os.path.join(a.out_root, "SB_long")
    os.makedirs(sb, exist_ok=True)
    for i, r in enumerate(runs):
        rid = run_id(r["model"], r["rep"])
        if a.dry_run:
            print(rid, "frames" if r["save_frames"] else "")
            continue
        if os.path.exists(os.path.join(sb, rid, "summary.json")):
            continue
        if time.strftime("%H:%M") >= a.stop_after and time.strftime("%H:%M") < "18:00":
            print("stop time reached; not starting new runs", flush=True)
            break
        ok = False
        for attempt in range(1, a.retries + 1):
            shutil.rmtree(os.path.join(sb, rid), ignore_errors=True)
            shutil.rmtree(os.path.join(a.out_root, "frames", rid), ignore_errors=True)
            spec = {"run": r, "port": a.port, "server_port": a.server_port, "out_root": a.out_root,
                    "timeout": 1500, "restart_every": a.restart_every, "force_restart": attempt > 1}
            t0 = time.time()
            rc = subprocess.call(["flock", "-x", LOCK, sys.executable, "-m", "analysis.run_sb_long", "--exec-one",
                                  json.dumps(spec), "--state", a.state], cwd=ROOT)
            good = rc == 0 and os.path.exists(os.path.join(sb, rid, "summary.json"))
            print("%s [%d/%d] %s attempt %d rc=%d %.0fs %s" % (time.strftime("%H:%M:%S"), i + 1, len(runs), rid, attempt,
                                                               rc, time.time() - t0, "OK" if good else "FAIL"), flush=True)
            if good:
                ok = True
                break
        if not ok:
            json.dump({"run": r, "run_id": rid}, open(os.path.join(sb, "failed_%s.json" % rid), "w"))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
