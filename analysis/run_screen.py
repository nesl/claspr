"""Stage-1 screen batch driver.

Matrix: speed {20,40,60} mph x obstacle {car, person} x config {device, cloud/none, cloud/wifi, cloud/5g}
x 5 reps (seed 1000 + rep), send_policy latest_only, camera 10 fps, warm-up 10, audi.tt.
Order: 40 mph car first (frames are saved for these, all 4 configs), then 20/60 mph car, then pedestrians.

    python -m analysis.run_screen [--reps 5] [--limit N] [--dry-run]

Every run executes under `flock -x /tmp/claspr_a6000.lock` including the CARLA readiness check (the lock
is shared with other tracks). A failed run is retried up to 3 times (CARLA is restarted before a retry);
after 3 failures a failed_<run_id>.json marker is written. Completed runs (summary.json present) are skipped,
so the driver can be restarted. CARLA (port 2100) is restarted every ~15 runs.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = "/tmp/claspr_a6000.lock"
LABEL = "screen2"      # screen1 = earlier frames_3 trigger runs (moved to results/_SB_screen_frames3_old)
CONFIGS = [  # (name, tier, model, network, pad_orin)
    ("device", "device_emul", "yolo11m", "none", True),
    ("cloud_none", "cloud_a6000", "yolo11x", "none", False),
    ("cloud_wifi", "cloud_a6000", "yolo11x", "wifi", False),
    ("cloud_5g", "cloud_a6000", "yolo11x", "5g", False),
]


def build_matrix(reps=5, speeds=(20, 40, 60)):
    runs = []

    def add(speed, obstacle):
        for rep in range(1, reps + 1):          # rep-major: all configs get early replicates
            for name, tier, model, net, pad in CONFIGS:
                runs.append({"speed": speed, "obstacle": obstacle, "rep": rep, "seed": 1000 + rep, "config": name,
                             "tier": tier, "model": model, "network": net, "pad": pad,
                             "save_frames": speed == 40 and obstacle == "car"})
    add(40, "car")
    for s in speeds:
        if s != 40:
            add(s, "car")
    for s in (40,) + tuple(x for x in speeds if x != 40):
        add(s, "person")
    return runs


def build_1b(reps=5):
    """Device YOLO11m (padded), 40 mph car: send-policy / trigger comparison, run before the screen."""
    runs = []
    for rep in range(1, reps + 1):
        for label, policy, trig in (("tw_latest", "latest_only", "time_window"), ("tw_fifo", "fifo_all", "time_window"),
                                    ("f3_latest", "latest_only", "frames_3")):
            runs.append({"speed": 40, "obstacle": "car", "rep": rep, "seed": 1000 + rep, "config": "device",
                         "tier": "device_emul", "model": "yolo11m", "network": "none", "pad": True,
                         "save_frames": False, "label": label, "policy": policy, "trigger": trig})
    return runs


def build_kval(reps=5):
    """Live validation of the offline k=2, W=0.5 s re-summary: 40 mph car, device and cloud/none (default trigger)."""
    runs = []
    for rep in range(1, reps + 1):
        for name, tier, model, net, pad in CONFIGS[:2]:
            runs.append({"speed": 40, "obstacle": "car", "rep": rep, "seed": 1000 + rep, "config": name, "tier": tier,
                         "model": model, "network": net, "pad": pad, "save_frames": False, "label": "k2w05"})
    return runs


FM_RUNGS = ["yoloworld", "gdino_tiny", "qwen3b_grounding"]
FM_SCEN = [(40, "car"), (20, "person"), (60, "car"), (30, "person")]
FM_PLACEMENTS = [("edge", "edge_a6000", "none"), ("cloud_wifi", "cloud_shared_a6000", "wifi"),
                 ("cloud_5g", "cloud_shared_a6000", "5g")]


def build_fm(reps=3):
    """FM rungs live in SB. device placement is NOT run (pending real Orin latency profiles; use --pad-file).
    Detectors: all 4 scenarios x edge/wifi/5g, rep-major. Qwen grounding (about 3 s/frame, never triggers with k=2, W=0.5 s):
    car 40 and person 20 only, edge + wifi, 1 rep with the default trigger and 1 rep with k=1; inserted after detector rep 1."""
    runs = []

    def det(rep):
        for speed, obst in FM_SCEN:
            for model in FM_RUNGS[:2]:
                for name, tier, net in FM_PLACEMENTS:
                    runs.append({"speed": speed, "obstacle": obst, "rep": rep, "seed": 1000 + rep, "config": name,
                                 "tier": tier, "model": model, "network": net, "pad": False, "save_frames": False,
                                 "label": "fm1", "timeout_s": 150})

    def qwen():
        # lowest priority, after all detector reps: car 40 mph, edge only, default trigger and the k=1 contrast
        for k in (1, None):
            r = {"speed": 40, "obstacle": "car", "rep": 1, "seed": 1001, "config": "edge", "tier": "edge_a6000", "model":
                 "qwen3b_grounding", "network": "none", "pad": False, "save_frames": False,
                 "label": "fm1" if k is None else "fm1k1", "timeout_s": 150}
            if k:
                r["k"] = k
            runs.append(r)
    for rep in range(1, reps + 1):
        det(rep)
    qwen()
    return runs


def build_qwen7b(reps=5):
    """Paper Qwen cells: Qwen2.5-VL-7B decision mode, edge A6000 + cloud_shared (wifi, 5g), car 40/60 and person 20/30 mph,
    default (rate-aware) trigger, rep-major. Device cells (3B decision on the real Orin) belong to the orin agent."""
    runs = []
    for rep in range(1, reps + 1):
        for speed, obst in FM_SCEN:
            for name, tier, net in FM_PLACEMENTS:
                runs.append({"speed": speed, "obstacle": obst, "rep": rep, "seed": 1000 + rep, "config": name, "tier": tier,
                             "model": "qwen7b_decision", "network": net, "pad": False, "save_frames": False,
                             "label": "qwen7b_dec", "timeout_s": 150})
    return runs


def build_rate5(reps=5):
    """YOLO-World and Grounding DINO tiny, the FM scenes x edge/wifi/5g, 5 reps under the default (rate-aware) trigger; label rate.
    Earlier 3-rep fixed-window (dnn_era) runs keep label fm1."""
    runs = []
    # paper-core cells first (40 mph car, 20 mph person: all reps), then the other scenes; rep-major inside each group
    for group in (FM_SCEN[:2], FM_SCEN[2:]):
        for rep in range(1, reps + 1):
            for speed, obst in group:
                for model in FM_RUNGS[:2]:
                    for name, tier, net in FM_PLACEMENTS:
                        runs.append({"speed": speed, "obstacle": obst, "rep": rep, "seed": 1000 + rep, "config": name, "tier": tier,
                                     "model": model, "network": net, "pad": False, "save_frames": False, "label": "rate",
                                     "timeout_s": 150})
    return runs


def build_phantom(reps=3):
    """Phantom check: Grounding DINO tiny, 30 mph pedestrian, edge (A6000, no network); fixed W=0.5 s vs rate-aware window."""
    runs = []
    for rep in range(1, reps + 1):
        for label, trig in (("ph_fixed", "time_window"), ("ph_rate", "time_window_rate")):
            runs.append({"speed": 30, "obstacle": "person", "rep": rep, "seed": 1000 + rep, "config": "edge",
                         "tier": "edge_a6000", "model": "gdino_tiny", "network": "none", "pad": False, "save_frames": False,
                         "label": label, "trigger": trig, "timeout_s": 150})
    return runs


def run_id(r):
    return "SB_%s_%s_%dmph_%s_%s_rep%d_%s" % (r["tier"], r["model"], r["speed"], r["obstacle"], r["network"],
                                              r["rep"], r.get("label", LABEL))


def run_cmd(r, py, out_root, port):
    cmd = [py, "-m", "runners.run_experiment", "--tier", r["tier"], "--model", r["model"], "--network", r["network"],
           "--speed-mph", str(r["speed"]), "--obstacle", r["obstacle"], "--rep", str(r["rep"]),
           "--seed", str(r["seed"]), "--label", r.get("label", LABEL), "--send-policy", r.get("policy", "latest_only"), "--camera-fps", "10",
           "--warmup", "10", "--vehicle", "audi.tt", "--carla-port", str(port), "--server-port", "10000",
           "--out-root", out_root]
    if r.get("timeout_s"):
        cmd += ["--timeout-s", str(r["timeout_s"])]
    if r.get("k"):
        cmd += ["--k", str(r["k"])]
    if r.get("trigger"):
        cmd += ["--trigger", r["trigger"]]
    if r["pad"]:
        cmd.append("--pad-orin")
    if r["save_frames"]:
        cmd.append("--save-frames")
    return cmd


# ---- CARLA management (runs inside the lock) -----------------------------------
def carla_ok(port, timeout=8):
    code = ("import carla;c=carla.Client('127.0.0.1',%d);c.set_timeout(%d);c.get_world().get_map();print('ok')"
            % (port, timeout))
    try:
        o = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout + 10)
        return "ok" in o.stdout
    except subprocess.TimeoutExpired:
        return False


def restart_carla(port, wait=180):
    subprocess.run(["bash", os.path.join(ROOT, "runners/launch_carla.sh"), str(port), "0"],
                   capture_output=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(4)
        if carla_ok(port, 6):
            time.sleep(3)
            return True
    return False


def ensure_carla(port, force=False):
    if not force and carla_ok(port):
        return True
    return restart_carla(port)


def exec_one(spec_json, state_path):
    """Executed under the lock: CARLA readiness, then the run."""
    spec = json.loads(spec_json)
    r, port, out_root = spec["run"], spec["port"], spec["out_root"]
    st = json.load(open(state_path)) if os.path.exists(state_path) else {"since_restart": 0}
    force = True        # CARLA is started per scheduler grant and removed right after the run (it renders flat out when idle)
    if not ensure_carla(port, force):
        print("CARLA_NOT_READY", flush=True)
        subprocess.run(["docker", "rm", "-f", "claspr-carla-%d" % port], capture_output=True)
        return 3
    if force:
        st["since_restart"] = 0
    st["since_restart"] += 1
    json.dump(st, open(state_path, "w"))
    cmd = run_cmd(r, sys.executable, out_root, port)
    p = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
    try:
        return p.wait(timeout=spec["timeout"])
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        return 124
    finally:
        subprocess.run(["docker", "rm", "-f", "claspr-carla-%d" % port], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma list of 'speed:obstacle' to restrict, e.g. 40:car")
    ap.add_argument("--port", type=int, default=2100)
    ap.add_argument("--restart-every", type=int, default=15)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=420)
    ap.add_argument("--stop-at", default=None, help="'YYYY-MM-DD HH:MM' local time: stop starting runs at/after this")
    ap.add_argument("--stop-after", default=None, help="HH:MM local time: stop starting runs after this")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--matrix", default="screen", choices=["screen", "1b", "kval", "fm", "phantom", "qwen7b", "rate5"])
    ap.add_argument("--yield-s", type=float, default=0.0, help="sleep after each run (lock released) so other tracks can take the lock")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exec-one", default=None)
    ap.add_argument("--state", default="/tmp/claspr_t1_carla_state.json")
    a = ap.parse_args()
    if a.exec_one:
        sys.exit(exec_one(a.exec_one, a.state))

    runs = {"1b": build_1b, "kval": build_kval, "fm": build_fm, "phantom": build_phantom, "qwen7b": build_qwen7b, "rate5": build_rate5}.get(a.matrix, build_matrix)(a.reps)
    if a.only:
        keep = {tuple(x.split(":")) for x in a.only.split(",")}
        runs = [r for r in runs if (str(r["speed"]), r["obstacle"]) in keep]
    if a.limit:
        runs = runs[:a.limit]
    if a.dry_run:
        for r in runs:
            print(run_id(r), "frames" if r["save_frames"] else "")
        print(len(runs), "runs")
        return
    sb = os.path.join(a.out_root, "SB")
    os.makedirs(sb, exist_ok=True)
    py = sys.executable
    n_done = n_fail = 0
    for i, r in enumerate(runs):
        rid = run_id(r)
        if os.path.exists(os.path.join(sb, rid, "summary.json")):
            continue
        if (a.stop_at and time.strftime("%Y-%m-%d %H:%M") >= a.stop_at) or \
                (a.stop_after and a.stop_after <= time.strftime("%H:%M") < "18:00"):
            print("stop time reached; not starting new runs", flush=True)
            break
        ok = False
        for attempt in range(1, a.retries + 1):
            shutil.rmtree(os.path.join(sb, rid), ignore_errors=True)
            shutil.rmtree(os.path.join(a.out_root, "frames", rid), ignore_errors=True)
            spec = {"run": r, "port": a.port, "out_root": a.out_root, "timeout": 1500 if r.get("timeout_s") else a.timeout,
                    "restart_every": a.restart_every, "force_restart": attempt > 1}
            t0 = time.time()
            prio = {"qwen7b": 3, "rate5": 6}.get(a.matrix, 7)   # runners/a6000_sched.py: strict priority, same exclusion as flock
            rc = subprocess.call([py, "-m", "runners.a6000_sched", "--prio", str(prio), "--", py, "-m", "analysis.run_screen", "--exec-one",
                                  json.dumps(spec), "--state", a.state], cwd=ROOT)
            good = rc == 0 and os.path.exists(os.path.join(sb, rid, "summary.json"))
            print("%s [%d/%d] %s attempt %d rc=%d %.0fs %s" % (time.strftime("%H:%M:%S"), i + 1, len(runs), rid,
                                                               attempt, rc, time.time() - t0,
                                                               "OK" if good else "FAIL"), flush=True)
            if a.yield_s:
                time.sleep(a.yield_s)
            if good:
                ok = True
                break
        if ok:
            n_done += 1
        else:
            n_fail += 1
            json.dump({"run": r, "run_id": rid}, open(os.path.join(sb, "failed_%s.json" % rid), "w"))
    print("finished: %d ok, %d failed" % (n_done, n_fail), flush=True)


if __name__ == "__main__":
    main()
