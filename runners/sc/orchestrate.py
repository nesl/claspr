"""Run a grid of Class C runs. Each run takes the global A6000 lock for its whole duration (CARLA setup included).

  python -m runners.sc.orchestrate --grid grid.json [--stop-after 07:30]
grid.json: {"base": {...run config defaults...}, "runs": [{"id": ..., overrides...}, ...]}
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK = "/tmp/claspr_a6000.lock"
STATE = "/tmp/claspr_t3_carla_state.json"


def carla_ok(port, timeout=15):
    code = ("import carla,sys; c=carla.Client('127.0.0.1',%d); c.set_timeout(%d); print(c.get_server_version())"
            % (port, timeout))
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=timeout + 20)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def restart_carla(port):
    subprocess.run(["docker", "rm", "-f", "claspr-carla-%d" % port], capture_output=True)
    time.sleep(2)
    subprocess.run([os.path.join(REPO, "runners", "launch_carla.sh"), str(port), os.environ.get("CLASPR_CARLA_GPU", "0")], check=True, capture_output=True)
    for _ in range(60):
        time.sleep(3)
        if carla_ok(port, 5):
            return True
    return False


def ensure_carla(port, restart_every=10, force=False):
    st = {"runs_since_restart": 0}
    if os.path.exists(STATE):
        try:
            st = json.load(open(STATE))
        except Exception:
            pass
    need = force or st.get("runs_since_restart", 0) >= restart_every or not carla_ok(port)
    if need:
        if not restart_carla(port):
            raise RuntimeError("CARLA did not come up on port %d" % port)
        st["runs_since_restart"] = 0
    st["runs_since_restart"] = st.get("runs_since_restart", 0) + 1
    json.dump(st, open(STATE, "w"))


def exec_one(cfg_path):
    cfg = json.load(open(cfg_path))
    ensure_carla(cfg["carla_port"], force=cfg.get("force_restart", False))
    r = subprocess.run([sys.executable, "-m", "runners.sc.run_sc", "--config", cfg_path], cwd=REPO,
                       timeout=cfg.get("timeout_s", 600))
    return r.returncode


def log(msg):
    with open("/home/pragya/claspr/docs/internal/overnight_log.md", "a") as f:
        f.write("%s  [cc]  %s\n" % (datetime.datetime.now().strftime("%H:%M"), msg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid")
    ap.add_argument("--exec-one")
    ap.add_argument("--stop-after", default="07:30")
    ap.add_argument("--stop-at", default=None)     # "YYYY-MM-DD HH:MM": no new run starts after this (overrides --stop-after)
    a = ap.parse_args()
    if a.exec_one:
        sys.exit(exec_one(a.exec_one))
    grid = json.load(open(a.grid))
    base = grid["base"]
    stop_h, stop_m = [int(x) for x in a.stop_after.split(":")]
    for spec in grid["runs"]:
        cfg = dict(base)
        cfg.update(spec)
        cfg["out_dir"] = os.path.join(REPO, "results", "SC", cfg["run_id"])
        if os.path.exists(os.path.join(cfg["out_dir"], "run_meta.json")) and not cfg.get("overwrite"):
            print("skip existing", cfg["run_id"])
            continue
        now = datetime.datetime.now()
        stop = now.replace(hour=stop_h, minute=stop_m, second=0, microsecond=0)
        if a.stop_at:
            stop = datetime.datetime.strptime(a.stop_at, "%Y-%m-%d %H:%M")
        if now > stop:
            log("past stop time, not starting %s" % cfg["run_id"])
            break
        ok = False
        for attempt in range(1, 4):
            os.makedirs(cfg["out_dir"], exist_ok=True)
            cp = os.path.join(cfg["out_dir"], "run_cfg.json")
            json.dump(cfg, open(cp, "w"), indent=1)
            t0 = time.time()
            try:
                lockcmd = []
                for lk in cfg.get("locks", ["a6000"]):      # Orin lock first, then A6000 (night rules)
                    lockcmd += ["flock", "-x", {"a6000": LOCK, "orin": "/tmp/claspr_orin.lock"}[lk]]
                r = subprocess.run(lockcmd + [sys.executable, "-m", "runners.sc.orchestrate", "--exec-one", cp],
                                   cwd=REPO, timeout=cfg.get("timeout_s", 600) + 7200)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = -9
            ev = os.path.join(cfg["out_dir"], "events.json")
            ok = rc == 0 and os.path.exists(os.path.join(cfg["out_dir"], "run_meta.json"))
            log("%s attempt %d rc=%s ok=%s wall=%.0fs" % (cfg["run_id"], attempt, rc, ok, time.time() - t0))
            time.sleep(cfg.get("yield_s", 60))        # night rules: yield the lock(s) >= 60 s between runs
            if ok:
                break
            cfg["force_restart"] = True
        if not ok:
            log("FAILED after 3 attempts: %s (skipped)" % cfg["run_id"])


if __name__ == "__main__":
    main()
