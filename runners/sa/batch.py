"""Run the Class A batch: tiers x reps, each run under the GPU lock, CARLA readiness checks, retries.

    python -m runners.sa.batch --tiers cloud edge --reps 5
"""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK = "/tmp/claspr_a6000.lock"


def carla_ready(host, port, timeout=15):
    try:
        import carla
        c = carla.Client(host, port)
        c.set_timeout(timeout)
        c.get_server_version()
        c.get_world()
        return True
    except Exception:
        return False


def ensure_carla(host, port, log):
    if carla_ready(host, port):
        return True
    log("CARLA not ready on %d; relaunching" % port)
    subprocess.call([os.path.join(ROOT, "runners/launch_carla.sh"), str(port), "0"])
    t0 = time.time()
    while time.time() - t0 < 180:
        time.sleep(5)
        if carla_ready(host, port, 10):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["cloud", "edge"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--carla-port", type=int, default=2200)
    ap.add_argument("--server-port", type=int, default=10100)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--stop-after", default="07:30", help="do not start runs after this HH:MM (next day if before 12:00)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--log-file", default="/home/pragya/claspr/docs/internal/overnight_log.md")
    a = ap.parse_args()

    def log(msg):
        line = "%s  [t2]  %s" % (datetime.datetime.now().strftime("%H:%M"), msg)
        print(line, flush=True)
        try:
            open(a.log_file, "a").write(line + "\n")
        except Exception:
            pass

    hh, mm = [int(x) for x in a.stop_after.split(":")]
    ok = {}
    for rep in range(1, a.reps + 1):
        for tier in a.tiers:
            for attempt in range(1, a.retries + 1):
                now = datetime.datetime.now()
                if now.hour < 12 and (now.hour, now.minute) >= (hh, mm):
                    log("past %s, not starting %s rep%d" % (a.stop_after, tier, rep))
                    return
                if not ensure_carla("127.0.0.1", a.carla_port, log):
                    log("CARLA could not be started (attempt %d) for %s rep%d" % (attempt, tier, rep))
                    continue
                env = dict(os.environ, PYTHONPATH=ROOT, YOLO_AUTOINSTALL="False")
                cmd = ["flock", "-x", LOCK, sys.executable, "-m", "runners.sa.run", "--tier", tier, "--rep", str(rep),
                       "--carla-port", str(a.carla_port), "--server-port", str(a.server_port), "--label", a.label,
                       "--out-root", a.out_root]
                log("start %s rep%d attempt %d" % (tier, rep, attempt))
                t0 = time.time()
                r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=open("/tmp/sa_batch_%s_%d.log" % (tier, rep), "w"),
                                   stderr=subprocess.STDOUT)
                run_dir = [d for d in os.listdir(os.path.join(a.out_root, "SA"))
                           if d.startswith("SA_%s_" % tier) and d.endswith("rep%d_%s" % (rep, a.label))]
                good = r.returncode == 0 and run_dir and os.path.exists(os.path.join(a.out_root, "SA", run_dir[0], "summary.json"))
                if good:
                    ok[(tier, rep)] = True
                    log("done %s rep%d in %.0fs" % (tier, rep, time.time() - t0))
                    break
                log("FAILED %s rep%d attempt %d rc=%s" % (tier, rep, attempt, r.returncode))
                for d in run_dir:
                    shutil.move(os.path.join(a.out_root, "SA", d), os.path.join(a.out_root, "SA", d + "_failed%d" % attempt))
    log("batch finished: %d/%d runs ok" % (len(ok), a.reps * len(a.tiers)))


if __name__ == "__main__":
    main()
