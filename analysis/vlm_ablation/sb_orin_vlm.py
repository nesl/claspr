"""SB runs of the VLM ablation rungs with the model on the REAL Orin (CARLA + client on flash, GPU0).

  PYTHONPATH=. python -m analysis.vlm_ablation.sb_orin_vlm --out results/vlm_sb_orin [--stop-at "2026-12-17 07:30"]
Per run: one runners/orinlock.sh hold covering [start the persistent service on the Orin if needed (runners/orin/service.py from
~/claspr_vlm/repo, weights in /dev/shm/claspr_vlm/hf) + the SB client run]; >= 60 s gap between runs (lock free); service stopped after the
last run of a rung. Resumable (skips runs with summary.json). 3 failed attempts -> skip and log. Frames only for rep 1.
Cells: car 40 mph and person 20 mph, 5 reps, network none, JPEG framing, latest_only, 10 fps, default trigger time_window_rate.
"""
import argparse
import datetime
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = "nesl@172.17.13.100"
PY = os.path.expanduser("~/miniconda3/envs/claspr-core/bin/python")
RUNGS = {"qwen3vl2b_decision_roi": ("Qwen--Qwen3-VL-2B-Instruct", 10640), "florence2_base_roi": ("florence-community--Florence-2-base", 10641)}
CELLS = [(40, "car"), (20, "person")]
HUB = "/mnt/ssd/claspr/claspr_hf/hub"
LOG = "/home/pragya/claspr/docs/internal/overnight_log.md"


def log(m):
    line = "%s  [vlm]  %s" % (time.strftime("%H:%M"), m)
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def sh(c, timeout=900):
    return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)


def stage(rung):
    d = RUNGS[rung][0]
    if "yes" not in sh("ssh %s 'ls /dev/shm/claspr_vlm/hf/hub/models--%s >/dev/null 2>&1 && echo yes'" % (O, d)).stdout:
        r = sh("rsync -a %s/models--%s %s:/dev/shm/claspr_vlm/hf/hub/" % (HUB, d, O), 1800)
        if r.returncode:
            raise RuntimeError("stage failed: " + r.stderr[:200])
        log("staged %s on the Orin RAM disk" % d)
    sh("rsync -a --exclude __pycache__ %s/runners %s/analysis %s:claspr_vlm/repo/" % (ROOT, ROOT, O))


def carla_up(port):
    sh("bash runners/launch_carla.sh %d 0" % port)
    for _ in range(60):
        if sh("%s -c \"import carla;c=carla.Client('127.0.0.1',%d);c.set_timeout(5);c.get_world().get_map()\"" % (PY, port)).returncode == 0:
            return True
        time.sleep(3)
    return False


def service_cmd(rung, port):
    st = "~/claspr_vlm/state/%s" % rung
    return ("source ~/claspr_vlm/env.sh; export HF_HUB_OFFLINE=1; mkdir -p %s; "
            "if ! ss -ltn | grep -q ':%d '; then rm -f %s/ready %s/stop; cd ~/claspr_vlm/repo; "
            "nohup $CLASPR_PY -u -m runners.orin.service --model %s --port %d --state %s --warmup 5 >> %s/svc.log 2>&1 & "
            "for i in $(seq 150); do [ -e %s/ready ] && break; sleep 1; done; fi; [ -e %s/ready ]" % (st, port, st, st, rung, port, st, st, st, st))


def run_one(rung, port, speed, obst, rep, out, carla_port):
    rid = "SB_device_orin_real_%s_%dmph_%s_none_rep%d_vlm" % (rung, speed, obst, rep)
    if os.path.exists("%s/SB/%s/summary.json" % (out, rid)):
        return True
    st = "/home/nesl/claspr_vlm/state/%s" % rung
    client = ("cd %s && export PYTHONPATH=%s PYTHONNOUSERSITE=1 && timeout 600 %s -m runners.run_experiment --scenario SB --tier device_orin_real "
              "--model %s --network none --speed-mph %d --obstacle %s --rep %d --seed %d --label vlm --send-policy latest_only --camera-fps 10 "
              "--vehicle audi.tt --carla-port %d --server-host 172.17.13.100 --server-port %d --remote-server --remote-logs %s:%s --framing jpeg "
              "--out-root %s %s" % (ROOT, ROOT, PY, rung, speed, obst, rep, 1000 + rep, carla_port, port, O, st, out, "--save-frames" if rep == 1 else ""))
    full = "ssh -o BatchMode=yes %s '%s' && %s" % (O, service_cmd(rung, port).replace("'", "'\\''"), client)
    r = subprocess.run(["bash", os.path.join(ROOT, "runners/orinlock.sh"), "bash", "-c", full], capture_output=True, text=True, timeout=1500)
    ok = os.path.exists("%s/SB/%s/summary.json" % (out, rid))
    if ok:
        sh("%s -m runners.orin.clockfix %s/SB/%s" % (PY, out, rid), 300)
    else:
        open("%s/fail_%s.log" % (out, rid), "w").write(r.stdout[-3000:] + "\n" + r.stderr[-3000:])
        sh("rm -rf %s/SB/%s" % (out, rid))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-at", default="2026-12-17 07:30")
    ap.add_argument("--carla-port", type=int, default=2750)
    ap.add_argument("--rungs", nargs="+", default=list(RUNGS))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    os.chdir(ROOT)
    stop = datetime.datetime.strptime(a.stop_at, "%Y-%m-%d %H:%M")
    carla = False
    for rung in a.rungs:
        port = RUNGS[rung][1]
        stage(rung)
        for speed, obst in CELLS:
            for rep in range(1, 6):
                if datetime.datetime.now() >= stop:
                    log("stop time reached"); return
                rid = "%s %dmph %s rep%d" % (rung, speed, obst, rep)
                if not carla:
                    carla = carla_up(a.carla_port)
                    if not carla:
                        log("CARLA did not start"); return
                for att in range(1, 4):
                    ok = run_one(rung, port, speed, obst, rep, out, a.carla_port)
                    if ok:
                        log("SB-Orin %s OK (attempt %d)" % (rid, att)); break
                    log("SB-Orin %s FAIL attempt %d" % (rid, att))
                    sh("docker restart claspr-carla-%d" % a.carla_port); time.sleep(25); carla_up(a.carla_port)
                else:
                    log("DECISION: skip SB-Orin run %s after 3 failures" % rid)
                time.sleep(60)
        sh("ssh %s 'touch ~/claspr_vlm/state/%s/stop; pkill -f \"runners.orin.service --model %s \"'" % (O, rung, rung))
    sh("docker rm -f claspr-carla-%d" % a.carla_port)
    log("SB-Orin VLM runs finished")


if __name__ == "__main__":
    main()
