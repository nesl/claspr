"""VLA track matrix: SimLingo end-to-end on SB (40/60 mph static car) and SC_stress, edge / real Orin / cloud (wifi, 5g). Resumable, rep-major.

  python -m analysis.run_vla_matrix [--reps 3] [--stop-at "2026-12-16 06:30"] [--list] [--only SB|SC_stress] [--placements edge,cloud_wifi,...]

Cells (per rep): SB x {40,60 mph} x {edge, cloud_wifi, cloud_5g, orin} = 8, SC_stress x {edge, cloud_wifi, cloud_5g, orin} = 4  -> 12 per rep, 36 for 3 reps.
Order: rep-major; inside a rep SB first, then SC_stress; inside a (rep, scenario): A6000 cells (edge, cloud_wifi, cloud_5g), then the Orin cells.
A cell is done when <out>/summary.json exists (rerun the same command to resume; --overwrite redoes). Frames are saved for rep 1 only.
Blocks: consecutive cells of one (rep, scenario, resource) share ONE persistent model server and one CARLA (started for the block, removed after):
  a6000 block  -> runners.a6000_sched --prio 5 (lead decision: 4 Epona, 5 VLA, 6 rate5); CARLA GPU0 port 2400, server on GPU1 port 10650
  orin block   -> flock /tmp/claspr_orin.lock first, then the a6000 scheduler (CARLA on GPU0 is part of the timed setup); server started over ssh on
                  the Orin (runners/simlingo/orin_server.sh, port 10650), runners/ rsynced first; >= 60 s yield between blocks.
The command line of this driver contains `run_vla_matrix` (scheduler driver pattern); block wrappers use --exec-one (ignored by the pattern).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "VLA")
ORIN = "nesl@172.17.13.100"
ORIN_HOST = "172.17.13.100"
PORT = 10650
CARLA_PORT = 2400
PLACEMENTS = {"edge": ("a6000", "edge", "none"), "cloud_wifi": ("a6000", "cloud", "wifi"), "cloud_5g": ("a6000", "cloud", "5g"),
              "orin": ("orin", "orin", "none")}
PY = sys.executable


def log(msg):
    with open("/home/pragya/claspr/docs/internal/overnight_log.md", "a") as f:
        f.write("%s  [vla]  %s\n" % (datetime.datetime.now().strftime("%H:%M"), msg))


def cell_id(c):
    spd = ("own_" if c.get("own") else "%dmph_" % c["mph"]) if c["scenario"].startswith("SB") else ""
    model = "simlingo_text" if c.get("text") else "simlingo_action"
    return "VLA_%s_%s_%s_%s%s_rep%d_%s" % (c["scenario"], c["placement"], model, spd, c["net"], c["rep"], c.get("label", "run"))


def cell_dir(c):
    return os.path.join(OUT, c["scenario"], cell_id(c))


MPH_SB = {"SB": (40, 60), "SB_long": (36, 40, 60), "SC_stress": (None,)}      # 36 mph = 16 m/s = SimLingo's own cruise speed (SB_long only)
# phases, in order (lead: straight-road SB_long edge first, then SC_stress, then the rest, then the raw-stale ablation)
PHASES = [("SB_long", ["edge"]), ("SC_stress", None), ("SB_long", ["cloud_wifi", "cloud_5g", "orin"]), ("SB", None)]


def _cells(rep, scn, names, text, label="run", extra=None, save=None):
    out = []
    for res in ("a6000", "orin"):
        for name, (r, plc, net) in PLACEMENTS.items():
            if r != res or (names and name not in names):
                continue
            for mph in MPH_SB[scn]:
                out.append({"scenario": scn, "mph": mph, "pname": name, "placement": plc, "net": net, "resource": r, "rep": rep,
                            "seed": 1000 + rep, "text": text, "save_frames": (rep == 1) if save is None else save, "label": label,
                            "extra": extra or []})
    return out


def own_cells(reps, text=False):
    """Clean hand-over variant: SB_long, SimLingo drives from rest at its own speed (no force). edge, cloud wifi, Orin."""
    cells = []
    for rep in range(1, reps + 1):
        for res in ("a6000", "orin"):
            for name in ("edge", "cloud_wifi", "orin"):
                r, plc, net = PLACEMENTS[name]
                if r != res:
                    continue
                cells.append({"scenario": "SB_long", "mph": 0, "own": True, "pname": name, "placement": plc, "net": net, "resource": r, "rep": rep,
                              "seed": 1000 + rep, "text": text, "save_frames": rep == 1, "label": "run", "extra": ["--own-drive"]})
    return cells


def own_ext_cells(reps, text=False):
    """Day 3: own-drive, cloud 5g (the missing cell) x reps, then own-drive edge with raw-stale plans (no compensation) x reps."""
    cells = []
    for rep in range(1, reps + 1):
        r, plc, net = PLACEMENTS["cloud_5g"]
        cells.append({"scenario": "SB_long", "mph": 0, "own": True, "pname": "cloud_5g", "placement": plc, "net": net, "resource": r, "rep": rep,
                      "seed": 1000 + rep, "text": text, "save_frames": rep == 1, "label": "run", "extra": ["--own-drive"]})
    for rep in range(1, reps + 1):
        r, plc, net = PLACEMENTS["edge"]
        cells.append({"scenario": "SB_long", "mph": 0, "own": True, "pname": "edge", "placement": plc, "net": net, "resource": r, "rep": rep,
                      "seed": 1000 + rep, "text": text, "save_frames": False, "label": "rawstale", "extra": ["--own-drive", "--no-plan-compensate"]})
    return cells


def build_cells(reps, only=None, placements=None, text=False, ablation=True, own=False, own_ext=False):
    if own_ext:
        return own_ext_cells(reps, text)
    if own:
        return own_cells(reps, text)
    cells = []
    for scn, names in PHASES:
        if only and scn != only:
            continue
        for rep in range(1, reps + 1):
            cells += _cells(rep, scn, [n for n in (names or PLACEMENTS) if not placements or n in placements], text)
    if ablation and not only:       # raw-stale plans (no ego-motion compensation), edge, 1 rep: same cells as the main edge cells
        for scn in ("SB_long", "SB", "SC_stress"):
            cells += _cells(1, scn, ["edge"], text, label="rawstale", extra=["--no-plan-compensate"], save=False)
    return cells


def blocks_of(cells):
    out = []
    for c in cells:
        key = (c["rep"], c["scenario"], c["resource"])
        if out and out[-1]["key"] == key:
            out[-1]["cells"].append(c)
        else:
            out.append({"key": key, "resource": c["resource"], "cells": [c]})
    return out


# ---- execution inside the locks ---------------------------------------------------------------------------------
def carla_ok(timeout=10):
    code = "import carla;c=carla.Client('127.0.0.1',%d);c.set_timeout(%d);print(c.get_server_version())" % (CARLA_PORT, timeout)
    py = os.environ.get("SL_PY", os.path.expanduser("~/miniconda3/envs/claspr-simlingo/bin/python"))
    try:
        return subprocess.run([py, "-c", code], capture_output=True, timeout=timeout + 20).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def carla_up():
    subprocess.run(["docker", "rm", "-f", "claspr-carla-%d" % CARLA_PORT], capture_output=True)
    time.sleep(2)
    subprocess.run([os.path.join(REPO, "runners", "launch_carla.sh"), str(CARLA_PORT), "0"], check=True, capture_output=True)
    for _ in range(60):
        time.sleep(3)
        if carla_ok(5):
            return True
    return False


def carla_down():
    subprocess.run(["docker", "rm", "-f", "claspr-carla-%d" % CARLA_PORT], capture_output=True)


def wait_port(host, port, timeout):
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = socket.socket()
        s.settimeout(0.5)
        try:
            s.connect((host, port))
            s.close()
            return True
        except OSError:
            time.sleep(1.0)
    return False


def run_cell(c, server_host, state_dir):
    od = cell_dir(c)
    os.makedirs(od, exist_ok=True)
    cmd = [PY, "-m", "runners.simlingo.run_vla", "--scenario", c["scenario"], "--placement", c["placement"], "--network", c["net"],
           "--rep", str(c["rep"]), "--seed", str(c["seed"]), "--carla-port", str(CARLA_PORT), "--server-host", server_host,
           "--server-port", str(PORT), "--no-spawn", "--remote-logs", state_dir, "--timeout-s", {"SB": "70", "SB_long": "100"}.get(c["scenario"], "180"), "--label", c.get("label", "run")] + c.get("extra", [])
    if c["mph"]:
        cmd += ["--speed-mph", str(c["mph"])]
    if c.get("text"):
        cmd.append("--text")
    if c["save_frames"]:
        cmd.append("--save-frames")
    for attempt in (1, 2):
        t0 = time.time()
        try:
            rc = subprocess.run(cmd, cwd=REPO, timeout=420).returncode
        except subprocess.TimeoutExpired:
            rc = -9
        ok = rc == 0 and os.path.exists(os.path.join(od, "summary.json"))
        if ok:                                   # gate: a run without a single plan from the server is a failed run, not a result
            try:
                n_plans = json.load(open(os.path.join(od, "client_events.json"))).get("vla", {}).get("plans_received", 0)
            except Exception:
                n_plans = 0
            if not n_plans:
                ok = False
                os.rename(os.path.join(od, "summary.json"), os.path.join(od, "summary_noplans.json"))
        log("%s %s attempt %d rc=%s %.0fs" % ("done" if ok else "FAILED", os.path.basename(od), attempt, rc, time.time() - t0))
        if ok:
            return True
        if not carla_ok():
            carla_up()
        for f in ("summary.json", "run_meta.json"):
            if os.path.exists(os.path.join(od, f)) and not ok:
                pass
    return False


def exec_block(blk):
    cells = blk["cells"]
    res = blk["resource"]
    text = bool(cells[0].get("text"))
    srv = None
    try:
        if res == "a6000":
            state = os.path.join(OUT, "_server_state_%s_rep%d" % (cells[0]["scenario"], cells[0]["rep"]))
            os.makedirs(state, exist_ok=True)
            ready = os.path.join(state, "ready")
            if os.path.exists(ready):
                os.remove(ready)
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1", PYTHONPATH=REPO)
            py = os.environ.get("SL_PY", os.path.expanduser("~/miniconda3/envs/claspr-simlingo/bin/python"))
            cmd = [py, "-m", "runners.simlingo.server", "--port", str(PORT), "--out-dir", state, "--ready-file", ready, "--persistent"]
            if text:
                cmd.append("--text")
            srv = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=open(os.path.join(state, "server.log"), "w"), stderr=subprocess.STDOUT)
            t0 = time.time()
            while not os.path.exists(ready) and time.time() - t0 < 600 and srv.poll() is None:
                time.sleep(1.0)
            if not os.path.exists(ready):
                log("FAILED server did not start (block %s)" % (blk["key"],))
                return
            host, st = "127.0.0.1", state
        else:
            subprocess.run(["rsync", "-a", "runners/simlingo", "runners/framing.py", "%s:claspr/repo/runners/" % ORIN], cwd=REPO, check=True)
            subprocess.run(["ssh", ORIN, "bash claspr/repo/runners/simlingo/orin_server.sh start %d" % PORT], check=True)
            if not wait_port(ORIN_HOST, PORT, 400):
                log("FAILED Orin server did not come up (block %s)" % (blk["key"],))
                return
            time.sleep(3)
            host, st = ORIN_HOST, "%s:claspr/state/simlingo" % ORIN
        if not carla_up():
            log("FAILED CARLA did not come up")
            return
        for c in cells:
            run_cell(c, host, st)
    finally:
        carla_down()
        if srv is not None:
            srv.terminate()
            try:
                srv.wait(20)
            except subprocess.TimeoutExpired:
                srv.kill()
        elif res == "orin":
            subprocess.run(["ssh", ORIN, "bash claspr/repo/runners/simlingo/orin_server.sh stop"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default=None, choices=["SB", "SC_stress"])
    ap.add_argument("--placements", default=None)
    ap.add_argument("--text", action="store_true", help="commentary ablation instead of action-only")
    ap.add_argument("--prio", type=int, default=5)
    ap.add_argument("--stop-at", default="2026-12-16 06:30", help="no new block starts after this time (PST)")
    ap.add_argument("--yield-s", type=float, default=60.0)
    ap.add_argument("--own", action="store_true", help="only the clean hand-over variant (SB_long own-speed drive: edge, cloud wifi, Orin)")
    ap.add_argument("--own-ext", action="store_true", help="Day 3: own-drive cloud 5g x reps, then own-drive edge raw-stale x reps")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--exec-one", default=None)
    a = ap.parse_args()
    if a.exec_one:
        exec_block(json.load(open(a.exec_one)))
        return
    cells = build_cells(a.reps, a.only, a.placements.split(",") if a.placements else None, a.text, own=a.own, own_ext=a.own_ext)
    todo = [c for c in cells if a.overwrite or not os.path.exists(os.path.join(cell_dir(c), "summary.json"))]
    blocks = blocks_of(todo)
    if a.list:
        print("cells %d, todo %d, blocks %d" % (len(cells), len(todo), len(blocks)))
        for b in blocks:
            print(b["resource"], b["key"], [cell_id(c) for c in b["cells"]])
        return
    stop = datetime.datetime.strptime(a.stop_at, "%Y-%m-%d %H:%M")
    log("matrix start: %d cells todo in %d blocks (prio %d)" % (len(todo), len(blocks), a.prio))
    first = True
    for b in blocks:
        if datetime.datetime.now() > stop:
            log("past stop time %s: no new block starts" % a.stop_at)
            break
        if not first:
            time.sleep(a.yield_s)
        first = False
        cfg = os.path.join(OUT, "_block.json")
        os.makedirs(OUT, exist_ok=True)
        json.dump(b, open(cfg, "w"))
        me = [PY, "-m", "analysis.run_vla_matrix", "--exec-one", cfg]
        pre = ["flock", "-x", "/tmp/claspr_orin.lock"] if b["resource"] == "orin" else []
        sched = [PY, "-m", "runners.a6000_sched", "--prio", str(a.prio), "--"]
        subprocess.run(pre + sched + me, cwd=REPO)
    log("matrix finished or stopped")


if __name__ == "__main__":
    main()
