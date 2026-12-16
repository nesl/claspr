"""Cloud-tier cells with the H100 as the cloud (model servers on the H100, CARLA + client on flash).

Run on FLASH (needs the claspr-core python, CARLA via runners/launch_carla.sh, ssh to the H100):

  python deploy/h100/cells.py plan    --suite sb|sc|sd|all [--reps 3]
  python deploy/h100/cells.py run     --suite sb|sc|sd|all --h100 USER@HOST [--addr HOST] [--reps 3] [--dry-run]
  python deploy/h100/cells.py summary [--out-root results/h100_cells]

Resumable: a cell is finished when its output exists (SB summary.json, SC run_meta.json, SD per-net done marker);
a cell that failed twice gets failed_<id>.json and is skipped unless --retry-failed. No A6000 lock is taken (the A6000 is not
used); CARLA runs on the 3090 Ti in one container (--carla-port).

Matrices (same scenes/networks as the A6000 cloud_shared cells):
  SB  yolo11x, yoloworld, gdino_tiny, qwen7b_decision x {car 40, car 60, person 20, person 30} x {none, wifi, 5g}, trigger default
      (time_window_rate), JPEG framing, + yolo11x car 40 named condition dnn_era;  reps 3 (--reps 5 for paper cells)
  SC  Class C cloud perception cd (cloud perception, device control) and cc (cloud control too) x {none, wifi, 5g}, PID with the
      default controller (coast fallback + gap integral), YOLOv8x + SORT, reps 3
  SD  reveal gap 50 m x {wifi, 5g} x {arbiter, always_edge}, edge placement = the H100 (no Orin: --no-device), reps 3;
      'always_edge' with the H100 as edge is reported as always_cloud.
The delay line (wifi/5g NetWaggle-format traces) is applied on top of the real flash<->H100 link.
"""
import argparse
import csv
import glob
import json
import os
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NETS = ["none", "wifi", "5g"]
SB_MODELS = ["yolo11x", "yoloworld", "gdino_tiny", "qwen7b_decision"]
SB_SCENES = [(40, "car"), (60, "car"), (20, "person"), (30, "person")]
SB_PORTS = {"yolo11m": 12000, "yolo11x": 12001, "yoloworld": 12002, "gdino_tiny": 12003, "gdino_base": 12004, "detr": 12005,
            "qwen3b_grounding": 12006, "qwen3b_decision": 12007, "qwen7b_grounding": 12008, "qwen7b_decision": 12009}
SC_CLOUD_PORT = 12050            # remote Class C cloud server (flash device server -> H100)
SD_RUNGS = ["sd_yolo11m", "sd_yolo11x", "sd_yoloworld"]
SD_POLICIES = ["arbiter", "always_edge"]


# ------------------------------------------------------------------ plans (pure)
def plan_sb(reps=3):
    cells = []

    def model_cells(model):
        for rep in range(1, reps + 1):
            for speed, obst in SB_SCENES:
                for net in NETS:
                    cells.append(dict(suite="sb", model=model, speed=speed, obstacle=obst, net=net, rep=rep, label="h100", trigger=None, tier="cloud_h100"))
    for model in SB_MODELS:
        model_cells(model)
        if model == "yolo11x":      # named condition: fixed 0.5 s window (dnn_era), 40 mph car, same server
            for rep in range(1, reps + 1):
                for net in NETS:
                    cells.append(dict(suite="sb", model="yolo11x", speed=40, obstacle="car", net=net, rep=rep, label="h100_dnn_era",
                                      trigger="dnn_era", tier="cloud_h100_dnn_era"))
    for c in cells:
        c["id"] = "SB_%s_%s_%dmph_%s_%s_rep%d_%s" % (c["tier"], c["model"], c["speed"], c["obstacle"], c["net"], c["rep"], c["label"])
    return cells


def plan_sc(reps=3):
    cells = []
    for rep in range(reps):
        for placement, control in (("cd", "device"), ("cc", "cloud")):
            for net in NETS:
                cells.append(dict(suite="sc", id="h100_pid_%s_%s_sort_r%d" % (placement, net, rep), seed=1000 + rep, perception="cloud",
                                  control=control, net=net, rep=rep + 1))
    return cells


def plan_sd(reps=3, gap=50):
    return [dict(suite="sd", id="SD_h100_g%d_%s" % (gap, net), net=net, reps=reps, gap=gap, policies=SD_POLICIES) for net in ("wifi", "5g")]


def plan(suite, reps):
    out = []
    if suite in ("sb", "all"):
        out += plan_sb(reps)
    if suite in ("sc", "all"):
        out += plan_sc(reps)
    if suite in ("sd", "all"):
        out += plan_sd(reps)
    return out


# ------------------------------------------------------------------ context / remote
class Ctx:
    def __init__(self, a):
        self.h100 = a.h100                      # USER@HOST, or "local" (servers on this machine, for tests)
        self.addr = a.addr or (a.h100.split("@")[-1] if a.h100 and a.h100 != "local" else "127.0.0.1")
        self.repo = a.h100_repo if a.h100_repo.startswith(("/", "$", "~")) else "$HOME/" + a.h100_repo
        self.state = a.h100_state
        self.gpu = a.gpu
        self.out_root = os.path.abspath(a.out_root)
        self.carla_port = a.carla_port
        self.dry = a.dry_run
        self.retry_failed = a.retry_failed
        self.py = sys.executable
        self.cur_model = None
        self.last_run = {}
        self.runs_since_carla = 0
        self.sc_cloud_py = "$HOME/miniconda3/envs/claspr-core/bin/python"

    def say(self, *m):
        print(time.strftime("%H:%M:%S"), *m, flush=True)

    def ssh(self, cmd, timeout=900, check=True):
        full = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", self.h100, cmd] if self.h100 != "local" else ["bash", "-c", cmd]
        if self.dry:
            self.say("DRY ssh:", cmd)
            return ""
        r = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError("remote command failed (%d): %s\n%s" % (r.returncode, cmd, r.stderr[-500:]))
        return r.stdout

    def servers(self, verb, *rungs):
        extra = (" --gpu %s" % self.gpu) if verb == "start" else ""
        return self.ssh("bash %s/deploy/h100/servers.sh %s %s%s" % (self.repo, verb, " ".join(rungs), extra), timeout=1800)

    def wait_ready(self, rung, timeout=1200):
        """Block until the supervisor reports the rung READY on a run dir different from the one used last time."""
        if self.dry:
            self.say("DRY wait ready", rung)
            return
        t0 = time.time()
        while time.time() - t0 < timeout:
            for line in self.ssh("bash %s/deploy/h100/servers.sh status" % self.repo, check=False).splitlines():
                f = line.split()
                if f and f[0] == rung and len(f) >= 5 and f[3] == "yes" and f[4] != self.last_run.get(rung):
                    self.last_run[rung] = f[4]
                    return
            time.sleep(3)
        raise RuntimeError("server %s not ready after %ds" % (rung, timeout))

    def ensure_carla(self, force=False):
        if self.dry:
            self.say("DRY ensure CARLA on port", self.carla_port)
            return
        sys.path.insert(0, ROOT)
        from analysis.run_screen import ensure_carla
        self.runs_since_carla += 1
        force = force or self.runs_since_carla > 15
        if not ensure_carla(self.carla_port, force):
            raise RuntimeError("CARLA not ready on %d" % self.carla_port)
        if force:
            self.runs_since_carla = 0

    def stop_carla(self):
        if not self.dry:
            subprocess.call(["docker", "rm", "-f", "claspr-carla-%d" % self.carla_port], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_proc(ctx, cmd, timeout, env=None):
    ctx.say("RUN", " ".join(shlex.quote(c) for c in cmd))
    if ctx.dry:
        return 0
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        return 124


def failed_path(ctx, cell):
    return os.path.join(ctx.out_root, "failed_%s.json" % cell["id"])


def should_skip(ctx, cell, done):
    if done:
        return True
    return os.path.exists(failed_path(ctx, cell)) and not ctx.retry_failed


def attempt(ctx, cell, fn, is_done, tries=2):
    for n in range(tries):
        try:
            fn()
            if ctx.dry or is_done():
                return True
            ctx.say("no result for", cell["id"], "attempt", n + 1)
        except Exception as e:  # noqa: BLE001
            ctx.say("ERROR", cell["id"], repr(e))
        ctx.ensure_carla(force=True)
    json.dump({"id": cell["id"], "t": time.time()}, open(failed_path(ctx, cell), "w")) if not ctx.dry else None
    return False


# ------------------------------------------------------------------ SB
def sb_cmd(ctx, c):
    rung = c["model"]
    cmd = [ctx.py, "-m", "runners.run_experiment", "--tier", c["tier"], "--model", rung, "--network", c["net"],
           "--speed-mph", str(c["speed"]), "--obstacle", c["obstacle"], "--rep", str(c["rep"]), "--seed", str(1000 + c["rep"]),
           "--label", c["label"], "--send-policy", "latest_only", "--camera-fps", "10", "--warmup", "10", "--vehicle", "audi.tt",
           "--carla-port", str(ctx.carla_port), "--server-host", ctx.addr, "--server-port", str(SB_PORTS[rung]),
           "--remote-server", "--remote-logs", "%s:%s/servers/%s" % (ctx.h100, ctx.state, rung), "--framing", "jpeg",
           "--timeout-s", "150", "--out-root", ctx.out_root]
    if c.get("trigger"):
        cmd += ["--trigger", c["trigger"]]
    return cmd


def sb_done(ctx, c):
    return os.path.exists(os.path.join(ctx.out_root, "SB", c["id"], "summary.json"))


def run_sb(ctx, cells):
    ok = 0
    for c in cells:
        if should_skip(ctx, c, sb_done(ctx, c)):
            continue
        if ctx.cur_model != c["model"]:
            ctx.servers("stop")
            ctx.servers("start", c["model"])
            ctx.cur_model = c["model"]
            ctx.last_run.pop(c["model"], None)

        def go():
            ctx.wait_ready(c["model"])
            ctx.ensure_carla()
            rc = run_proc(ctx, sb_cmd(ctx, c), 300)
            ctx.say("rc", rc, c["id"])
        ok += attempt(ctx, c, go, lambda c=c: sb_done(ctx, c))
        time.sleep(0 if ctx.dry else 5)
    return ok


# ------------------------------------------------------------------ SC
def sc_cfg(ctx, c):
    base = json.load(open(os.path.join(ROOT, "configs", "sc_grids", "v4.json")))["base"]
    cfg = dict(base)
    cfg.update({"run_id": c["id"], "seed": c["seed"], "controller": "pid", "perception": c["perception"], "control": c["control"],
                "network": c["net"], "tracker": "sort", "carla_port": ctx.carla_port, "server_port": 10800,
                "cloud_port": SC_CLOUD_PORT, "cloud_host": ctx.addr, "gpu": "-1",
                "out_dir": os.path.join(ctx.out_root, "SC", c["id"]), "timeout_s": 600})
    return cfg


def sc_done(ctx, c):
    return os.path.exists(os.path.join(ctx.out_root, "SC", c["id"], "run_meta.json"))


def sc_remote_start(ctx, cfg):
    sys.path.insert(0, ROOT)
    from runners.sc.run_sc import build_params
    params = build_params(cfg)
    params["detector_weights"] = "$HOME/claspr_models/yolov8x.pt"
    params["log_dir"] = "$HOME/%s/sc_cloud_logs" % ctx.state
    ploc = "cloud"
    cloc = "cloud" if cfg["control"] == "cloud" else "local"
    pj = json.dumps(params).replace("$HOME", "__HOME__")
    cmd = ("pkill -f 'runners.sc.server[s] --role cloud' || true; mkdir -p %(st)s/sc_cloud_logs; cd %(repo)s && "
           "P=$(printf %%s %(pj)s | sed \"s|__HOME__|$HOME|g\") && "
           "CLASPR_SC_PARAMS=\"$P\" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%(gpu)s PYTHONPATH=%(repo)s PYTHONNOUSERSITE=1 "
           "PYTHONUNBUFFERED=1 setsid nohup %(py)s -m runners.sc.servers --role cloud --bind 0.0.0.0 --port %(port)d "
           "--perception-loc %(ploc)s --control-loc %(cloc)s > %(st)s/sc_cloud.log 2>&1 < /dev/null &" %
           dict(st=ctx.state, repo=ctx.repo, pj=shlex.quote(pj), gpu=ctx.gpu, py=ctx.sc_cloud_py, port=SC_CLOUD_PORT, ploc=ploc, cloc=cloc))
    ctx.ssh(cmd)
    if ctx.dry:
        return
    for _ in range(300):
        if "READY" in ctx.ssh("cat %s/sc_cloud.log 2>/dev/null || true" % ctx.state, check=False):
            return
        time.sleep(1)
    raise RuntimeError("remote SC cloud server not READY, see %s/sc_cloud.log on the H100" % ctx.state)


def run_sc(ctx, cells):
    ok = 0
    ctx.servers("stop")           # free the GPU for the cloud pipeline
    ctx.cur_model = None
    for c in cells:
        if should_skip(ctx, c, sc_done(ctx, c)):
            continue
        cfg = sc_cfg(ctx, c)

        def go():
            os.makedirs(cfg["out_dir"], exist_ok=True)
            cfgp = os.path.join(cfg["out_dir"], "run_cfg.json")
            json.dump(cfg, open(cfgp, "w"), indent=1) if not ctx.dry else None
            sc_remote_start(ctx, cfg)
            ctx.ensure_carla()
            rc = run_proc(ctx, [ctx.py, "-m", "runners.sc.run_sc", "--config", cfgp], cfg["timeout_s"] + 60)
            ctx.say("rc", rc, c["id"])
            if not ctx.dry:
                try:
                    out = ctx.ssh("cat %s/sc_cloud.log" % ctx.state, check=False)
                    open(os.path.join(cfg["out_dir"], "server_cloud_h100.log"), "w").write(out)
                except Exception:  # noqa: BLE001
                    pass
            ctx.ssh("pkill -f 'runners.sc.server[s] --role cloud' || true", check=False)
        ok += attempt(ctx, c, go, lambda c=c: sc_done(ctx, c))
        time.sleep(0 if ctx.dry else 5)
    return ok


# ------------------------------------------------------------------ SD
def sd_cmd(ctx, c):
    return [ctx.py, "-m", "runners.sd.run_batch", "--live", "--no-device", "--edge-host", ctx.addr, "--net", c["net"],
            "--reps", str(c["reps"]), "--policies", ",".join(c["policies"]), "--reveal-gap", str(c["gap"]),
            "--trigger", "time_window_rate", "--framing", "jpeg", "--carla-port", str(ctx.carla_port),
            "--label", "h100_g%d" % c["gap"], "--out-root", ctx.out_root]


def sd_marker(ctx, c):
    return os.path.join(ctx.out_root, "SD", ".done_%s" % c["id"])


def run_sd(ctx, cells):
    ok = 0
    todo = [c for c in cells if not should_skip(ctx, c, os.path.exists(sd_marker(ctx, c)))]
    if todo:
        ctx.servers("stop")
        ctx.servers("start", *SD_RUNGS)
        ctx.cur_model = None
    for c in todo:
        def go():
            ctx.ensure_carla()
            rc = run_proc(ctx, sd_cmd(ctx, c), 3600)
            ctx.say("rc", rc, c["id"])
            if rc == 0 and not ctx.dry:
                os.makedirs(os.path.dirname(sd_marker(ctx, c)), exist_ok=True)
                open(sd_marker(ctx, c), "w").write(time.strftime("%F %T\n"))
        ok += attempt(ctx, c, go, lambda c=c: os.path.exists(sd_marker(ctx, c)))
    return ok


# ------------------------------------------------------------------ summary
def read_csv(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def sb_rows(root, label, out_prefix, tier):
    subprocess.check_call([sys.executable, "-m", "analysis.fm_summary", "--root", root, "--label", label, "--out-prefix", out_prefix],
                          cwd=ROOT, stdout=subprocess.DEVNULL)
    return [r for r in read_csv(out_prefix + ".csv") if r.get("tier") == tier]


def sc_rows(root):
    sys.path.insert(0, ROOT)
    from analysis.sc2_postprocess import aggregate, summarize
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*", "run_meta.json"))):
        try:
            runs.append(summarize(os.path.dirname(d)))
        except Exception as e:  # noqa: BLE001
            print("skip", d, e)
    return aggregate(runs)


def sd_rows(batches):
    rows = []
    for b in batches:
        rows += read_csv(os.path.join(b, "summary.csv"))
    g = {}
    for r in rows:
        g.setdefault((r["policy"], r["net"], r.get("reveal_gap_m", "")), []).append(r)
    out = []
    for (pol, net, gap), rs in sorted(g.items()):
        def m(k):
            v = []
            for r in rs:
                try:
                    v.append(float(r[k]))
                except (KeyError, ValueError, TypeError):
                    pass
            return sum(v) / len(v) if v else ""
        out.append({"policy": pol, "net": net, "reveal_gap_m": gap, "reps": len(rs), "collided": m("collided"),
                    "min_gap_obstacle_m": m("min_gap_obstacle_m"), "lat_p50_EMERGENCY": m("lat_p50_EMERGENCY"),
                    "n_switches": m("n_switches")})
    return out


def write_summary(out_root, summ_dir, sd_ref_glob):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="h100sum_")
    allrows = []

    def add(suite, source, rows):
        for r in rows:
            allrows.append(dict(r, suite=suite, source=source))
    h = sb_rows(os.path.join(out_root, "SB"), "h100", os.path.join(tmp, "h100"), "cloud_h100")
    h += sb_rows(os.path.join(out_root, "SB"), "h100_dnn_era", os.path.join(tmp, "h100d"), "cloud_h100_dnn_era")
    a = [r for r in read_csv(os.path.join(summ_dir, "fm_rungs_sb.csv")) if r["tier"] == "cloud_shared_a6000"]
    scr = os.path.join(ROOT, "results", "SB")
    a += sb_rows(scr, "screen2", os.path.join(tmp, "a6000"), "cloud_a6000") if os.path.isdir(scr) else []
    add("SB", "h100", h)
    add("SB", "a6000", a)
    hs = sc_rows(os.path.join(out_root, "SC"))
    ref = [r for r in read_csv(os.path.join(summ_dir, "class_c_v2_groups.csv"))
           if r.get("placement") in ("cloud/cloud", "cloud/device") and r.get("controller") == "pid"]
    add("SC", "h100", hs)
    add("SC", "a6000", ref)
    hd = sd_rows(sorted(glob.glob(os.path.join(out_root, "SD", "h100_g*"))))
    for r in hd:
        if r["policy"] == "always_edge":
            r["policy"] = "always_cloud(h100)"
    refd = sd_rows(sorted(os.path.dirname(p) for p in glob.glob(sd_ref_glob)))
    add("SD", "h100", hd)
    add("SD", "a6000", [r for r in refd if r["policy"] in ("arbiter", "always_edge")])
    keys = ["suite", "source"] + sorted({k for r in allrows for k in r} - {"suite", "source"})
    with open(os.path.join(summ_dir, "h100_cloud_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
    prof = read_csv(os.path.join(summ_dir, "h100_profiling.csv"))
    prof_ref = {r["rung"]: r for r in read_csv(os.path.join(summ_dir, "profiling_rungs.csv"))}

    def f(x, nd=1):
        try:
            return ("%." + str(nd) + "f") % float(x)
        except (TypeError, ValueError):
            return "-"
    md = ["# H100 as the cloud tier: cells vs A6000 cloud_shared", "",
          "Generated by deploy/h100/cells.py summary. Source `h100`: model servers on the H100, real flash<->H100 link plus the wifi/5g "
          "delay line; `a6000`: existing cloud_shared rows (same scenes, trigger rule per their own label). Full columns: h100_cloud_cells.csv.", ""]
    md += ["## Offline profiling (batch 1, p50 total ms)", "", "| rung | H100 | A6000 |", "|---|---|---|"]
    for r in prof:
        md.append("| %s | %s | %s |" % (r["rung"], f(r.get("total_p50_ms")), f(prof_ref.get(r["rung"], {}).get("total_p50_ms"))))
    md += ["", "## SB (rung x scene x network)", "", "| source | rung | speed | obstacle | network | k | n | braked | stop_dist_m | collided | e2e_p50_ms |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in allrows if r["suite"] == "SB"), key=lambda r: (r.get("rung", ""), str(r.get("speed_mph")), r.get("obstacle", ""), r.get("network", ""), r["source"])):
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["source"], r.get("rung"), r.get("speed_mph"), r.get("obstacle"), r.get("network"), r.get("k"), r.get("n"),
            f(r.get("braked_mean"), 2), f(r.get("stop_distance_m_mean")), f(r.get("collided_mean"), 2), f(r.get("e2e_ms_p50_mean"))))
    md += ["", "## SC (Class C cloud perception, PID)", "", "| source | placement | network | reps | collision | bumper_gap_min | gap_err_rms | rtt_p50 | infer_p50 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in allrows if r["suite"] == "SC"), key=lambda r: (r.get("placement", ""), r.get("network", ""), r["source"])):
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["source"], r.get("placement"), r.get("network"), r.get("reps"), f(r.get("collision"), 2), f(r.get("bumper_gap_min")),
            f(r.get("gap_err_rms"), 2), f(r.get("lat_rtt_p50")), f(r.get("lat_infer_p50"))))
    md += ["", "## SD (reveal gap 50 m)", "", "| source | policy | net | gap | reps | collided | min_gap_m | EMERGENCY lat p50 | switches |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in allrows if r["suite"] == "SD"), key=lambda r: (r["policy"], r["net"], r["source"])):
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["source"], r["policy"], r["net"], r["reveal_gap_m"], r["reps"],
                  f(r["collided"], 2), f(r["min_gap_obstacle_m"]), f(r["lat_p50_EMERGENCY"]), f(r["n_switches"], 1)))
    open(os.path.join(summ_dir, "h100_cloud_cells.md"), "w").write("\n".join(md) + "\n")
    print("wrote", os.path.join(summ_dir, "h100_cloud_cells.md"), len(allrows), "rows")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("verb", choices=["plan", "run", "summary"])
    ap.add_argument("--suite", default="all", choices=["sb", "sc", "sd", "all"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--h100", default=os.environ.get("H100_SSH", ""), help="USER@HOST ssh target ('local': servers on this machine)")
    ap.add_argument("--addr", default=os.environ.get("H100_ADDR", ""), help="address the client connects to (default: host of --h100)")
    ap.add_argument("--h100-repo", default="claspr", help="repo path on the H100 (relative to its $HOME)")
    ap.add_argument("--h100-state", default=".claspr_h100")
    ap.add_argument("--gpu", default="0", help="H100 GPU index")
    ap.add_argument("--carla-port", type=int, default=2700)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results", "h100_cells"))
    ap.add_argument("--summaries", default=os.path.join(ROOT, "results", "summaries"))
    ap.add_argument("--sd-ref", default=os.path.join(os.path.dirname(ROOT), "claspr*/results/SD/sweep_*/summary.csv"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args(argv)
    if a.verb == "plan":
        cells = plan(a.suite, a.reps)
        for c in cells:
            print(c["suite"], c["id"])
        print(len(cells), "cells")
        return 0
    if a.verb == "summary":
        write_summary(a.out_root, a.summaries, a.sd_ref)
        return 0
    if not a.h100:
        sys.exit("--h100 USER@HOST required (or H100_SSH)")
    ctx = Ctx(a)
    ctx.say("cells: suite=%s reps=%d h100=%s addr=%s out=%s%s" % (a.suite, a.reps, ctx.h100, ctx.addr, ctx.out_root, " DRY" if ctx.dry else ""))
    if not ctx.dry:
        os.makedirs(ctx.out_root, exist_ok=True)
    try:
        if a.suite in ("sb", "all"):
            run_sb(ctx, plan_sb(a.reps))
        if a.suite in ("sc", "all"):
            run_sc(ctx, plan_sc(a.reps))
        if a.suite in ("sd", "all"):
            run_sd(ctx, plan_sd(a.reps))
    finally:
        try:
            ctx.servers("stop")
        except Exception:  # noqa: BLE001
            pass
        ctx.stop_carla()
    left = [c for c in plan(a.suite, a.reps) if not cell_done(ctx, c)]
    ctx.say("unfinished cells:", len(left))
    return 0 if not left or ctx.dry else 3


def cell_done(ctx, c):
    return {"sb": sb_done, "sc": sc_done, "sd": lambda x, y: os.path.exists(sd_marker(x, y))}[c["suite"]](ctx, c)


if __name__ == "__main__":
    sys.exit(main())
