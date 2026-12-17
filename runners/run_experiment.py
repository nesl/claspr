"""One SB run: start the model server, run the client against a running CARLA, write logs.

    python -m runners.run_experiment --scenario SB --tier edge_a6000 --network none \
        --model yolo11x --rep 1 --seed 1000 [--pad-orin]
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import yaml
from runners.paths import HF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_info():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT] + list(a), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {"hash": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


class RemoteServer:
    """Model server already running on another host (deploy/h100/servers.sh). Nothing is spawned; after the run
    the server's per-run log dir is fetched with rsync so postprocess sees server_frames.csv."""
    def __init__(self, logs_spec, out):
        self.spec, self.out = logs_spec, out
        host, _, path = logs_spec.partition(":")
        self.run_dir = subprocess.check_output(["ssh", host, "cat", path + "/current_run"], text=True).strip() if logs_spec else None
        self.host = host

    def poll(self):
        return None

    def kill(self):
        pass

    def wait(self, timeout=None):
        time.sleep(3.0)   # the server exits after the brake / disconnect and flushes its logs
        if self.run_dir:
            subprocess.call(["rsync", "-a", "%s:%s/" % (self.host, self.run_dir), self.out + "/"])


# Foundation-model rungs are served by runners.fm.server in their own conda env.
FM_RUNGS = {"yoloworld": "claspr-det", "gdino_tiny": "claspr-det", "gdino_base": "claspr-det", "detr": "claspr-det",
            "qwen3b_grounding": "claspr-vlm", "qwen3b_decision": "claspr-vlm",
            "qwen7b_decision": "claspr-vlm"}


def md5(path):
    import hashlib
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def wait_port(host, port, timeout=120):
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = socket.socket()
        s.settimeout(0.5)
        try:
            s.connect((host, port)); s.close(); return True
        except OSError:
            time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="SB")
    ap.add_argument("--tier", default="edge_a6000")
    ap.add_argument("--network", default="none")
    ap.add_argument("--model", default="yolo11x")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--speed-mph", type=float, default=40)
    ap.add_argument("--vehicle", default="audi.tt")
    ap.add_argument("--obstacle", default="car")
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=2100)
    ap.add_argument("--server-host", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=10000)
    ap.add_argument("--remote-server", action="store_true")   # server already running at --server-host/--server-port (deploy/h100)
    ap.add_argument("--remote-logs", default="")              # USER@HOST:DIR of servers.sh state for the rung, to fetch server logs
    ap.add_argument("--model-gpu", type=int, default=1)       # nvidia-smi index (A6000)
    ap.add_argument("--pad-file", default=None)               # server-time samples (ms, one per line) to pad to (e.g. real Orin profile)
    ap.add_argument("--timeout-ready", type=float, default=None)
    ap.add_argument("--pad-orin", action="store_true")        # device emulation: pad to Ch3 Orin server-time samples
    ap.add_argument("--framing", default=None, choices=["pickle", "jpeg"])   # camera frame wire format (default: SB.yaml client.framing)
    ap.add_argument("--send-policy", default=None, choices=["latest_only", "fifo_all"])
    ap.add_argument("--camera-fps", type=float, default=None)
    ap.add_argument("--control-hz", type=float, default=0)    # 0 = unpaced loop (legacy); >0 = one control step per 1/hz s
    ap.add_argument("--trigger", default=None, choices=["time_window", "time_window_rate", "frames_3", "dnn_era"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--window-s", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--save-frames", action="store_true")      # every captured frame + ground truth
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout-s", type=float, default=120)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()

    scn = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/%s.yaml" % a.scenario)))
    net_cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/network.yaml")))
    tiers = yaml.safe_load(open(os.path.join(ROOT, "configs/tiers.yaml")))
    run_id = "%s_%s_%s_%dmph_%s_%s_rep%d_%s" % (
        a.scenario, a.tier, a.model, a.speed_mph, a.obstacle, a.network, a.rep, a.label or "run")
    out = os.path.join(a.out_root, a.scenario, run_id)
    os.makedirs(out, exist_ok=True)

    trace_path = None
    prof = net_cfg["profiles"].get(a.network, {})
    if prof.get("trace"):
        trace_path = os.path.join(ROOT, "configs", prof["trace"])
    from runners.netdelay import DelayTrace
    trace = DelayTrace(trace_path, seed=a.seed, random_start=net_cfg.get("random_start_index", True))

    det = scn["detector"]
    tkind = a.trigger or det.get("trigger", "time_window_rate")
    tname = tkind
    tkind = {"dnn_era": "time_window"}.get(tkind, tkind)
    trig = {"trigger": tkind, "k": a.k or (3 if tkind == "frames_3" else det.get("k", 2)),
            "window_s": a.window_s or det.get("window_s", 0.5)}
    pad_file = a.pad_file or (os.path.join(ROOT, "configs/latency/orin_yolo11m_server_time_ms.txt") if a.pad_orin else None)
    framing = a.framing or scn.get("client", {}).get("framing", "pickle")
    is_fm = a.model in FM_RUNGS
    srv_py = os.path.expanduser("~/miniconda3/envs/%s/bin/python" % FM_RUNGS[a.model]) if is_fm else sys.executable
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.model_gpu),
               PYTHONPATH=ROOT)
    if is_fm:
        env.update(PYTHONNOUSERSITE="1", HF_HOME=HF, VLLM_ENABLE_V1_MULTIPROCESSING="0",
                   TOKENIZERS_PARALLELISM="false")
    ready = os.path.join(out, "server.ready")
    if os.path.exists(ready):
        os.remove(ready)
    cmd = [srv_py, "-m", "runners.fm.server" if is_fm else "runners.model_server", "--model", a.model, "--port", str(a.server_port),
           "--out-dir", out, "--extra-delay-ms", str(scn["detector"]["server_extra_delay_ms"]),
           "--roi", *[str(v) for v in scn["detector"]["roi_center_x_px"]], "--conf", str(scn["detector"]["conf"]),
           "--trigger", trig["trigger"], "--k", str(trig["k"]),
           "--window-s", str(trig["window_s"]), "--ready-file", ready,
           "--pad-seed", str(a.seed),
           "--warmup", str(a.warmup if a.warmup is not None else scn["detector"].get("warmup_calls", 0))]
    if pad_file:
        cmd += ["--pad-file", pad_file]
    srv_log = open(os.path.join(out, "server.log"), "w")
    if a.remote_server:
        srv = RemoteServer(a.remote_logs, out)
        open(ready, "w").write("remote\n")
    else:
        srv = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=srv_log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while not os.path.exists(ready) and time.time() - t0 < (a.timeout_ready or (900 if is_fm else 180)) and srv.poll() is None:
        time.sleep(0.5)
    if not os.path.exists(ready):
        srv.kill()
        raise SystemExit("model server did not become ready; see %s/server.log" % out)

    sys.path.insert(0, ROOT)
    from runners.client import SBClient
    frames_dir = os.path.join(a.out_root, "frames", run_id) if a.save_frames else None
    cl = SBClient(scn, a, out, delay_trace=trace, frames_dir=frames_dir)
    reason = "error"
    try:
        cl.setup_scene()
        time.sleep(1.0)                      # let the world settle after spawn
        cl.connect()
        reason = cl.run()
    finally:
        cl.finish()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv_log.close()

    meta = {
        "run_id": run_id, "scenario": a.scenario, "tier": a.tier, "network": a.network, "model": a.model,
        "rep": a.rep, "seed": a.seed, "speed_mph": a.speed_mph, "vehicle": a.vehicle, "obstacle": a.obstacle,
        "send_policy": cl.policy, "camera_fps": cl.camera_fps, "control_hz": a.control_hz,
        "warmup_calls": a.warmup if a.warmup is not None else scn["detector"].get("warmup_calls", 0),
        "trigger": trig["trigger"], "trigger_name": tname, "trigger_k": trig["k"], "trigger_window_s": trig["window_s"],
        "trigger_frame_time": "capture_wall" if trig["trigger"] != "frames_3" else None, "framing": framing,
        "emulated": bool(pad_file), "emulation": ("orin_yolo11m_server_time_padding" if a.pad_orin else "server_time_padding:" + pad_file) if pad_file else None,
        "server": "runners.fm.server" if is_fm else "runners.model_server", "server_python": srv_py,
        "pad_file": pad_file, "trace": trace_path, "trace_start_index": trace.start,
        "trace_md5": md5(trace_path) if trace_path else None, "trace_len": len(trace.vals) if trace.vals else 0,
        "delay_split": "RTT/2 per direction", "frames_dir": frames_dir,
        "git": git_info(), "end_reason": reason,
        "carla": {"image": os.environ.get("CARLA_IMAGE", "carlasim/carla:0.9.15"), "port": a.carla_port,
                  "flags": "-RenderOffScreen -quality-level=Epic -ResX=1280 -ResY=720 -benchmark -fps=20 -nosound",
                  "settings": str(cl.world_settings)},
        "gpus": {"carla": "device=0 (RTX 3090 Ti)", "model": "index %d (RTX A6000)" % a.model_gpu},
        "host": platform.node(), "python": platform.python_version(),
        "scenario_config": scn, "tier_config": tiers["tiers"].get(a.tier),
    }
    try:
        import torch, ultralytics
        meta["torch"], meta["ultralytics"] = torch.__version__, ultralytics.__version__
    except Exception:
        pass
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1, default=str)
    from analysis.postprocess import postprocess
    postprocess(out, scn, video_every=scn.get("video_every_n_frames", 5))
    print(out)


if __name__ == "__main__":
    main()
