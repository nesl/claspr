"""Orin variant of run_experiment: the model server runs NATIVELY on the Orin (over ssh, TensorRT engine built there); CARLA + client stay on flash.
Original doc: One SB run: start the model server, run the client against a running CARLA, write logs.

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
from runners.paths import ORIN_HOST, ORIN_SSH

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORIN = ORIN_SSH


def git_info():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT] + list(a), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {"hash": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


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


ORIN_STATIC = {"board": "NVIDIA Jetson AGX Orin Developer Kit", "l4t": "R36 rev 5.0 (nvidia-l4t-core 36.5.0), JetPack 6.x", "cuda": "12.6", "tensorrt": "10.3.0.30",
               "torch": "2.11.0+cu126", "ultralytics": "8.3.253", "engine": "yolo11m FP16 640 static, built on the Orin (runners/orin/build_engine.py)",
               "model_server": "runners/orin/server_orin.py (annotate off)"}


def measure_rtt(n=30):
    import re
    try:
        o = subprocess.check_output(["ping", "-c", str(n), "-i", "0.2", ORIN_HOST], text=True)
        m = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", o)
        return {"min": float(m.group(1)), "avg": float(m.group(2)), "max": float(m.group(3)), "mdev": float(m.group(4)), "n": n}
    except Exception as e:
        return {"error": str(e)}


def add_orin_meta(out, rtt):
    import subprocess as sp
    mp = os.path.join(out, "run_meta.json")
    meta = json.load(open(mp))
    try:
        mode = sp.check_output(["ssh", ORIN, "nvpmodel -q | tr '\\n' ' '"], text=True).strip()
    except Exception:
        mode = None
    tg = None
    try:
        sys.path.insert(0, ROOT)
        tg = json.loads(sp.check_output([sys.executable, os.path.join(ROOT, "runners/orin/summarize_tegra.py"), os.path.join(out, "server")], text=True))
    except Exception as e:
        tg = {"error": str(e)}
    st = dict(ORIN_STATIC)
    if meta.get("model") != "yolo11m":
        st["engine"] = None; st["model_server"] = "runners/orin/service.py (persistent), backend per meta.model; see docs/orin_bringup.md"
    meta["orin"] = dict(st, power_mode=mode, tegrastats_server_run=tg, flash_orin_rtt_ms=rtt,
                        network_note="real flash<->Orin LAN RTT (above) is always present; the NetWaggle wifi/5g delays of the delay line (if --network is not none) are applied ON TOP of it")
    meta["emulated"] = False
    json.dump(meta, open(mp, "w"), indent=1, default=str)
    from runners.orin.clockfix import fix
    meta["orin"]["clock_offset_ms"] = fix(out)
    json.dump(meta, open(mp, "w"), indent=1, default=str)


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
    ap.add_argument("--model-gpu", type=int, default=1)       # nvidia-smi index (A6000)
    ap.add_argument("--pad-orin", action="store_true")        # device emulation: pad to Ch3 Orin server-time samples
    ap.add_argument("--send-policy", default=None, choices=["latest_only", "fifo_all"])
    ap.add_argument("--camera-fps", type=float, default=None)
    ap.add_argument("--control-hz", type=float, default=0)    # 0 = unpaced loop (legacy); >0 = one control step per 1/hz s
    ap.add_argument("--trigger", default=None, choices=["time_window", "time_window_rate", "frames_3", "dnn_era"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--window-s", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--save-frames", action="store_true")      # every captured frame + ground truth
    ap.add_argument("--skip-rtt-probe", action="store_true")   # do not ping the Orin before the run
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout-s", type=float, default=120)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    rtt = None if a.skip_rtt_probe else measure_rtt()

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
    trig = {"trigger": a.trigger or det.get("trigger", "time_window"), "k": a.k or det.get("k", 3),
            "window_s": a.window_s or det.get("window_s", 0.3)}
    pad_file = os.path.join(ROOT, "configs/latency/orin_yolo11m_server_time_ms.txt") if a.pad_orin else None
    rout = "~/claspr/results/server_runs/%s" % run_id
    ready_remote = rout + "/server.ready"
    srv_cmd = ("source ~/claspr/env.sh; mkdir -p %s; rm -f %s; cd ~/claspr/repo; "
               "tegrastats --interval 200 --logfile %s/server.tegra & TP=$!; "
               "$CLASPR_PY -m runners.orin.server_orin --model %s --weights ~/claspr/models/%s_fp16_orin.engine --host 0.0.0.0 --port %d --out-dir %s "
               "--extra-delay-ms %s --roi %s --conf %s --trigger %s --k %s --window-s %s --ready-file %s --pad-seed %d --warmup %d --annotate 0; kill $TP") % (
        rout, ready_remote, rout, a.model, a.model, a.server_port, rout, scn["detector"]["server_extra_delay_ms"],
        " ".join(str(v) for v in scn["detector"]["roi_center_x_px"]), scn["detector"]["conf"], trig["trigger"], trig["k"], trig["window_s"],
        ready_remote, a.seed, a.warmup if a.warmup is not None else scn["detector"].get("warmup_calls", 0))
    srv_log = open(os.path.join(out, "server.log"), "w")
    srv = subprocess.Popen(["ssh", ORIN, srv_cmd], stdout=srv_log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 300 and srv.poll() is None:
        if subprocess.call(["ssh", ORIN, "test -f %s" % ready_remote]) == 0:
            break
        time.sleep(1.0)
    else:
        srv.kill()
        raise SystemExit("orin model server did not become ready; see %s/server.log" % out)
    a.server_host = ORIN_HOST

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
        subprocess.call(["rsync", "-a", "%s:%s/" % (ORIN, rout), out + "/"])

    meta = {
        "run_id": run_id, "scenario": a.scenario, "tier": a.tier, "network": a.network, "model": a.model,
        "rep": a.rep, "seed": a.seed, "speed_mph": a.speed_mph, "vehicle": a.vehicle, "obstacle": a.obstacle,
        "send_policy": cl.policy, "camera_fps": cl.camera_fps, "control_hz": a.control_hz,
        "warmup_calls": a.warmup if a.warmup is not None else scn["detector"].get("warmup_calls", 0),
        "trigger": trig["trigger"], "trigger_k": trig["k"], "trigger_window_s": trig["window_s"],
        "trigger_frame_time": "capture_wall" if trig["trigger"] != "frames_3" else None,
        "emulated": False, "emulation": None,
        "pad_file": pad_file, "trace": trace_path, "trace_start_index": trace.start,
        "trace_md5": md5(trace_path) if trace_path else None, "trace_len": len(trace.vals) if trace.vals else 0,
        "delay_split": "RTT/2 per direction", "frames_dir": frames_dir,
        "git": git_info(), "end_reason": reason,
        "carla": {"image": os.environ.get("CARLA_IMAGE", "carlasim/carla:0.9.15"), "port": a.carla_port,
                  "flags": "-RenderOffScreen -quality-level=Epic -ResX=1280 -ResY=720 -benchmark -fps=20 -nosound",
                  "settings": str(cl.world_settings)},
        "gpus": {"carla": "device=0 (RTX 3090 Ti)", "model": "Jetson AGX Orin (native, TensorRT FP16 engine built on the Orin)"}, "orin_server": True,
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
    try:
        add_orin_meta(out, rtt)
    except Exception as e:
        print("orin meta failed", e)
    print(out)


if __name__ == "__main__":
    main()
