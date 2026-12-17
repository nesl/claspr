"""One Class A run: model server + client against a running CARLA, then post-processing.

    python -m runners.sa.run --tier cloud --rep 1 [--carla-port 2200 --server-port 10100]
Run it under `flock -x /tmp/claspr_a6000.lock` (scene setup included).
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import yaml
from runners.depth_codec import MODES
from runners.paths import ORIN_HOST

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git_info():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT] + list(a), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {"hash": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=["cloud", "edge", "device"])
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=2200)
    ap.add_argument("--server-host", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=10100)
    ap.add_argument("--model-gpu", type=int, default=1)
    ap.add_argument("--send-policy", default=None, choices=["latest_only", "fifo_all"])
    ap.add_argument("--orin-host", default=ORIN_HOST)
    ap.add_argument("--orin-port", type=int, default=10530)
    ap.add_argument("--device-model", default=None)   # device tier detector name for the run id/meta (default: SA.yaml tiers.device.model)
    ap.add_argument("--depth-encoding", default=None, choices=sorted(MODES))   # round-trip the depth through this code before sending (default: float depth as decoded)
    ap.add_argument("--save-depth", type=int, default=0)   # rep 1 only: save this many float32 depth frames (metres) with ground truth
    ap.add_argument("--depth-stride", type=int, default=2)
    ap.add_argument("--depth-dir", default=None)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--scenario-file", default=os.path.join(ROOT, "configs/scenarios/SA.yaml"))
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else 1000 + a.rep
    random.seed(seed); np.random.seed(seed)

    scn = yaml.safe_load(open(a.scenario_file))
    tier = dict(scn["tiers"][a.tier])
    if a.tier == "device" and a.device_model:
        tier["model"] = a.device_model
    weights = os.path.join(os.path.expanduser("~/claspr_models"), tier["weights"])
    run_id = "SA_%s_%s_rep%d_%s" % (a.tier, tier["model"], a.rep, a.label)
    out = os.path.join(a.out_root, "SA", run_id)
    os.makedirs(out, exist_ok=True)

    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.model_gpu), PYTHONPATH=ROOT)
    ready = os.path.join(out, "server.ready")
    if os.path.exists(ready):
        os.remove(ready)
    if a.tier == "device":   # detector on the real Orin (JPEG over the link), depth + speed on flash: runners/orin/sa_proxy.py
        cmd = [sys.executable, "-m", "runners.orin.sa_proxy", "--scenario", a.scenario_file, "--port", str(a.server_port), "--out-dir", out,
               "--ready-file", ready, "--warmup", str(scn["detector"]["warmup_calls"]), "--orin-host", a.orin_host, "--orin-port", str(a.orin_port)]
    else:
        cmd = [sys.executable, "-m", "runners.sa.server", "--weights", weights, "--scenario", a.scenario_file,
               "--port", str(a.server_port), "--out-dir", out, "--ready-file", ready,
               "--warmup", str(scn["detector"]["warmup_calls"])]
    srv_log = open(os.path.join(out, "server.log"), "w")
    srv = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=srv_log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while not os.path.exists(ready) and time.time() - t0 < 240 and srv.poll() is None:
        time.sleep(0.5)
    if not os.path.exists(ready):
        srv.kill()
        raise SystemExit("model server did not become ready; see %s/server.log" % out)

    sys.path.insert(0, ROOT)
    from runners.sa.client import SAClient
    cl = SAClient(scn, a, out)
    reason = "error"
    try:
        cl.setup_scene()
        cl.connect()
        reason = cl.run()
    finally:
        cl.finish()
        try:
            cl.sock.close()
        except Exception:
            pass
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv_log.close()

    meta = {
        "run_id": run_id, "scenario": "SA", "tier": a.tier, "model": tier["model"], "weights": weights,
        "format": tier["format"], "rep": a.rep, "seed": seed, "send_policy": cl.policy,
        "camera_fps": cl.camera_fps, "depth_encoding": a.depth_encoding, "warmup_calls": scn["detector"]["warmup_calls"], "network": "none",
        "emulated": False, "git": git_info(), "end_reason": reason,
        "carla": {"image": os.environ.get("CARLA_IMAGE", "carlasim/carla:0.9.15"), "port": a.carla_port,
                  "flags": "-RenderOffScreen -quality-level=Epic -ResX=1280 -ResY=720 -benchmark -fps=20 -nosound",
                  "settings": str(cl.world_settings)},
        "gpus": {"carla": "device=0 (RTX 3090 Ti)", "model": ("Jetson AGX Orin (TensorRT FP16, %s:%d)" % (a.orin_host, a.orin_port)) if a.tier == "device" else "index %d (RTX A6000)" % a.model_gpu},
        "host": platform.node(), "python": platform.python_version(), "scenario_config": scn,
        "pairing": cl.pair_stats, "pair_rejects": cl.pair_rejects,
        "target_bbox_extent_offset": [cl.bbox[0], cl.bbox[1], cl.bbox[2], list(cl.bbox[3])],
    }
    try:
        import torch, ultralytics
        meta["torch"], meta["ultralytics"], meta["cuda"] = torch.__version__, ultralytics.__version__, torch.version.cuda
        import tensorrt
        meta["tensorrt"] = tensorrt.__version__
    except Exception:
        pass
    if weights.endswith(".engine") and os.path.exists(weights + ".meta.json"):
        meta["engine_build"] = json.load(open(weights + ".meta.json"))
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1, default=str)
    from analysis.sa_postprocess import postprocess
    postprocess(out, scn, video_every=scn.get("video_every_n_frames", 5))
    print(out)


if __name__ == "__main__":
    main()
