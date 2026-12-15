"""Offline profiling of one rung on saved SB frames (run under the A6000 lock, one model per hold).

  flock -x /tmp/claspr_a6000.lock env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     <env>/bin/python -m analysis.profiling.run_profile --model gdino_tiny \
        --frames-dir RUN/frames --gt RUN/gt_frames.csv --out results/summaries/profiling/raw

Pass 1 (accuracy): every frame in --frames-dir (optionally --stride), detections stored.
Pass 2 (latency):  --lat-n frames sampled evenly, after --warmup calls, batch size 1.
Writes <out>/<tag>_<model>.csv (per frame, both passes) and <out>/<tag>_<model>.json (run meta).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import time

import cv2
import numpy as np


def gpu_used_mb(idx=None):
    try:
        env_idx = os.environ.get("CUDA_VISIBLE_DEVICES", "1").split(",")[0]
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]).decode()
        for line in out.strip().splitlines():
            i, m = [x.strip() for x in line.split(",")]
            if i == (idx if idx is not None else env_idx):
                return float(m)
    except Exception:
        pass
    return None


def snapshot():
    """GPU compute apps + load average, to prove the A6000 was not shared during the profile."""
    try:
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory",
                                        "--format=csv,noheader"]).decode().strip().splitlines()
    except Exception as e:
        apps = ["error: %s" % e]
    return {"time": time.strftime("%H:%M:%S"), "compute_apps": apps, "loadavg": os.getloadavg(),
            "uptime": subprocess.check_output(["uptime"]).decode().strip()}


A6000_BUS = "00000000:02:00.0"


def foreign_on_a6000(snap, own_pids):
    out = []
    for l in snap["compute_apps"]:
        f = [x.strip() for x in l.split(",")]
        if len(f) >= 2 and f[0].upper().endswith("02:00.0") and f[1].isdigit() and int(f[1]) not in own_pids:
            out.append(l)
    return out


def own_pids():
    # this process and its children (vLLM engine runs in-process, but be safe)
    pids = {os.getpid()}
    try:
        out = subprocess.check_output(["pgrep", "-P", str(os.getpid())]).decode().split()
        pids |= {int(x) for x in out}
    except Exception:
        pass
    return pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="TAG=frames_dir ...; every run gets an accuracy pass; latency sample spans all runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--lat-n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from runners.fm.backends import make_backend

    runs = [kv.split("=", 1) for kv in a.runs]
    runfiles = {}
    for tag, d in runs:
        fl = sorted(glob.glob(os.path.join(d, "cap_*.png")))[::a.stride]
        runfiles[tag] = fl[:a.max_frames] if a.max_frames else fl
    files = runfiles[runs[0][0]]
    os.makedirs(a.out, exist_ok=True)
    snap0 = snapshot()
    be = make_backend(a.model)
    base_mb = gpu_used_mb()
    t0 = time.time()
    be.load()
    load_s = time.time() - t0
    after_load_mb = gpu_used_mb()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    def read(f):
        return cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)

    # warm-up (also real frames so shapes match)
    for f in files[:a.warmup]:
        be.detect(read(f))

    rows = []

    def run(f, phase, tag):
        fr = read(f)
        t = time.perf_counter()
        dets, tim = be.detect(fr)
        wall = (time.perf_counter() - t) * 1000
        rows.append({"tag": tag, "phase": phase, "cap_idx": int(os.path.basename(f)[4:-4]), "wall_ms": wall,
                     "timing": json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in tim.items()}),
                     "detections": json.dumps([{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()} for d in dets]),
                     "raw": getattr(be, "last_raw", "")})

    for tag, _ in runs:
        for f in runfiles[tag]:
            run(f, "acc", tag)
    peak_acc_mb = gpu_used_mb()
    allf = [f for t, _ in runs for f in runfiles[t]]  # sample over all runs (runs may have <200 frames)
    lat_files = [allf[i] for i in np.linspace(0, len(allf) - 1, min(a.lat_n, len(allf))).astype(int)]
    for f in lat_files:
        run(f, "lat", "lat")
    peak_torch = None
    try:
        import torch
        if torch.cuda.is_available():
            peak_torch = torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        pass
    end_mb = gpu_used_mb()
    snap1 = snapshot()
    own = own_pids()
    foreign = [l for sn in (snap0, snap1) for l in foreign_on_a6000(sn, own)]
    path = os.path.join(a.out, "all_%s" % a.model)
    with open(path + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = {"model": a.model, "runs": {t: len(v) for t, v in runfiles.items()}, "n_frames": len(files), "n_lat": len(lat_files), "warmup": a.warmup,
            "load_s": load_s, "gpu_used_mb_before": base_mb, "gpu_used_mb_after_load": after_load_mb,
            "gpu_used_mb_end": end_mb, "gpu_used_mb_after_acc": peak_acc_mb,
            "torch_peak_alloc_mb": peak_torch, "parse_failures": getattr(be, "parse_failures", None)}
    meta.update({"snapshot_start": snap0, "snapshot_end": snap1, "foreign_a6000_procs": foreign,
                 "contaminated": bool(foreign)})
    meta.update(be.meta())
    json.dump(meta, open(path + ".json", "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
