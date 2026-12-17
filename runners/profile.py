"""TIMED profile of backends on the common 200-frame set. Run exclusively on the A6000 (SOP section 7):

    bash runners/gpulock.sh python -m runners.profile --frames DIR MODEL [MODEL ...] --out CSV [--reps 5]

Models are runners.fm.backends.make_backend names. All named backends are loaded, warmed up (--warmup frames,
discarded), then the passes over the frames are interleaved: rep 1 of every backend, rep 2 of every backend, ...
Per backend the CSV gives the median of per-rep medians, the min and max of the rep medians (spread) and the
p99 over all frames, for total latency (preprocess + model + postprocess) and for TTFT (prefill_ms, VLMs only).
GPU state (processes other than ours, SM clock, temperature, power) is read before and after every pass; a
foreign process marks the backend SUSPECT.
"""
import argparse
import csv
import os
import subprocess
import time

import numpy as np
from PIL import Image

from runners.fm.backends import make_backend

GPU = os.environ.get("A6000_INDEX", "1")


def smi(*args):
    return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()


def gpu_state():
    uuid = smi("-i", GPU, "--query-gpu=uuid")
    apps = smi("--query-compute-apps=pid,gpu_uuid").split("\n")
    pids = {int(x.split(",")[0]) for x in apps if x.strip() and x.split(",")[1].strip() == uuid}
    clk, temp, pw = (float(v) for v in smi("-i", GPU, "--query-gpu=clocks.sm,temperature.gpu,power.draw").split(","))
    return pids, clk, temp, pw


def load_frames(d):
    names = [r["file"] for r in csv.DictReader(open(os.path.join(d, "..", "selection.csv")))]
    return [np.array(Image.open(os.path.join(d, n)).convert("RGB")) for n in names]


def one_pass(be, frames):
    tot, ttft = [], []
    for f in frames:
        _, t = be.detect(f)
        tot.append(t["preprocess_ms"] + t["model_ms"] + t["postprocess_ms"])
        if "prefill_ms" in t:
            ttft.append(t["prefill_ms"])
    return tot, ttft


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--note", default="", help="label stored in every CSV row")
    a = ap.parse_args()
    frames = load_frames(a.frames)
    mine = os.getpid()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    pids, *_ = gpu_state()
    assert pids <= {mine}, "foreign process on the A6000: %s" % sorted(pids - {mine})
    bes = [make_backend(m).load() for m in a.models]
    for be in bes:
        for f in (frames * a.warmup)[:a.warmup]:
            be.detect(f)
    res = {m: {"tot": [], "ttft": [], "sus": False, "clk": [], "temp": [], "pw": []} for m in a.models}
    for rep in range(a.reps):
        for m, be in zip(a.models, bes):
            tot, ttft = one_pass(be, frames)
            pids, clk, temp, pw = gpu_state()
            r = res[m]
            r["tot"].append(tot)
            r["ttft"].append(ttft)
            r["sus"] |= bool(pids - {mine})
            r["clk"].append(clk); r["temp"].append(temp); r["pw"].append(pw)
    with open(a.out, "a", newline="") as fh:
        w = None
        for m, r in res.items():
            med = [float(np.median(t)) for t in r["tot"]]
            tt = [float(np.median(t)) for t in r["ttft"] if t]
            row = {"model": m, "n_frames": len(frames), "reps": a.reps, "status": "SUSPECT" if r["sus"] else "ok",
                   "total_ms_med": float(np.median(med)), "total_ms_repmin": min(med), "total_ms_repmax": max(med),
                   "total_ms_p99": float(np.percentile(np.concatenate(r["tot"]), 99)),
                   "ttft_ms_med": float(np.median(tt)) if tt else "", "ttft_ms_repmax": max(tt) if tt else "",
                   "sm_clock_mhz": float(np.median(r["clk"])), "temp_c": max(r["temp"]), "power_w": float(np.median(r["pw"])),
                   "device": "edge_a6000", "note": a.note, "commit": commit, "time": time.strftime("%Y-%m-%d %H:%M")}
            if w is None:
                w = csv.DictWriter(fh, list(row))
                if fh.tell() == 0:
                    w.writeheader()
            w.writerow(row)
            print(row, flush=True)
