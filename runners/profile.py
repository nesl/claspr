"""TIMED profile of backends on the common 200-frame set. Run exclusively on the A6000 (SOP section 7):

    bash runners/gpulock.sh python -m runners.profile --frames DIR MODEL [MODEL ...] --out CSV [--reps 5]

Models are runners.fm.backends.make_backend names. All named backends are loaded, warmed up (--warmup frames,
discarded), then the passes over the frames are interleaved: rep 1 of every backend, rep 2 of every backend, ...
Per backend the CSV gives the median of per-rep medians, the min and max of the rep medians (spread) and the
p99 over all frames, for total latency (preprocess + model + postprocess; columns total_ms_*), for each part of it
(pre_ms_*, model_ms_*, post_ms_*, the same four aggregates) and for TTFT (prefill_ms, VLMs only).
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
    """Frames listed in <d>/../selection.csv; the parent is taken by name, so a ``frames`` symlink keeps its own selection."""
    names = [r["file"] for r in csv.DictReader(open(os.path.normpath(os.path.join(d, "..", "selection.csv"))))]
    return [np.array(Image.open(os.path.join(d, n)).convert("RGB")) for n in names]


def one_pass(be, frames):
    """Per-frame latencies of one pass: total and its preprocess, model and postprocess parts, and TTFT (VLMs)."""
    out = {k: [] for k in ("tot", "pre", "model", "post", "ttft")}
    for f in frames:
        _, t = be.detect(f)
        out["tot"].append(t["preprocess_ms"] + t["model_ms"] + t["postprocess_ms"])
        out["pre"].append(t["preprocess_ms"])
        out["model"].append(t["model_ms"])
        out["post"].append(t["postprocess_ms"])
        if "prefill_ms" in t:
            out["ttft"].append(t["prefill_ms"])
    return out


def aggregate(name, passes):
    """``{name_ms_med, _repmin, _repmax, _p99}``: median of the per-rep medians, their spread, p99 over all frames."""
    med = [float(np.median(p)) for p in passes]
    return {name + "_ms_med": float(np.median(med)), name + "_ms_repmin": min(med), name + "_ms_repmax": max(med),
            name + "_ms_p99": float(np.percentile(np.concatenate(passes), 99))}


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
    if not pids <= {mine}:   # not an assert: FastWorld runs under `python -O`, which strips asserts
        raise RuntimeError("foreign process on the A6000: %s" % sorted(pids - {mine}))
    bes = [make_backend(m).load() for m in a.models]
    for be in bes:
        for f in (frames * a.warmup)[:a.warmup]:
            be.detect(f)
    loaded = dict(zip(a.models, bes))
    res = {m: {"tot": [], "pre": [], "model": [], "post": [], "ttft": [], "sus": False, "clk": [], "temp": [], "pw": []} for m in a.models}
    for rep in range(a.reps):
        for m, be in zip(a.models, bes):
            passed = one_pass(be, frames)
            pids, clk, temp, pw = gpu_state()
            r = res[m]
            for k, v in passed.items():
                r[k].append(v)
            r["sus"] |= bool(pids - {mine})
            r["clk"].append(clk); r["temp"].append(temp); r["pw"].append(pw)
    with open(a.out, "a", newline="") as fh:
        w = None
        for m, r in res.items():
            tt = [float(np.median(t)) for t in r["ttft"] if t]
            row = {"model": m, "n_frames": len(frames), "reps": a.reps, "status": "SUSPECT" if r["sus"] else "ok",
                   **aggregate("total", r["tot"]),
                   "ttft_ms_med": float(np.median(tt)) if tt else "", "ttft_ms_repmax": max(tt) if tt else "",
                   "sm_clock_mhz": float(np.median(r["clk"])), "temp_c": max(r["temp"]), "power_w": float(np.median(r["pw"])),
                   "device": "edge_a6000", "note": a.note, "commit": commit, "time": time.strftime("%Y-%m-%d %H:%M"),
                   **aggregate("pre", r["pre"]), **aggregate("model", r["model"]), **aggregate("post", r["post"]),
                   "artifact": loaded[m].artifact, "artifact_sha256": loaded[m].artifact_sha256}   # new columns, last
            if w is None:
                w = csv.DictWriter(fh, list(row))
                if fh.tell() == 0:
                    w.writeheader()
            w.writerow(row)
            print(row, flush=True)
