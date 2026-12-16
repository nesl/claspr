"""Run one ablation cell in resumable blocks (same 248-frame protocol as analysis/profiling/run_profile.py).

  python -m analysis.vlm_ablation.run_cell --cell 'qwen25vl_3b|compact|480000|none|bf16' --manifest M.json \
      --out OUTDIR --budget-s 170 [--tier orin]

Every call is timed and stored (one jsonl line per frame); the 200-frame latency sample is chosen at analysis time
(evenly spaced calls of this single pass). A block loads the model, makes 2 warm-up calls on the first frames,
then processes frames until the time budget (load included) is used up; re-running continues where it stopped.
Exit code 0 = block finished or cell complete (marker OUTDIR/<id>.done), 3 = model not supported (marker .na).
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2


def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":")
        d[k] = int(v.split()[0]) // 1024
    return d["MemTotal"] - d["MemAvailable"]


def temps():
    out = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            out[open(z + "/type").read().strip()] = int(open(z + "/temp").read()) / 1000.0
        except Exception:
            pass
    return {k: v for k, v in out.items() if k.startswith(("gpu", "cpu", "GPU", "CPU"))}


def cell_id(cell):
    return cell.replace("|", "__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frames-root", default=os.path.expanduser("~/claspr/frames"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=170)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--tier", default="orin")
    a = ap.parse_args()
    t_start = time.time()
    cap = os.path.expanduser("~/claspr_vlm/budget_cap")      # optional per-host cap on the block budget (seconds)
    if os.path.exists(cap):
        a.budget_s = min(a.budget_s, float(open(cap).read()))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from runners.fm.backends_ablation import NotSupported, make_ablation_backend
    model, fmt, px, roi, quant = a.cell.split("|")
    os.makedirs(a.out, exist_ok=True)
    cid = cell_id(a.cell)
    base = os.path.join(a.out, cid)
    if os.path.exists(base + ".done") or os.path.exists(base + ".na"):
        print("already finished"); return 0
    man = json.load(open(a.manifest))
    done = set()
    if os.path.exists(base + ".jsonl"):
        for l in open(base + ".jsonl"):
            try:
                r = json.loads(l); done.add((r["tag"], r["cap_idx"]))
            except Exception:
                pass
    todo = [m for m in man if (m["tag"], m["cap_idx"]) not in done]
    if not todo:
        open(base + ".done", "w").write("ok"); return 0
    try:
        be = make_ablation_backend(model, fmt, int(px), roi, quant)
    except NotSupported as e:
        open(base + ".na", "w").write(str(e)); print("N/A", e); return 3
    mem0 = meminfo()
    t0 = time.time()
    try:
        be.load()
    except NotSupported as e:
        open(base + ".na", "w").write(str(e)); print("N/A", e); return 3
    load_s = time.time() - t0
    mem1 = meminfo()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None

    def read(m):
        return cv2.cvtColor(cv2.imread(os.path.join(a.frames_root, m["path"])), cv2.COLOR_BGR2RGB)

    for m in man[:a.warmup]:
        be.detect(read(m))
    n_new, per = 0, []
    with open(base + ".jsonl", "a") as fh:
        for m in todo:
            elapsed = time.time() - t_start
            exp = (sum(per[-5:]) / len(per[-5:])) if per else 0
            if elapsed + exp * 1.2 > a.budget_s:
                break
            fr = read(m)
            t = time.perf_counter()
            dets, tim = be.detect(fr)
            wall = (time.perf_counter() - t) * 1000
            per.append(wall / 1000)
            fh.write(json.dumps({"tag": m["tag"], "cap_idx": m["cap_idx"], "wall_ms": wall,
                                 "timing": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tim.items()},
                                 "dets": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()} for d in dets],
                                 "raw": getattr(be, "last_raw", "")[:300]}) + "\n")
            fh.flush()
            n_new += 1
    peak = None
    try:
        if torch is not None and torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        pass
    meta = {"cell": a.cell, "tier": a.tier, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "n_new": n_new,
            "remaining": len(todo) - n_new, "load_s": load_s, "ram_used_mb_before": mem0, "ram_used_mb_loaded": mem1,
            "ram_used_mb_end": meminfo(), "torch_peak_alloc_mb": peak, "parse_failures": be.parse_failures,
            "temps": temps(), "wall_s": time.time() - t_start, "backend": be.meta()}
    try:
        import transformers
        meta["transformers"] = transformers.__version__
        import torch as _t
        meta["torch"] = _t.__version__
    except Exception:
        pass
    with open(base + ".meta.jsonl", "a") as fh:
        fh.write(json.dumps(meta, default=str) + "\n")
    if n_new == len(todo):
        open(base + ".done", "w").write("ok")
    print(json.dumps({k: meta[k] for k in ("cell", "n_new", "remaining", "load_s", "wall_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
