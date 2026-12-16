"""Latency benchmark and open-loop staleness test for Epona planning-only.

  python -m runners.wam.delay_test --mode bench  --out DIR
  python -m runners.wam.delay_test --mode delay  --out DIR

bench: per-plan latency (first call vs warm), GPU memory.
delay: for staleness d in --delays (ms), plan from frames that are d ms old
at actuation time and score against the true ego future (see carla_seq).
Saves plans.npz and metrics.csv in --out; summary.json aggregated.
"""
import argparse
import csv
import json
import os
import subprocess
import time

import numpy as np

from runners.wam import carla_seq as cs
from runners.wam.epona_plan import EponaPlanner, COND_FRAMES
from runners.paths import RESULTS

FRAMES = RESULTS + "/frames"
DEFAULT_RUNS = [
    "SB_cloud_a6000_yolo11x_40mph_car_none_rep1_screen1",
    "SB_cloud_a6000_yolo11x_40mph_car_none_rep1_screen2",
    "SB_cloud_a6000_yolo11x_40mph_car_5g_rep1_screen1",
    "SB_cloud_a6000_yolo11x_40mph_car_5g_rep1_screen2",
    "SB_device_emul_yolo11m_40mph_car_none_rep1_screen2",
]


def gpu_mem_mib():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                     "--format=csv,noheader,nounits"], text=True)
        return {l.split(",")[0].strip(): int(l.split(",")[1]) for l in o.strip().splitlines() if l}
    except Exception:
        return {}


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def stale_row(run, act_row, d_ms):
    """Latest capture row with sim time <= t_act - d (so lag >= d)."""
    t = run.t[act_row] - d_ms / 1000.0
    r = int(np.searchsorted(run.t, t + 1e-6, side="right") - 1)
    return max(r, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "delay", "ablate"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--frames-root", default=FRAMES)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--delays", type=int, nargs="*", default=[0, 100, 250, 500, 1000])
    ap.add_argument("--act-step", type=int, default=5, help="rows between actuation times")
    ap.add_argument("--bench-n", type=int, default=20, help="plans per run in bench")
    ap.add_argument("--crop-mode", default="squash")
    ap.add_argument("--crop-top", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stream", action="store_true",
                    help="bench: consecutive 5 Hz plans with latent cache (1 new frame encoded per plan)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [cs.Run(os.path.join(a.frames_root, r)) for r in a.runs]

    import torch
    t0 = time.perf_counter()
    pl = EponaPlanner(device=a.device, num_steps=a.steps)
    load_s = time.perf_counter() - t0
    mem_load = torch.cuda.memory_allocated() / 2**20 if a.device == "cuda" else 0
    meta = {"mode": a.mode, "steps": a.steps, "load_s": load_s, "mem_after_load_mib": mem_load,
            "device": a.device, "gpu_name": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
            "crop_mode": a.crop_mode, "crop_top": a.crop_top, "runs": a.runs,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}

    def do_plan(run, last):
        w, rel, ryaw = run.epona_inputs(last)
        imgs = [run.image(i) for i in w]
        t_load = time.perf_counter()
        keys = [(run.name, int(i)) for i in w] if (a.stream and a.mode == "bench") else None
        r = pl.plan(imgs, rel, ryaw, crop_mode=a.crop_mode, crop_top=a.crop_top, frame_keys=keys)
        r.timings_ms["plan_call_incl_prep"] = (time.perf_counter() - t_load) * 1e3
        return r

    if a.mode == "bench":
        rows = []
        first = True
        for run in runs:
            if a.stream:
                lasts = list(range(18, run.n, cs.STRIDE))[: a.bench_n]
            else:
                lasts = list(range(18, run.n, max(1, (run.n - 18) // a.bench_n)))[: a.bench_n]
            for last in lasts:
                t_img = time.perf_counter()
                r = do_plan(run, last)
                rows.append({"run": run.name, "last": last, "first_call": first, **r.timings_ms})
                first = False
        meta["mem_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20 if a.device == "cuda" else 0
        meta["mem_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20 if a.device == "cuda" else 0
        meta["nvidia_smi_apps_mib"] = gpu_mem_mib()
        warm = [r for r in rows if not r["first_call"]]
        summ = {"n_calls": len(rows), "n_warm": len(warm), "first_call_total_ms": rows[0]["total"]}
        summ["streaming"] = a.stream
        for k in ("preprocess", "encode", "stt", "traj_dit", "total"):
            v = [r[k] for r in warm]
            summ[k] = {"p50": pct(v, 50), "p90": pct(v, 90), "mean": float(np.mean(v))}
        meta["summary"] = summ
        with open(os.path.join(a.out, "bench_rows.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        json.dump(meta, open(os.path.join(a.out, "bench_summary.json"), "w"), indent=1)
        print(json.dumps(summ, indent=1))
        return

    if a.mode == "ablate":
        out = []
        for run in runs[:2]:
            for last in range(18, run.n - 31, 8):
                w, rel, ryaw = run.epona_inputs(last)
                imgs = [run.image(i) for i in w]
                black = [np.zeros_like(imgs[0]) for _ in w]
                t = run.t[last]
                truth = [abs(float(np.interp(t + tt, run.t, run.y) - run.y[last])) for tt in (1.0, 2.0, 3.0)]
                row = {"run": run.name, "last": last, "true_x1": truth[0], "true_x2": truth[1], "true_x3": truth[2],
                       "hist_step_m": float(rel[-1, 0])}
                for tag, (im, rp) in {"real": (imgs, rel), "pose_zero": (imgs, rel * 0), "pose_x2": (imgs, rel * 2),
                                      "black": (black, rel), "black_pose_zero": (black, rel * 0)}.items():
                    r = pl.plan(im, rp, ryaw if tag != "pose_zero" else ryaw * 0, crop_mode=a.crop_mode)
                    for j, k in ((4, 1), (9, 2), (14, 3)):
                        row[f"{tag}_x{k}"] = float(r.traj[j, 0])
                    row[f"{tag}_y3"] = float(r.traj[14, 1])
                out.append(row)
        with open(os.path.join(a.out, "ablate.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=list(out[0])); w_.writeheader(); w_.writerows(out)
        print("ablate done", len(out))
        return

    # ---- delay test
    plan_cache = {}
    metrics = []
    for run in runs:
        for act in range(18 + 2 * 0, run.n - 31, a.act_step):
            for d in a.delays:
                s = stale_row(run, act, d)
                if run.window(s) is None:
                    continue
                key = (run.name, s)
                if key not in plan_cache:
                    plan_cache[key] = do_plan(run, s)
                r = plan_cache[key]
                m = cs.score_plan(run, r.traj, s, act)
                cv = cs.score_plan(run, cs.const_velocity_plan(run, s), s, act)
                row = {"run": run.name, "act_row": act, "act_t": run.t[act], "stale_row": s,
                       "d_ms": d, "speed_mps": float(np.hypot(*(np.array([run.x[act], run.y[act]]) -
                                                               np.array([run.x[act - 1], run.y[act - 1]]))) / (run.t[act] - run.t[act - 1]))}
                row.update({f"epona_{k}": v for k, v in m.items()})
                row.update({f"cv_{k}": v for k, v in cv.items()})
                metrics.append(row)
    np.savez_compressed(os.path.join(a.out, "plans.npz"),
                        **{f"{k[0]}|{k[1]}": v.traj for k, v in plan_cache.items()})
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0])); w.writeheader(); w.writerows(metrics)
    meta["n_plans"] = len(plan_cache)
    meta["gpu_mem_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20 if a.device == "cuda" else 0
    json.dump(meta, open(os.path.join(a.out, "delay_meta.json"), "w"), indent=1)
    print("done", len(metrics), "rows,", len(plan_cache), "plans")


if __name__ == "__main__":
    main()
