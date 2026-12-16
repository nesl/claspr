"""Orin power: idle baseline, active power above idle per rung, SD energy proxy, per-rung latency."""
import glob
import os
from . import common as C
from runners.paths import RESULTS

SD_POWER_GLOBS = [os.path.join(C.WT, "sd", "results", "SD", "orin_tegra", "orin_power.csv"),
                  RESULTS + "/SD/orin_tegra/orin_power.csv"]


def idle_sum_w():
    for r in C.load("orin_idle_power.csv"):
        if r["quantity"] == "sum":
            v = C.num(r["mean"])
            return None if v is None else v / 1000.0
    return None


def sd_rows():
    best = None
    for g in SD_POWER_GLOBS:
        for p in glob.glob(g):
            if best is None or os.path.getmtime(p) > os.path.getmtime(best):
                best = p
    if not best:
        return [], None
    import csv
    seen, out = set(), []
    with open(best, newline="") as fh:
        for r in csv.DictReader(fh):
            k = (r.get("batch"), r.get("episode"))
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
    return out, best


def policy_of(ep):
    s = ep.split("_rep")[0]
    parts = s.split("_")  # SD_<policy...>_<net>
    return "_".join(parts[1:-1]), parts[-1]


def build(sd_path_rows=None):
    idle = idle_sum_w()
    out = ["## Orin power and latency\n", "### Idle baseline\n"]
    ir = C.load("orin_idle_power.csv")
    out.append(C.md(["quantity", "n", "mean", "p50", "p95", "max"],
                    [[r["quantity"], r["n"], r["mean"], r["p50"], r["p95"], r["max"]] for r in ir]))
    out.append("Rails in mW, temperatures in C; idle sum = VIN_SYS_5V0 + VDD_GPU_SOC + VDD_CPU_CV.\n")
    out.append("### Active power above idle per rung\n")
    pr = C.load("orin_profiling.csv")
    rows = []
    for r in pr:
        p = C.num(r.get("power_sum_mean_w"))
        i = C.num(r.get("idle_power_sum_mean_w")) or idle
        rows.append([r["rung"], r.get("n_lat"), C.f(p, 2), C.f(r.get("power_sum_max_w"), 2), C.f(i, 2),
                     C.f(p - i, 2) if p is not None and i is not None else "-", C.f(r.get("gpu_temp_mean_c"), 1)])
    out.append(C.md(["rung", "n", "mean W", "max W", "idle W", "above idle W", "GPU C"], rows))
    out.append("### SD energy proxy: always-device vs arbiter (above idle)\n")
    if sd_path_rows is None:
        sd_path_rows = sd_rows()
    rs, path = sd_path_rows
    agg, seen = {}, set()
    for r in rs:
        if (r.get("batch"), r.get("episode")) in seen:
            continue
        seen.add((r.get("batch"), r.get("episode")))
        n = C.num(r.get("n_samples"))
        tot = [C.num(r.get(k)) for k in ("VIN_SYS_5V0_mW_mean", "VDD_GPU_SOC_mW_mean", "VDD_CPU_CV_mW_mean")]
        if not n or any(t is None for t in tot):
            continue  # edge episodes have no Orin samples
        pol, net = policy_of(r["episode"])
        agg.setdefault((pol, net), []).append((sum(tot) / 1000.0, n))
    rows = []
    for (pol, net), v in sorted(agg.items()):
        w = sum(a for a, _ in v) / len(v)
        ns = sum(b for _, b in v) / len(v)
        ex = w - idle if idle is not None else None
        rows.append([pol, net, len(v), C.f(w, 2), C.f(ex, 2), C.f(ns, 0), C.f(ex * ns, 0) if ex is not None else "-"])
    out.append(C.md(["policy", "net", "n eps", "mean W", "above idle W", "mean samples", "energy proxy (W x samples)"], rows))
    out.append("Energy proxy = (mean power above idle) x (tegrastats samples per episode); relative comparison only. Episodes with 0 samples (no Orin use) are omitted. "
               + ("_source: %s_\n" % path if path else "orin_power.csv missing\n"))
    out.append("### Per-rung Orin latency (p50 / p90 / p99, ms)\n")
    rows = [[r["rung"], r.get("n_lat"), C.f(r.get("pre_p50_ms"), 1), C.f(r.get("model_p50_ms"), 1), C.f(r.get("total_p50_ms"), 1),
             C.f(r.get("total_p90_ms"), 1), C.f(r.get("total_p99_ms"), 1), C.f(r.get("gpu_mem_torch_peak_mb"), 0)] for r in pr]
    out.append(C.md(["rung", "n", "pre p50", "model p50", "total p50", "total p90", "total p99", "GPU mem peak MB"], rows))
    out.append(C.src("orin_profiling.csv") + "\n")
    out.append(C.NARR + " (reading: power per rung vs latency; arbiter energy vs always-device)\n")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
