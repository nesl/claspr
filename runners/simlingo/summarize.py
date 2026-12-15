"""Summarise run dirs: python summarize.py <run_dir>... -> per-variant latency, plan age, score."""
import json, re, sys, statistics as st, pathlib

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]

def line(name, v):
    return f"{name} mean {st.mean(v):.1f} p50 {pct(v,.5):.1f} p90 {pct(v,.9):.1f} p99 {pct(v,.99):.1f}" if v else f"{name} n/a"

for d in map(pathlib.Path, sys.argv[1:]):
    txt = (d / "log.txt").read_text(errors="ignore") if (d / "log.txt").exists() else ""
    T = [dict(re.findall(r"(\w+)=([\d.]+)", l)) for l in txt.splitlines() if "CLASPR_TIMING" in l]
    A = [dict(re.findall(r"(\w+)=([\d.]+)", l)) for l in txt.splitlines() if "CLASPR_ASYNC" in l]
    print("==", d.name, "plans", len(T))
    for k in ["model_ms", "embed_ms", "prefill_ms", "decode_ms", "head_ms", "tick_ms", "ntok"]:
        v = [float(t[k]) for t in T[2:]]
        print("  ", line(k, v))
    if A:
        print("  ", line("age_ms", [float(a["age_ms"]) for a in A[1:]]), "| age_steps mean %.2f max %d" % (
            st.mean(float(a["age_steps"]) for a in A[1:]), max(int(a["age_steps"]) for a in A[1:])))
        print("   steps", len(A), "plans/steps %.2f" % (len(T) / max(1, len(A))))
    r = d / "result.json"
    if r.exists():
        j = json.load(open(r))["_checkpoint"]; g = j["global_record"]; rec = j["records"][0]
        inf = {k: len(x) for k, x in rec["infractions"].items() if x}
        print("   DS %.1f RC %.1f meta %s infractions %s" % (g["scores_mean"]["score_composed"], g["scores_mean"]["score_route"], g["meta"], inf))
    m = re.findall(r"Ratio \(Game / System\)\s*│\s*([\d.]+)", txt)
    if m: print("   sim/wall", m[-1])
