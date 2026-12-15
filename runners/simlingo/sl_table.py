"""Latency and score table for the speed-variant runs: python sl_table.py <results/sl> name:label ..."""
import json, re, sys, statistics as st
root = sys.argv[1]
print("| run | model_ms mean | p50 | p90 | p99 | embed | head | tick (CPU) | DS | n |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a in sys.argv[2:]:
    n, lab = a.split(":", 1)
    L = open("%s/%s/log.txt" % (root, n), errors="ignore").read().splitlines()
    T = [dict(re.findall(r"(\w+)=([\d.]+)", l)) for l in L if "CLASPR_TIMING" in l][3:]
    if not T: print("| %s | no data |" % lab); continue
    f = lambda k: [float(t[k]) for t in T]; m = sorted(f("model_ms"))
    try:
        ds = json.load(open("%s/%s/result.json" % (root, n)))["_checkpoint"]["global_record"]["scores_mean"]["score_composed"]
    except Exception: ds = float("nan")
    print("| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.0f | %d |" % (lab, st.mean(m), m[len(m)//2], m[int(.9*len(m))], m[int(.99*len(m))], st.mean(f("embed_ms")), st.mean(f("head_ms")), st.mean(f("tick_ms")), ds, len(m)))
