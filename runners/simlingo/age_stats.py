"""Plan age at actuation per run: python age_stats.py <run_dir>...  (skips the first 100 ticks, reports mean/p50/p90/p99/max in ms and frames)."""
import re, sys, statistics as st
for d in sys.argv[1:]:
    L = open(d + "/log.txt", errors="ignore").read().splitlines()
    A = [(int(re.search(r"step=(\d+)", l).group(1)), float(re.search(r"age_ms=([\d.]+)", l).group(1)), int(re.search(r"age_steps=(\d+)", l).group(1))) for l in L if "CLASPR_ASYNC" in l]
    a = sorted(x[1] for x in A if x[0] >= 100); f = sorted(x[2] for x in A if x[0] >= 100)
    if a:
        print("%-28s ticks %d age_ms mean %.0f p50 %.0f p90 %.0f p99 %.0f max %.0f | frames mean %.1f p90 %d max %d" % (d.split("/")[-1], len(A), st.mean(a), a[len(a)//2], a[int(.9*len(a))], a[int(.99*len(a))], a[-1], st.mean(f), f[int(.9*len(f))], f[-1]))
