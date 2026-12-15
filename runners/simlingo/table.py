"""Markdown tables from run dirs: python table.py <root>. Aggregates reps (r1, r2, ...) per variant."""
import json, re, sys, statistics as st, pathlib, collections
root = pathlib.Path(sys.argv[1])
def pct(v, q): v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
V = collections.defaultdict(list)
for d in sorted(root.glob("*_r[0-9]")):
    if (d / "log.txt").exists() and "Registering the route statistics" in (d / "log.txt").read_text(errors="ignore"):
        V[d.name.rsplit("_r", 1)[0]].append(d)
def parse(d):
    txt = (d / "log.txt").read_text(errors="ignore")
    T = [dict(re.findall(r"(\w+)=([\d.]+)", l)) for l in txt.splitlines() if "CLASPR_TIMING" in l][2:]
    A = [dict(re.findall(r"(\w+)=([\d.]+)", l)) for l in txt.splitlines() if "CLASPR_ASYNC" in l][1:]
    j = json.load(open(d / "result.json"))["_checkpoint"]; g = j["global_record"]; rec = j["records"][0]
    return T, A, g["scores_mean"], {k: len(x) for k, x in rec["infractions"].items() if x and k != "min_speed_infractions"}
print("| variant | reps | n plans | model_ms mean/p50/p90/p99 | embed | prefill | decode | head | tokens mean | tick_ms p50 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, ds in V.items():
    T = sum((parse(d)[0] for d in ds), [])
    f = lambda k: [float(t[k]) for t in T]
    m = f("model_ms")
    print(f"| {name} | {len(ds)} | {len(T)} | {st.mean(m):.0f}/{pct(m,.5):.0f}/{pct(m,.9):.0f}/{pct(m,.99):.0f} | {st.mean(f('embed_ms')):.0f} | {st.mean(f('prefill_ms')):.0f} | {st.mean(f('decode_ms')):.0f} | {st.mean(f('head_ms')):.0f} | {st.mean(f('ntok')):.1f} | {pct(f('tick_ms'),.5):.0f} |")
print()
print("| variant | rep | DS | route completion | infractions (excl. min-speed) | plan age at actuation ms mean/p90/max | age steps mean |")
print("|---|---|---|---|---|---|---|")
for name, ds in V.items():
    for d in ds:
        T, A, s, inf = parse(d)
        if A:
            a = [float(x["age_ms"]) for x in A]
            age = f"{st.mean(a):.0f}/{pct(a,.9):.0f}/{max(a):.0f}"; ast = f"{st.mean(float(x['age_steps']) for x in A):.1f}"
        else:
            age = ast = "n/a (sync)"
        print(f"| {name} | {d.name[-2:]} | {s['score_composed']:.1f} | {s['score_route']:.1f} | {inf or 'none'} | {age} | {ast} |")
