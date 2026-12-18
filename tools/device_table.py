"""Cross-device table: one row per model x precision, per-device columns for latency, recall, first detection, versions.

    python tools/device_table.py OUT_PREFIX --device A6000 --timing profile_det_rect.csv --scores frames200_scores.csv \
        --first accuracy_seq_runs.csv --manifest MANIFEST.csv  [--device thor --timing bench_*.json --manifest MANIFEST.json]

Each --device starts a device; the options after it belong to it (--timing, --manifest, --scores, --first; each may
repeat). --device-label shows a different name than the one given (a profiler CSV run on the H100 still says edge_a6000
in its device field); --precision pt16|pt32 sets what a plain PyTorch row is. Writes OUT_PREFIX.md and OUT_PREFIX.csv.

Precision is pt32, pt16, trt16 (or trt32). The repo profiler runs PyTorch in FP32, so a plain row is pt32 unless the
device's manifest or --precision says otherwise; a TensorRT row is trt16 unless its name says _trt32.

Inputs
  --timing    results/summaries/profile_det*.csv (a plain row is the PyTorch model, a *_trtr / *_baked_trtr row its engine;
              total_ms_med = p50) or a predict_bench JSON (reps: backend -> [{p50, ...}], versions: {...}; the p50 is the
              median over reps; backend keys pt16, pt32, trt). Stems are the model name without suffix.
  --scores    score CSV with model, backend, conf, iou, recall_<bin> columns (frames200_scores.csv).
  --first     runners.score_det seq-run CSV (model, run, first_m_c<conf>_iou<iou>); a model name carries its backend as a
              suffix (none = pt32, _pt16, _trt / _trtr). The first-detection column is the median over runs.
  --manifest  CSV with model (suffix as above), torch, ultralytics, tensorrt, numpy (any may be absent), or a dump
              MANIFEST.json (versions.packages, dump_precision: {"*_pt.json": "PT FP16", "*_trt.json": "TRT FP16"}),
              whose versions then apply to every row of the device.
A row is flagged DIFF when its PyTorch and TensorRT sides of the same model on the same device were made under different
torch, ultralytics or numpy versions, and ? when one side's versions are unknown.
"""
import argparse
import csv
import json
import re
import statistics

BINS = ("58_100", "100_150", "150_221")
CONF, IOU = "0.25", "0.5"
LIBS = ("torch", "ultralytics", "numpy")
SUFFIX = re.compile(r"(_baked)?(_trt32r?|_trtr?)$|_pt16$|_pt32$")


def split(name, pt="pt32"):
    """('yoloe26n_baked_trtr') -> ('yoloe26n', 'trt16'); a plain name is the PyTorch model, ``pt`` precision."""
    m = SUFFIX.search(name)
    if not m:
        return name, pt
    g = m.group()
    return name[:m.start()], "pt" + g[3:] if g.startswith("_pt") else ("trt32" if "32" in g else "trt16")


def precision(label, pt="pt32"):
    """A backend label as a precision: pt16 / pt32 / trt16 / trt32 stay, trt means trt16, pt means ``pt``."""
    return {"trt": "trt16", "pt": pt}.get(label, label)


def timings(path, pt="pt32"):
    """{(model, precision): (p50 ms, versions or None)}"""
    if path.endswith(".json"):
        d = json.load(open(path))
        return {(d["stem"], precision(b, pt)): (statistics.median(r["p50"] for r in reps), d.get("versions"))
                for b, reps in d["reps"].items()}
    return {split(r["model"], pt): (float(r["total_ms_med"]), None) for r in csv.DictReader(open(path))}


def manifest(path, pt="pt32"):
    """(per-row versions {(model, precision): {...}}, device-wide versions {...}, plain PyTorch precision)."""
    if path.endswith(".json"):
        d = json.load(open(path))
        pk = d.get("versions", {}).get("packages", {})
        ver = {k: v for k, v in ((k, next((pk[n] for n in pk if n.split("-")[0] == k), None)) for k in LIBS + ("tensorrt",)) if v}
        fp = {m.group(1).lower(): "pt" + m.group(2) for p in d.get("dump_precision", {}).values()
              for m in [re.match(r"(PT|TRT) FP(16|32)", p)] if m}
        return {}, ver, fp.get("pt", pt)
    out = {}
    for r in csv.DictReader(open(path)):
        out[split(r["model"], pt)] = {k: r[k] for k in ("torch", "ultralytics", "tensorrt", "numpy") if r.get(k)}
    return out, {}, pt


def scores(path, pt="pt32"):
    return {(r["model"], precision(r["backend"], pt)): [r["recall_" + b] for b in BINS]
            for r in csv.DictReader(open(path)) if r["conf"] == CONF and r["iou"] == IOU}


def first_m(path, pt="pt32"):
    runs = {}
    for r in csv.DictReader(open(path)):
        v = r.get("first_m_c%s_iou%s" % (CONF, IOU))
        if v:
            runs.setdefault(split(r["model"], pt), []).append(float(v))
    return {k: statistics.median(v) for k, v in runs.items()}


def flag(vers, model):
    """'' when the PyTorch and TensorRT sides agree, DIFF <libs> when not, ? when a side is unknown."""
    sides = [[v for (m, pr), v in vers.items() if m == model and pr[:2] == grp and v] for grp in ("pt", "tr")]
    if not all(sides):
        return "?"
    diff = [k for k in LIBS if len({s[0].get(k) for s in sides if s[0].get(k)}) > 1]
    return "DIFF " + ",".join(diff) if diff else ""


def build(devices):
    """devices: [{name, label?, precision?, timing, manifest, scores, first: [paths]}] -> (header, rows)."""
    per = []
    for d in devices:
        pt, wide = d.get("precision") or "pt32", {}
        for p in d["manifest"]:     # the manifest says what plain PyTorch means unless --precision does
            pt = d.get("precision") or manifest(p, pt)[2]
        t, v, s, f = {}, {}, {}, {}
        for p in d["timing"]:
            for k, (ms, ver) in timings(p, pt).items():
                t[k] = ms
                if ver:
                    v[k] = ver
        for p in d["manifest"]:
            rows, wide, _ = manifest(p, pt)
            v.update(rows)
        for k in t:
            if wide and not v.get(k):
                v[k] = wide
        for p in d["scores"]:
            s.update(scores(p, pt))
        for p in d["first"]:
            f.update(first_m(p, pt))
        per.append((d.get("label") or d["name"], t, v, s, f))
    keys = sorted({k for _, t, _, s, _ in per for k in list(t) + list(s)})
    header = ["model", "backend", "precision"]
    for n, *_ in per:
        header += ["%s ms p50" % n] + ["%s recall %s" % (n, b.replace("_", "-")) for b in BINS] + ["%s first m" % n, "%s versions" % n, "%s flag" % n]
    rows = []
    for model, be in keys:
        row = [model, "trt" if be.startswith("trt") else "pt", be]
        for _, t, v, s, f in per:
            ver = v.get((model, be)) or {}
            row += ["%.2f" % t[(model, be)] if (model, be) in t else "-"] + s.get((model, be), ["-"] * 3) + [
                "%g" % f[(model, be)] if (model, be) in f else "-", " ".join("%s %s" % kv for kv in ver.items()) or "-",
                flag(v, model) if (model, be) in t else "-"]
        rows.append(row)
    return header, rows


def write(prefix, header, rows):
    with open(prefix + ".csv", "w", newline="") as fh:
        csv.writer(fh).writerows([header] + rows)
    lines = ["| " + " | ".join(r) + " |" for r in [header] + rows]
    lines.insert(1, "|" + "---|" * len(header))
    open(prefix + ".md", "w").write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_prefix")
    args, rest = p.parse_known_args()
    devices = []
    it = iter(rest)
    for opt in it:
        val = next(it, None)
        if opt == "--device":
            devices.append({"name": val, "timing": [], "manifest": [], "scores": [], "first": []})
        elif opt in ("--device-label", "--precision") and devices:
            devices[-1][opt[2:].replace("device-", "")] = val
        elif opt in ("--timing", "--manifest", "--scores", "--first") and devices:
            devices[-1][opt[2:]].append(val)
        else:
            p.error("unexpected " + opt)
    write(args.out_prefix, *build(devices))


if __name__ == "__main__":
    main()
