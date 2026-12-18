"""Cross-device table: one row per model x backend, per-device columns for latency, recall, first detection, versions.

    python tools/device_table.py OUT_PREFIX --device A6000 --timing profile_det_rect.csv --scores frames200_scores.csv \
        --first accuracy_seq_runs.csv --manifest MANIFEST.csv  [--device orin --timing predict_bench_*.json ...]

Each --device starts a device; the options after it belong to it (--timing, --manifest, --scores, --first; each may
repeat). Writes OUT_PREFIX.md and OUT_PREFIX.csv.

Inputs
  --timing    results/summaries/profile_det*.csv (A6000; a plain row is the PyTorch model at the ultralytics default, pt32, a *_trtr /
              *_baked_trtr row its engine; total_ms_med = p50) or a predict_bench JSON (reps: backend -> [{p50, ...}],
              versions: {...}; the p50 is the median over reps). Stems are the model name without suffix.
  --scores    score CSV with model, backend, conf, iou, recall_<bin> columns (frames200_scores.csv).
  --first     runners.score_det seq-run CSV (model, run, first_m_c<conf>_iou<iou>); a model name carries its backend as a
              suffix (none = pt32, _pt16, _trt / _trtr). The first-detection column is the median over runs.
  --manifest  CSV with model (suffix as above), torch, ultralytics, tensorrt, numpy (any may be absent).
A row is flagged DIFF when its PyTorch (pt16/pt32) and TensorRT sides of the same model on the same device were made
under different torch, ultralytics or numpy versions, and ? when one side's versions are unknown.
"""
import argparse
import csv
import json
import re
import statistics

BINS = ("58_100", "100_150", "150_221")
CONF, IOU = "0.25", "0.5"
LIBS = ("torch", "ultralytics", "numpy")
SUFFIX = re.compile(r"(_baked)?(_trtr|_trt)$|_pt16$|_pt32$")


def split(name):
    """('yolo26m_baked_trtr') -> ('yolo26m', 'trt'); a plain name is the pt32 reference."""
    m = SUFFIX.search(name)
    stem = name[:m.start()] if m else name
    return stem, "trt" if m and m.group().endswith(("_trtr", "_trt")) else (m.group()[1:] if m else "pt32")


def timings(path):
    """{(model, backend): (p50 ms, versions or None)}"""
    if path.endswith(".json"):
        d = json.load(open(path))
        return {(d["stem"], b): (statistics.median(r["p50"] for r in reps), d.get("versions"))
                for b, reps in d["reps"].items()}
    out = {}
    for r in csv.DictReader(open(path)):
        stem, be = split(r["model"])
        out[(stem, be)] = (float(r["total_ms_med"]), None)
    return out


def versions(path):
    out = {}
    for r in csv.DictReader(open(path)):
        stem, be = split(r["model"])
        out[(stem, be)] = {k: r[k] for k in ("torch", "ultralytics", "tensorrt", "numpy") if r.get(k)}
    return out


def scores(path):
    return {(r["model"], r["backend"]): [r["recall_" + b] for b in BINS]
            for r in csv.DictReader(open(path)) if r["conf"] == CONF and r["iou"] == IOU}


def first_m(path):
    runs = {}
    for r in csv.DictReader(open(path)):
        v = r.get("first_m_c%s_iou%s" % (CONF, IOU))
        if v:
            runs.setdefault(split(r["model"]), []).append(float(v))
    return {k: statistics.median(v) for k, v in runs.items()}


def flag(vers, model):
    """'' when the PyTorch and TensorRT sides agree, DIFF <libs> when not, ? when a side is unknown."""
    sides = [[v for be, v in vers.items() if be[0] == model and be[1] in grp and v] for grp in (("pt16", "pt32"), ("trt",))]
    if not all(sides):
        return "?"
    diff = [k for k in LIBS if len({s[0].get(k) for s in sides if s[0].get(k)}) > 1]
    return "DIFF " + ",".join(diff) if diff else ""


def build(devices):
    """devices: [{name, timing: [paths], manifest: [paths], scores: [paths], first: [paths]}] -> (header, rows)."""
    per = []
    for d in devices:
        t, v, s, f = {}, {}, {}, {}
        for p in d["timing"]:
            for k, (ms, ver) in timings(p).items():
                t[k] = ms
                if ver:
                    v[k] = ver
        for p in d["manifest"]:
            v.update(versions(p))
        for p in d["scores"]:
            s.update(scores(p))
        for p in d["first"]:
            f.update(first_m(p))
        per.append((d["name"], t, v, s, f))
    keys = sorted({k for _, t, _, s, _ in per for k in list(t) + list(s)})
    header = ["model", "backend"]
    for n, *_ in per:
        header += ["%s ms p50" % n] + ["%s recall %s" % (n, b.replace("_", "-")) for b in BINS] + ["%s first m" % n, "%s versions" % n, "%s flag" % n]
    rows = []
    for model, be in keys:
        row = [model, be]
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
        elif opt in ("--timing", "--manifest", "--scores", "--first") and devices:
            devices[-1][opt[2:]].append(val)
        else:
            p.error("unexpected " + opt)
    write(args.out_prefix, *build(devices))


if __name__ == "__main__":
    main()
