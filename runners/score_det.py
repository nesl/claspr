"""Accuracy against ground truth for the detector rungs (spec: coordinator / lead, 2026-12-17).

    python -m runners.score_det detect SET MODEL [MODEL ...]     SET = frames200 | seq    (untimed; run one model per lock hold)
    python -m runners.score_det export OUT_DIR                  (JSON handoff for score_gt.py)
    python -m runners.score_det negdets NEG_DIR OUT_DIR MODEL [MODEL ...]   (the same dumps on the obstacle-free frames, OUT_DIR/RUN/MODEL_{pt32,pt16,trt}.json)
    python -m runners.score_det dumpdets FRAMES_DIR OUT_DIR BACKEND [BACKEND ...]   (negdets for named backends, e.g. yolo26l_pt16n, rfdetr_xl_pt16; OUT_DIR/RUN/BACKEND.json)
    python -m runners.score_det report                           (cached detections -> results/summaries/accuracy_*.csv, accuracy.md)

Detections of every model are cached once at the confidence floor 0.1 (0.25 for Grounding DINO / OV-DEIM, whose floor is
fixed) in SCORE_DIR/SET/MODEL.npz (+ MANIFEST.csv with weights path and sha256); every threshold is applied afterwards. Ground truth: the projected 3D box of the one
obstacle (gt_frames.csv; no occlusion model, so far boxes are 3-9 px and looser than the car). A frame is a hit when a
car/truck detection with conf >= c has IoU >= t with the GT box (t = 0.5 primary, 0.1 sensitivity). 'Outside' = detections
with no overlap with the GT box. No precision or false-alarm rate (no negative frames).
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

from runners.fm.backends import SB_CLASSES, make_backend, sha256_file
from runners.paths import MODELS, RESULTS, ROOT, SSD
from runners.trt_parity import compare

SCORE_DIR = os.environ.get("SCORE_DIR", os.path.join(SSD, "profile", "scoring"))
COLOUR = os.environ.get("COLOUR_ORDER", "as_passed_swapped")   # true_bgr: feed real BGR to ultralytics; default feeds the RGB array (treated as BGR)
SET200 = os.path.join(SSD, "profile", "frames200")
SUMMARIES = os.path.join(ROOT, "results", "summaries")
VEHICLE = ("car", "truck")
DUMP_CONF = float(os.environ.get("DUMP_CONF", "0.1"))   # confidence floor of negdets
CONFS, IOUS = (0.1, 0.25, 0.4), (0.5, 0.1)
BINS = [("58-100", 58, 100), ("100-150", 100, 150), ("150-221", 150, 221.5)]
SEQ_CONFS = (0.1, 0.25, 0.3, 0.4)


def gt_frames(which):
    """List of (key, image path, gt box or None, dist_cam_surface_m) for SET frames200 or seq."""
    if which == "frames200":
        rows = csv.DictReader(open(os.path.join(SET200, "selection.csv")))
        return [(r["file"], os.path.join(SET200, "frames", r["file"]), box(r), float(r["dist_cam_surface_m"])) for r in rows]
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "frames", "SB_*", "gt_frames.csv"))):
        d = os.path.dirname(f)
        out += [(os.path.basename(d) + "/cap_%05d" % int(r["cap_idx"]), os.path.join(d, "cap_%05d.png" % int(r["cap_idx"])), box(r),
                 float(r["dist_cam_surface_m"])) for r in csv.DictReader(open(f))]
    return out


def box(r):
    return [float(r[k]) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")] if r["gt_visible"] == "1" else None


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


_SHA = {}


def sha256(path):
    if path not in _SHA:
        _SHA[path] = sha256_file(path)
    return _SHA[path]


def provenance(name, be=None):
    """Weights file that produced the detections (engine or checkpoint) and the PyTorch checkpoint it derives from.

    A loaded backend ``be`` names the file it actually opened; without one the path is worked out from the name.
    """
    be = be or make_backend(name)
    path = be.artifact or getattr(be, "engine", None) or (os.path.join(MODELS, be.stem + be.ext) if hasattr(be, "stem") else "")
    if os.path.isdir(path or ""):
        found = sorted(glob.glob(os.path.join(path, "*.trt")) + glob.glob(os.path.join(path, "*.engine")))
        path = found[0] if found else ""
    ckpt = os.path.join(MODELS, os.path.basename(be.stem) + ".pt") if hasattr(be, "stem") else ""
    return {"weights_path": path or "", "weights_sha256": sha256(path) if path and os.path.isfile(path) else "",
            "pt_checkpoint": ckpt if os.path.isfile(ckpt) else "", "pt_sha256": sha256(ckpt) if os.path.isfile(ckpt) else "",
            "hf_id": getattr(be, "hf", "")}


def save(which, m, dets, floor, be=None):
    """One compact .npz per (model, backend/precision, set): rows of image_id, x1, y1, x2, y2, conf, cls (readable with numpy >= 1.16, no pickle)."""
    rows = [(k, d) for k, ds in dets.items() for d in ds]
    np.savez_compressed(os.path.join(SCORE_DIR, which, m + ".npz"), floor=np.float32(floor),
                        image_id=np.array([k for k, _ in rows], dtype="U"), cls=np.array([d[0] for _, d in rows], dtype="U"),
                        conf=np.array([d[1] for _, d in rows], np.float32), x1=np.array([d[2] for _, d in rows], np.float32),
                        y1=np.array([d[3] for _, d in rows], np.float32), x2=np.array([d[4] for _, d in rows], np.float32),
                        y2=np.array([d[5] for _, d in rows], np.float32), all_image_ids=np.array(list(dets), dtype="U"))
    new = not os.path.exists(os.path.join(SCORE_DIR, "MANIFEST.csv"))
    with open(os.path.join(SCORE_DIR, "MANIFEST.csv"), "a", newline="") as fh:
        w = csv.DictWriter(fh, ["set", "model", "file", "n_rows", "n_images", "conf_floor", "weights_path", "weights_sha256", "pt_checkpoint", "pt_sha256", "hf_id", "colour_order"])
        if new:
            w.writeheader()
        w.writerow({"set": which, "model": m, "file": "%s/%s.npz" % (which, m), "n_rows": len(rows), "n_images": len(dets), "conf_floor": floor, **provenance(m, be), "colour_order": COLOUR})


def detect(which, models):
    os.makedirs(os.path.join(SCORE_DIR, which), exist_ok=True)
    frames = gt_frames(which)
    for m in models:
        be = make_backend(m).load()
        fixed = m.startswith(("gdino", "ovdeim"))
        for attr in ("conf", "thr"):
            if hasattr(be, attr) and not fixed:
                setattr(be, attr, 0.1)
        out = {}
        for key, path, _, _ in frames:
            out[key] = [[d["cls"], d["conf"], d["x1"], d["y1"], d["x2"], d["y2"]] for d in be.detect(np.array(Image.open(path).convert("RGB"))[..., ::-1].copy() if COLOUR == "true_bgr" else np.array(Image.open(path).convert("RGB")))[0]
                        if d["cls"] in SB_CLASSES]
        save(which, m, out, 0.25 if fixed else 0.1, be)
        print(m, which, sum(len(v) for v in out.values()), "detections", flush=True)


def load(which, m):
    p = os.path.join(SCORE_DIR, which, m + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    dets = {k: [] for k in z["all_image_ids"].tolist()}
    for k, c, cf, a, b, x, y in zip(z["image_id"].tolist(), z["cls"].tolist(), z["conf"].tolist(), z["x1"].tolist(), z["y1"].tolist(), z["x2"].tolist(), z["y2"].tolist()):
        dets[k].append([c, cf, a, b, x, y])
    return {"floor": float(z["floor"]), "dets": dets}


BACKENDS = {"pt32": "", "pt16": "_pt16", "trt": "_trtr"}   # dump suffix of each backend (trt = TensorRT FP16 rect)
TRT_NAME = {"yoloe26%s" % s: "yoloe26%s_baked_trtr" % s for s in "nsmlx"}   # prompted PyTorch vs baked rect engine
TRT_NAME.update({m: m + "_trt" for m in ("yolov8s-worldv2", "yolov8m-worldv2", "yolov8l-worldv2", "rfdetr_nano", "rfdetr_small", "rfdetr_medium",
                                         "rfdetr_large", "rfdetr_xl", "rfdetr_2xl")})   # square engines (RF-DETR: square on both paths)


def export_json(out):
    """JSON handoff for the offline scorer (score_gt.py): OUT/frames200/MODEL_{pt32,pt16,trt}.json and OUT/seq/RUN/MODEL_*.json,
    each {frame_idx: [[x1,y1,x2,y2,conf,cls_index],...]}; frame_idx = row of selection.csv / of the run's gt_frames.csv."""
    for which in ("frames200", "seq"):
        files = sorted(glob.glob(os.path.join(SCORE_DIR, which, "*.npz")))
        models = sorted({os.path.basename(f)[:-4] for f in files} - {os.path.basename(f)[:-4] for f in files if f[:-4].endswith(("_pt16", "_trtr", "_trt32r", "_trt"))})
        frames = gt_frames(which)
        runs = {}
        for i, (k, _, _, _) in enumerate(frames):
            runs.setdefault(k.split("/")[0] if which == "seq" else "", []).append((i, k))
        for m in models:
            for b, suf in BACKENDS.items():
                name = TRT_NAME.get(m, m + suf) if b == "trt" else m + suf
                c = load(which, name)
                if c is None:
                    continue
                for run, fr in runs.items():
                    d = os.path.join(out, which, run)
                    os.makedirs(d, exist_ok=True)
                    json.dump({str(j): [[round(x[2], 2), round(x[3], 2), round(x[4], 2), round(x[5], 2), round(x[1], 4), SB_CLASSES.index(x[0])]
                                        for x in c["dets"][k]] for j, (_, k) in enumerate(fr)}, open(os.path.join(d, "%s_%s.json" % (m, b)), "w"))
                    open(os.path.join(d, "seq_map.txt"), "w").write("\n".join("%d %s" % (j, k) for j, (_, k) in enumerate(fr)) + "\n")


def negdets(neg_dir, out, models):
    """Detector dumps of every backend of MODELS on tools.sb_negatives frames, in the export layout (frame_idx = row of the run's gt_frames.csv)."""
    dumpdets(neg_dir, out, [(TRT_NAME.get(m, m + suf) if b == "trt" else m + suf, "%s_%s" % (m, b)) for m in models for b, suf in BACKENDS.items()])


def dumpdets(neg_dir, out, pairs):
    """OUT/RUN/STEM.json of each (backend name, STEM), e.g. (yolo26l_pt16n, yolo26l_pt16n), on neg_dir's frames."""
    runs = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(neg_dir, "SB_*", "gt_frames.csv")))
    for name, stem in pairs:
        be = make_backend(name).load()
        be.conf = DUMP_CONF
        if hasattr(be, "thr"):
            be.thr = DUMP_CONF   # RF-DETR's floor
        for run in runs:
            rows = list(csv.DictReader(open(os.path.join(neg_dir, run, "gt_frames.csv"))))
            res = {}
            for j, r in enumerate(rows):
                img = np.array(Image.open(os.path.join(neg_dir, run, "cap_%05d.png" % int(r["cap_idx"]))).convert("RGB"))
                if COLOUR == "true_bgr":
                    img = img[..., ::-1].copy()
                res[str(j)] = [[round(d["x1"], 2), round(d["y1"], 2), round(d["x2"], 2), round(d["y2"], 2), round(d["conf"], 4), SB_CLASSES.index(d["cls"])]
                               for d in be.detect(img)[0] if d["cls"] in SB_CLASSES]
            os.makedirs(os.path.join(out, run), exist_ok=True)
            json.dump(res, open(os.path.join(out, run, stem + ".json"), "w"))
            open(os.path.join(out, run, "seq_map.txt"), "w").write("\n".join("%d %s/cap_%05d" % (j, run, int(r["cap_idx"])) for j, r in enumerate(rows)) + "\n")
        print(name, flush=True)


def hits(dets, gt, conf, t):
    return gt is not None and any(d[0] in VEHICLE and d[1] >= conf and iou(d[2:], gt) >= t for d in dets)


def first_k(h, k):
    run = 0
    for i, x in enumerate(h):
        run = run + 1 if x else 0
        if run >= k:
            return i
    return None


def recall_rows(m, frames, c):
    rows = []
    for name, lo, hi in BINS + [("all", 0, 1e9)]:
        sel = [(k, g, d) for k, _, g, d in frames if g is not None and lo <= d < hi]
        row = {"model": m, "bin_m": name, "n_frames": len(sel), "floor": c["floor"]}
        for conf in CONFS:
            for t in IOUS:
                row["recall_c%s_iou%s" % (conf, t)] = round(np.mean([hits(c["dets"][k], g, conf, t) for k, g, _ in sel]), 4) if sel and conf >= c["floor"] else ""
            row["outside_per_frame_c%s" % conf] = round(np.mean([sum(1 for x in c["dets"][k] if x[1] >= conf and iou(x[2:], g) == 0) for k, g, _ in sel]), 3) if sel and conf >= c["floor"] else ""
        rows.append(row)
    return rows


def diff_rows(m, ref, c, frames):
    """Matched-detection statistics of variant m against the PyTorch FP32 reference, at 0.1 / 0.25 / 0.4 (trt_parity.compare)."""
    rows = []
    for conf in CONFS:
        if conf < max(c["floor"], ref["floor"]):
            continue
        a = [[dict(cls=x[0], conf=x[1], x1=x[2], y1=x[3], x2=x[4], y2=x[5]) for x in ref["dets"][k] if x[1] >= conf] for k, _, _, _ in frames]
        b = [[dict(cls=x[0], conf=x[1], x1=x[2], y1=x[3], x2=x[4], y2=x[5]) for x in c["dets"][k] if x[1] >= conf] for k, _, _, _ in frames]
        r = compare(a, b)
        r.update({"model": m, "conf": conf, "lost_vs_pt": round(r["n_ref"] * (1 - r["matched"])) if r["n_ref"] else 0})
        rows.append(r)
    return rows


def seq_rows(m, ref, c, frames):
    runs = {}
    for k, _, g, d in frames:
        runs.setdefault(k.split("/")[0], []).append((k, g, d))
    rows = []
    for run, fr in runs.items():
        row = {"model": m, "run": run}
        for conf in SEQ_CONFS:
            for t in IOUS:
                h = [hits(c["dets"][k], g, conf, t) for k, g, _ in fr]
                i1, i3 = first_k(h, 1), first_k(h, 3)
                row["first_m_c%s_iou%s" % (conf, t)] = "" if i1 is None else round(fr[i1][2], 2)
                row["trig3_m_c%s_iou%s" % (conf, t)] = "" if i3 is None else round(fr[i3][2], 2)
        rows.append(row)
    return rows


def write(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)


def report():
    f200, seq = gt_frames("frames200"), gt_frames("seq")
    recall, diff, sq = [], [], []
    for p in sorted(glob.glob(os.path.join(SCORE_DIR, "frames200", "*.npz"))):
        m = os.path.basename(p)[:-4]
        c = load("frames200", m)
        recall += recall_rows(m, f200, c)
        base = m.split("_")[0] if m.endswith(("_trtr", "_trt32r", "_pt16", "_trt")) else None
        stem = {"_trtr": 5, "_trt32r": 7, "_pt16": 5, "_trt": 4}
        for suf, n in stem.items():
            if m.endswith(suf):
                base = m[:-n]
                break
        if base and base != m and load("frames200", base):
            diff += diff_rows(m, load("frames200", base), c, f200)
    for p in sorted(glob.glob(os.path.join(SCORE_DIR, "seq", "*.npz"))):
        m = os.path.basename(p)[:-4]
        sq += seq_rows(m, None, load("seq", m), seq)
    write(os.path.join(SUMMARIES, "accuracy_frames200.csv"), recall)
    write(os.path.join(SUMMARIES, "accuracy_vs_pt.csv"), diff)
    write(os.path.join(SUMMARIES, "accuracy_seq_runs.csv"), sq)
    print(len(recall), len(diff), len(sq), "rows")


if __name__ == "__main__":
    if sys.argv[1] == "detect":
        detect(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "dumpdets":
        dumpdets(sys.argv[2], sys.argv[3], [(n, n) for n in sys.argv[4:]])
    elif sys.argv[1] == "negdets":
        negdets(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "export":
        export_json(sys.argv[2])
    else:
        report()
