"""Pooled GT recall and first-detection distance for saved detections, offline on CPU (same hit rule as score_gt.py).
  python -m runners.orin.score_seq GT_DIR DETS_DIR OUT_DIR
GT_DIR/<run>/gt_frames.csv (rows in capture order) and DETS_DIR/<run>/MODEL_{pt32,pt16,trt}.json; DETS_DIR with json files directly
in it is one set whose selection is GT_DIR/selection.csv. A frame is a hit when a detection with conf >= thr overlaps the GT box with
IoU >= iou. first = distance at the first hit frame; confirmed = at the first frame that starts 3 consecutive hits.
Writes recall.csv (hit counts pooled over the runs, by distance bin) and first_det.csv (one row per run, model, backend, conf, iou)."""
import csv, glob, json, os, sys
import numpy as np

BINS, THRS, IOUS, BACKENDS = ((58, 100), (100, 150), (150, 221.0001)), (0.1, 0.25, 0.4), (0.5, 0.1), ("pt32", "pt16", "trt")


def iou(a, b):
    lt, rb = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    i = np.prod(np.clip(rb - lt, 0, None))
    return i / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - i + 1e-9)


def first_run(hit, n):
    return next((i for i in range(len(hit) - n + 1) if hit[i:i + n].all()), None)


def score(gt_dir, dets_dir):
    """-> (pooled {(model, backend, conf, iou): 8 counts}, first-detection rows)."""
    single = bool(glob.glob(os.path.join(dets_dir, "*.json")))
    runs = [""] if single else sorted(os.listdir(dets_dir))
    models = sorted({os.path.basename(p)[:-len("_pt32.json")] for r in runs for p in glob.glob(os.path.join(dets_dir, r, "*_pt32.json"))})
    pool, first = {}, []
    for r in runs:
        rows = list(csv.DictReader(open(os.path.join(gt_dir, "selection.csv" if single else os.path.join(r, "gt_frames.csv")))))
        gt = np.array([[float(x[k]) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")] for x in rows])
        dist = np.array([float(x["dist_cam_surface_m"]) for x in rows])
        for m in models:
            for b in BACKENDS:
                p = os.path.join(dets_dir, r, "%s_%s.json" % (m, b))
                if not os.path.exists(p):
                    continue
                d = json.load(open(p))
                dets = [np.array(d[str(k)]).reshape(-1, 6) for k in range(len(rows))]
                for thr in THRS:
                    kept = [x[x[:, 4] >= thr] for x in dets]
                    ov = [[iou(x[:4], gt[k]) for x in kept[k]] for k in range(len(rows))]
                    outside = sum(sum(v == 0 for v in o) for o in ov)
                    for t in IOUS:
                        hit = np.array([any(v >= t for v in o) for o in ov])
                        c = pool.setdefault((m, b, thr, t), np.zeros(8, int))
                        for j, (lo, hi) in enumerate(BINS):
                            sel = (dist >= lo) & (dist < hi)
                            c[2 * j] += hit[sel].sum()
                            c[2 * j + 1] += sel.sum()
                        c[6] += len(rows)
                        c[7] += outside
                        f, k = (hit.argmax() if hit.any() else None), first_run(hit, 3)
                        first.append([r, m, b, thr, t, None if f is None else round(dist[f], 1), None if k is None else round(dist[k], 1)])
    return pool, first


def main(gt_dir, dets_dir, out):
    pool, first = score(gt_dir, dets_dir)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "recall.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "backend", "conf", "iou", "hit_58_100", "n_58_100", "hit_100_150", "n_100_150", "hit_150_221", "n_150_221", "n_frames", "outside_gt"])
        for key, c in sorted(pool.items()):
            w.writerow(list(key) + list(map(int, c)))
    with open(os.path.join(out, "first_det.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "model", "backend", "conf", "iou", "first_m", "confirmed_m"])
        w.writerows(first)


if __name__ == "__main__":
    main(*sys.argv[1:4])
