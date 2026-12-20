"""Does the TensorRT engine agree with PyTorch fp16? Same frames, at several confidence thresholds: detection counts, matched
share, box IoU, score difference, and agreement on the first frame with a detection in each source run (frames in name order).
  python -m runners.orin.trt_check WEIGHTS_STEM FRAMES_DIR OUT.json [ENGINE_SUFFIX]   (ENGINE_SUFFIX fp32 -> <stem>_fp32_orin.engine)
Env ENGINE_TAG=_640 checks the static 480x640 engine (the shape PyTorch letterboxes 800x600 to); _928 the static 512x928 engine.
Env SQUARE=1 feeds both models the same pre-letterboxed 640x640 image (pad 114), because PyTorch otherwise letterboxes to a
rectangle (640x480) while a static TensorRT engine gets the square one. Detections are collected once at conf 0.1 and filtered per threshold. Matching is greedy per frame on same-class boxes, IoU >= 0.5.
FRAMES_DIR/../seq_map.txt ("<index> <source frame name>") gives each frame's source run (the name before '__')."""
import glob, json, os, sys
import cv2, numpy as np, torch
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # strict FP32 always: cudnn conv TF32 is ON by default and would blur every FP32 reference and gate
from ultralytics import YOLO
from runners.fm.backends import letterbox_square, open_vocab_model

stem, frames, out = sys.argv[1:4]
suffix = sys.argv[4] if len(sys.argv) > 4 else "fp16"
M = os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr/models"))
IMGSZ = {"_640": (480, 640), "_928": (512, 928)}.get(os.environ.get("ENGINE_TAG"), 640)
pt = open_vocab_model(os.path.join(M, stem + ".pt"))
trt = YOLO(os.path.join(M, "%s_%s_orin%s.engine" % (stem, suffix, os.environ.get("ENGINE_TAG", ""))),
          task="segment" if "yoloe" in stem else "detect")
THRESHOLDS = (0.1, 0.25, 0.4)

# the PyTorch reference: FP16 for the FP16 gate; FP32 (half=False) for an FP32 engine, whatever PT_HALF says unless it is set explicitly
PT_HALF = os.environ.get("PT_HALF", "0" if suffix == "fp32" else "1") == "1"


def dets(m, im, half):
    b = m.predict(im, imgsz=IMGSZ, half=half, conf=0.1, verbose=False)[0].boxes
    return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()

def iou(a, b):
    lt, rb = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    i = np.prod(np.clip(rb - lt, 0, None))
    return i / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - i + 1e-9)

files = sorted(glob.glob(os.path.join(frames, "cap_*.png")))
src = [l.split(None, 1)[1].split("__")[0] for l in open(os.path.join(frames, "..", "seq_map.txt")).read().splitlines()]
per_frame = []
for f in files:
    im = cv2.imread(f)  # BGR, the order Ultralytics expects from an ndarray
    if os.environ.get("SQUARE") == "1":
        im = letterbox_square(im)
    per_frame.append((dets(pt, im, PT_HALF), dets(trt, im, False)))

res = {"stem": stem, "engine": suffix, "frames": len(files), "thresholds": {}}
for t in THRESHOLDS:
    n_pt = n_trt = n_match = 0
    ious, dscore = [], []
    first = {}  # source run -> [first frame with a PT detection, first with a TRT detection]
    for k, ((bp, sp, cp), (bt, st, ct)) in enumerate(per_frame):
        kp, kt = sp >= t, st >= t
        bp, sp, cp, bt, st, ct = bp[kp], sp[kp], cp[kp], bt[kt], st[kt], ct[kt]
        n_pt += len(bp); n_trt += len(bt)
        fr = first.setdefault(src[k], [None, None])
        fr[0] = k if fr[0] is None and len(bp) else fr[0]
        fr[1] = k if fr[1] is None and len(bt) else fr[1]
        used = set()
        for i in range(len(bp)):
            best, bj = 0.5, None
            for j in range(len(bt)):
                if j not in used and cp[i] == ct[j]:
                    v = iou(bp[i], bt[j])
                    if v >= best: best, bj = v, j
            if bj is not None:
                used.add(bj); n_match += 1; ious.append(best); dscore.append(abs(float(sp[i] - st[bj])))
    res["thresholds"][str(t)] = {
        "pt_dets": n_pt, "trt_dets": n_trt, "matched": n_match, "matched_of_pt": round(n_match / max(n_pt, 1), 4),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "mean_abs_score_diff": round(float(np.mean(dscore)), 4) if dscore else None,
        "source_runs": len(first), "first_det_frame_agree": sum(a == b for a, b in first.values()),
        "first_det_frame_both_found": sum(a is not None and b is not None for a, b in first.values())}
print(json.dumps(res))
json.dump(res, open(out, "w"), indent=1)
