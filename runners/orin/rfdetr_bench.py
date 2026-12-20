"""RF-DETR on the Orin: timing (PyTorch fp16 and a TensorRT FP16 engine) and PyTorch-vs-TensorRT agreement, same frames.
  python -m runners.orin.rfdetr_bench SIZE FRAMES_DIR OUT.json         SIZE: nano small medium large xlarge 2xlarge
Needs RFDETR_LIBS (folder holding rfdetr and rfdetr_plus) on PYTHONPATH and the engine at
$CLASPR_MODELS/rfdetr/SIZE/rfdetr-SIZE_fp16_orin.engine (trtexec --fp16 on the exported ONNX, built on this board).
PyTorch path: the package's own predict() (preprocess, forward, postprocess), fp16. TensorRT path: GPU resize and normalise,
engine, top-300 query/class selection (the package's postprocess). Both are wall times of the whole call with CUDA synchronised.
Timing: 20 warm-up frames, then all frames, 5 reps, PyTorch then TensorRT per rep."""
import glob, json, os, sys, time
import cv2, numpy as np, tensorrt as trt, torch
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # strict FP32 always: cudnn conv TF32 is ON by default and would blur every FP32 reference and gate
import torch.nn.functional as F

size, frames, out = sys.argv[1:4]
reps, THRESHOLDS = 5, (0.25, 0.4, 0.5)
PREC = os.environ.get("ENGINE_PRECISION", "fp16")      # fp16: PT fp16 vs TRT FP16 engine; fp32: PT fp32 vs TRT FP32 engine
DT = "float32" if PREC == "fp32" else "float16"; PK, TK = ("pt32", "trt32") if PREC == "fp32" else ("pt16", "trt")
M = os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr/models"))
if size in ("xlarge", "2xlarge"):
    import rfdetr_plus as pkg
else:
    import rfdetr as pkg
name = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge",
        "xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}[size]
model = getattr(pkg, name)()
res = model.model.resolution
predictor = model.inference(compile=False, dtype=DT)
MEAN = torch.tensor(model.means, device="cuda").view(1, 3, 1, 1)
STD = torch.tensor(model.stds, device="cuda").view(1, 3, 1, 1)

engine_path = os.path.join(M, "rfdetr", size, "rfdetr-%s_%s_orin.engine" % (size, PREC))
eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(engine_path, "rb").read())
ctx = eng.create_execution_context()
bufs = {n: torch.empty(tuple(eng.get_tensor_shape(n)), device="cuda", dtype=torch.float16 if eng.get_tensor_dtype(n) == trt.float16 else torch.float32)
        for n in (eng.get_tensor_name(i) for i in range(eng.num_io_tensors))}
for n, b in bufs.items():
    ctx.set_tensor_address(n, b.data_ptr())
stream = torch.cuda.Stream()

def run_trt(im, thr):
    """RGB uint8 HxWx3 -> (boxes xyxy px, scores, class ids) above thr"""
    h, w = im.shape[:2]
    with torch.cuda.stream(stream):
        x = torch.from_numpy(im).cuda(non_blocking=True).permute(2, 0, 1)[None].float() / 255
        x = (F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False) - MEAN) / STD
        bufs["input"].copy_(x.to(bufs["input"].dtype))
        ctx.execute_async_v3(stream.cuda_stream)
        logits, boxes = bufs["labels"].float()[0], bufs["dets"].float()[0]
        sc, idx = logits.sigmoid().flatten().topk(300)
        q, c = idx // logits.shape[1], idx % logits.shape[1]
        b = boxes[q]
        xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) * torch.tensor([w, h, w, h], device="cuda")
        keep = sc > thr
        r = xyxy[keep].cpu().numpy(), sc[keep].cpu().numpy(), c[keep].cpu().numpy()
    stream.synchronize()
    return r

def run_pt(im, thr):
    d = predictor.predict(im, threshold=thr, include_source_image=False)
    torch.cuda.synchronize()
    return d.xyxy, d.confidence, d.class_id

def timed(fn, imgs):
    for im in imgs[:20]:
        fn(im, 0.5)
    ms = []
    for im in imgs:
        torch.cuda.synchronize(); t = time.perf_counter()
        fn(im, 0.5)
        torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1000)
    return {q: round(float(np.percentile(ms, p)), 2) for q, p in (("p50", 50), ("p90", 90), ("p99", 99))}

def iou(a, b):
    lt, rb = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    i = np.prod(np.clip(rb - lt, 0, None))
    return i / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - i + 1e-9)

files = sorted(glob.glob(os.path.join(frames, "cap_*.png")))
src = [l.split(None, 1)[1].split("__")[0] for l in open(os.path.join(frames, "..", "seq_map.txt")).read().splitlines()]
imgs = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]

agree = {}
for t in THRESHOLDS:
    n_pt = n_trt = n_match = 0
    ious, dscore, first = [], [], {}
    for k, im in enumerate(imgs):
        (bp, sp, cp), (bt, st, ct) = run_pt(im, t), run_trt(im, t)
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
    agree[str(t)] = {"pt_dets": n_pt, "trt_dets": n_trt, "matched": n_match, "matched_of_pt": round(n_match / max(n_pt, 1), 4),
                     "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
                     "mean_abs_score_diff": round(float(np.mean(dscore)), 4) if dscore else None,
                     "source_runs": len(first), "first_det_frame_agree": sum(a == b for a, b in first.values()),
                     "first_det_frame_both_found": sum(a is not None and b is not None for a, b in first.values())}
print(json.dumps({"agree": agree}), flush=True)
result = {"size": size, "resolution": res, "frames": len(imgs), "warmup": 20, "agreement": agree, "precision": PREC, "reps": {PK: [], TK: []},
          "versions": {"torch": torch.__version__, "tensorrt": trt.__version__}}
for r in range(reps):
    for k, fn in ((PK, run_pt), (TK, run_trt)):
        result["reps"][k].append(timed(fn, imgs))
        print(r + 1, k, result["reps"][k][-1], flush=True)
json.dump(result, open(out, "w"), indent=1)
