"""Save per-frame detections (conf >= DUMP_CONF, default 0.1) for scoring against the SB ground truth; untimed.
  python -m runners.orin.dump_dets STEM OUT_DIR FRAMES_DIR [FRAMES_DIR ...]
STEM is an Ultralytics weights stem (PyTorch fp32, PyTorch fp16, TensorRT FP16 rect engine: ENGINE_TAG=_640 as in predict_bench)
or an RF-DETR size (nano small medium large xlarge 2xlarge; PyTorch fp32, PyTorch fp16, TensorRT FP16).
Writes OUT_DIR/<frames dir name>/STEM_<backend>.json: {frame index: [[x1, y1, x2, y2, conf, class], ...]} in 800x600 image pixels,
frames in name order, and OUT_DIR/MANIFEST.json (colour order and versions). Ultralytics models are fed BGR (what cv2 reads, the
order they expect from an ndarray); RF-DETR is fed RGB."""
import glob, json, os, sys
import cv2, numpy as np, torch
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # strict FP32 always: cudnn conv TF32 is ON by default and would blur every FP32 reference and gate

stem, out = sys.argv[1:3]
CONF = float(os.environ.get("DUMP_CONF", "0.1"))  # confidence floor of the saved detections
dirs = sys.argv[3:]
M = os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr/models"))
RFDETR = ("nano", "small", "medium", "large", "xlarge", "2xlarge")
RGB = stem in RFDETR
frame_sets = {}
for d in dirs:
    ims = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(d, "cap_*.png")))]
    frame_sets[os.path.basename(d.rstrip("/"))] = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in ims] if RGB else ims
os.makedirs(out, exist_ok=True)

def save(name, fn):
    for dname, imgs in frame_sets.items():
        res = {str(k): np.round(np.asarray(fn(im), dtype=float).reshape(-1, 6), 2).tolist() for k, im in enumerate(imgs)}
        os.makedirs(os.path.join(out, dname), exist_ok=True)
        json.dump(res, open(os.path.join(out, dname, "%s_%s.json" % (stem, name)), "w"))
        print(stem, dname, name, sum(len(v) for v in res.values()), flush=True)

if stem in RFDETR:
    if stem in ("xlarge", "2xlarge"):
        import rfdetr_plus as pkg
    else:
        import rfdetr as pkg
    cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge",
           "xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}[stem]
    model = getattr(pkg, cls)()
    BK = os.environ.get("BACKENDS", "pt32,pt16,trt").split(",")
    for name, dt in (("pt32", "float32"), ("pt16", "float16")):
        if name not in BK: continue
        p = model.inference(compile=False, dtype=dt)
        def run(im, p=p):
            d = p.predict(im, threshold=CONF, include_source_image=False)
            return np.concatenate([d.xyxy, d.confidence[:, None], d.class_id[:, None]], 1) if len(d.xyxy) else []
        save(name, run)
    # the TensorRT path is the one in rfdetr_bench; reuse its decoder by importing it would run the benchmark, so decode here
    import tensorrt as trt
    import torch.nn.functional as F
    res = model.model.resolution
    mean = torch.tensor(model.means, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(model.stds, device="cuda").view(1, 3, 1, 1)
    for bname, prec in (("trt", "fp16"), ("trt32", "fp32")):
        if bname not in BK: continue
        eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
            open(os.path.join(M, "rfdetr", stem, "rfdetr-%s_%s_orin.engine" % (stem, prec)), "rb").read())
        ctx = eng.create_execution_context()
        bufs = {n: torch.empty(tuple(eng.get_tensor_shape(n)), device="cuda", dtype=torch.float16 if eng.get_tensor_dtype(n) == trt.float16 else torch.float32)
                for n in (eng.get_tensor_name(i) for i in range(eng.num_io_tensors))}
        for n, b in bufs.items():
            ctx.set_tensor_address(n, b.data_ptr())
        def run_trt(im):
            h, w = im.shape[:2]
            x = torch.from_numpy(im).cuda().permute(2, 0, 1)[None].float() / 255
            x = (F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False) - mean) / std
            bufs["input"].copy_(x.to(bufs["input"].dtype))
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            logits, boxes = bufs["labels"].float()[0], bufs["dets"].float()[0]
            sc, idx = logits.sigmoid().flatten().topk(300)
            q, c = idx // logits.shape[1], idx % logits.shape[1]
            b = boxes[q]
            xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) * torch.tensor([w, h, w, h], device="cuda")
            keep = sc > CONF
            return torch.cat([xyxy[keep], sc[keep, None], c[keep, None].float()], 1).cpu().numpy()
        save(bname, run_trt)
else:
    from ultralytics import YOLO
    from runners.fm.backends import open_vocab_model
    tag = os.environ.get("ENGINE_TAG", "")
    imgsz = {"_640": (480, 640), "_928": (512, 928)}.get(tag, 640)
    pt = open_vocab_model(os.path.join(M, stem + ".pt"))
    task = "segment" if "yoloe" in stem else "detect"  # a YOLOE seg engine parsed as detect returns the mask coefficients as classes
    def trt(prec):
        return YOLO(os.path.join(M, "%s_%s_orin%s.engine" % (stem, prec, tag)), task=task)
    def run(m, half):
        def f(im):
            b = m.predict(im, imgsz=imgsz, half=half, conf=CONF, verbose=False)[0].boxes
            return torch.cat([b.xyxy, b.conf[:, None], b.cls[:, None]], 1).cpu().numpy() if len(b) else []
        return f
    for k in os.environ.get("BACKENDS", "pt32,pt16,trt").split(","):
        save(k, {"pt32": lambda: run(pt, False), "pt16": lambda: run(pt, True),
                 "trt": lambda: run(trt("fp16"), False), "trt32": lambda: run(trt("fp32"), False)}[k]())
import ultralytics
man = os.path.join(out, "MANIFEST.json")
m = json.load(open(man)) if os.path.exists(man) else {}
from importlib.metadata import version, PackageNotFoundError
def ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None
m[stem] = {"colour_order": "rgb" if RGB else "true_bgr", "ultralytics_module": ultralytics.__version__,
           "conf_floor": CONF,
           "imgsz": None if RGB else list(imgsz) if isinstance(imgsz, tuple) else imgsz,
           "libs": {k: ver(k) for k in ("torch", "tensorrt", "ultralytics", "transformers", "vllm", "rfdetr", "rfdetr_plus", "libreyolo")},
           "python_env": os.path.basename(sys.prefix.rstrip("/")), "python": sys.version.split()[0]}
json.dump(m, open(man, "w"), indent=1)
