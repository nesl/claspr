"""Wall time of the full ultralytics predict() call (preprocess + inference + NMS, CUDA synchronized), per frame.
  python -m runners.orin.predict_bench WEIGHTS_STEM FRAMES_DIR OUT.json [reps]
Env ENGINE_TAG=_640 uses the static 480x640 engine (build_engine STEM 480 640), the shape PyTorch letterboxes 800x600 to;
ENGINE_TAG=_928 the static 512x928 engine (Class C shape).
Env SQUARE=1 pre-letterboxes every frame to 640x640 (outside the timed call) so both backends get the same pixels.
PyTorch fp16 then TensorRT FP16 engine (CLASPR_MODELS/<stem>_fp16_orin.engine), interleaved per rep, imgsz 640, batch 1."""
import glob, json, os, sys, time
import cv2, numpy as np, torch, tensorrt, ultralytics
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # strict FP32 always: cudnn conv TF32 is ON by default and would blur every FP32 reference and gate
from ultralytics import YOLO
from runners.fm.backends import letterbox_square, open_vocab_model

stem, frames, out = sys.argv[1:4]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
M = os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr/models"))
IMGSZ = {"_640": (480, 640), "_928": (512, 928)}.get(os.environ.get("ENGINE_TAG"), 640)
files = sorted(glob.glob(os.path.join(frames, "cap_*.png")))
imgs = [cv2.imread(f) for f in files]  # BGR, the order Ultralytics expects from an ndarray
if os.environ.get("SQUARE") == "1":
    imgs = [letterbox_square(im) for im in imgs]
def load(k):
    if k in ("trt", "trt32"):
        prec = "fp32" if k == "trt32" else "fp16"
        return YOLO(os.path.join(M, stem + "_%s_orin%s.engine" % (prec, os.environ.get("ENGINE_TAG", ""))),
                    task="segment" if "yoloe" in stem else "detect"), False
    return open_vocab_model(os.path.join(M, stem + ".pt")), k == "pt16"

backends = os.environ.get("BACKENDS", "pt16,trt").split(",")
models = {k: load(k) for k in backends}

def sysfs(p):
    return open(p).read().strip()

def lat(m, half):
    for im in imgs[:20]:  # warm-up, discarded
        m.predict(im, imgsz=IMGSZ, half=half, verbose=False)
    ms = []
    for im in imgs:
        torch.cuda.synchronize()
        t = time.perf_counter()
        m.predict(im, imgsz=IMGSZ, half=half, verbose=False)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t) * 1000)
    return ms

res = {"stem": stem, "n_frames": len(imgs), "warmup": 20, "reps": {}, "versions": {
    "torch": torch.__version__, "tensorrt": tensorrt.__version__, "ultralytics": ultralytics.__version__},
    "clocks": {"gpu_hz": sysfs("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq"),
               "cpu_khz": sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
               "cpu_governor": sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")}}
for r in range(reps):
    for k in backends:
        a = np.array(lat(*models[k]))
        res["reps"].setdefault(k, []).append({q: round(float(np.percentile(a, p)), 2) for q, p in (("p50", 50), ("p90", 90), ("p99", 99))})
        print(r + 1, k, res["reps"][k][-1], flush=True)
json.dump(res, open(out, "w"), indent=1)
