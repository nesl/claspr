"""Build a FP16 TensorRT engine ON the Orin from a .pt (never copy engines between devices).
  python -m runners.orin.build_engine yolo11m   -> ~/claspr/models/yolo11m_fp16_orin.engine (+ .meta.json)"""
import json, os, sys, time
base = sys.argv[1]
# optional: H W (static rectangular engine, e.g. 544 960 for the 960x512 Class C camera) -> <base>_fp16_orin_<W>.engine
sz = [int(sys.argv[2]), int(sys.argv[3])] if len(sys.argv) > 3 else 640
suffix = "" if sz == 640 else "_%d" % sz[1]
M = os.path.expanduser("~/claspr/models")
from ultralytics import YOLO
import tensorrt, torch
t = time.time()
p = YOLO(os.path.join(M, base + ".pt")).export(format="engine", half=True, imgsz=sz, batch=1, workspace=2, device=0, verbose=False)
dst = os.path.join(M, base + "_fp16_orin%s.engine" % suffix)
os.replace(p, dst)
onnx = os.path.join(M, base + ".onnx")
if os.path.exists(onnx): os.remove(onnx)
json.dump({"base": base, "fp16": True, "imgsz": sz, "batch": 1, "tensorrt": tensorrt.__version__, "torch": torch.__version__,
           "build_s": time.time() - t, "size_mb": os.path.getsize(dst) / 2**20}, open(dst + ".meta.json", "w"), indent=1)
print("built", dst, time.time() - t)
