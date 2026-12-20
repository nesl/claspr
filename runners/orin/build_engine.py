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
_create = tensorrt.Builder.create_builder_config


def _strict_config(self):
    """Every build clears the TF32 flag (TensorRT may otherwise run FP32 layers in TF32 on the Orin's Ampere GPU), so an engine is FP16 or true FP32."""
    config = _create(self)
    config.clear_flag(tensorrt.BuilderFlag.TF32)
    return config


try:
    tensorrt.Builder.create_builder_config = _strict_config
except (TypeError, AttributeError) as exc:       # an immutable binding: say so, the build then keeps TensorRT's default
    print("WARNING: could not clear the TF32 flag on engine builds: %r" % (exc,), file=sys.stderr)
t = time.time()
p = YOLO(os.path.join(M, base + ".pt")).export(format="engine", half=True, imgsz=sz, batch=1, workspace=2, device=0, verbose=False)
dst = os.path.join(M, base + "_fp16_orin%s.engine" % suffix)
os.replace(p, dst)
onnx = os.path.join(M, base + ".onnx")
if os.path.exists(onnx): os.remove(onnx)
json.dump({"base": base, "fp16": True, "tf32": False, "imgsz": sz, "batch": 1, "tensorrt": tensorrt.__version__, "torch": torch.__version__,
           "build_s": time.time() - t, "size_mb": os.path.getsize(dst) / 2**20}, open(dst + ".meta.json", "w"), indent=1)
print("built", dst, time.time() - t)
