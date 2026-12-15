#!/usr/bin/env bash
# Build FP16 TensorRT engines ON this host (engines are never copied between GPUs/hosts).
#   bash deploy/h100/build_engines.sh [--gpu N] [--models yolo11l,yolo11m] [--imgsz 480,640]
# Writes $CLASPR_MODELS/engines/<model>_fp16_h100.engine and .engine.meta.json (TensorRT, torch, CUDA, GPU).
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
GPU=0; MODELS="yolo11l,yolo11m"; IMGSZ="480,640"
while [ $# -gt 0 ]; do case "$1" in
  --gpu) GPU="$2"; shift;; --models) MODELS="$2"; shift;; --imgsz) IMGSZ="$2"; shift;;
  *) echo "unknown $1"; exit 2;; esac; shift; done
PY="$(envpy claspr-core)"
[ -x "$PY" ] || { echo "claspr-core env missing (run setup.sh first)"; exit 1; }
mkdir -p "$CLASPR_MODELS/engines"
for m in ${MODELS//,/ }; do
  [ -f "$CLASPR_MODELS/$m.pt" ] || { echo "missing $CLASPR_MODELS/$m.pt"; exit 1; }
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONNOUSERSITE=1 "$PY" - "$m" "$IMGSZ" "$CLASPR_MODELS" <<'PY'
import json, os, shutil, sys, time
m, imgsz, root = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
dst = os.path.join(root, "engines", m + "_fp16_h100.engine")
if os.path.exists(dst) and os.path.exists(dst + ".meta.json"):
    print("engine exists:", dst); sys.exit(0)
import tensorrt, torch, ultralytics
from ultralytics import YOLO
t = time.time()
# device 0 here is the physical GPU selected by CUDA_VISIBLE_DEVICES
p = YOLO(os.path.join(root, m + ".pt")).export(format="engine", half=True, imgsz=imgsz, batch=1, device=0, verbose=False)
shutil.move(p, dst)
for ext in (".onnx",):
    f = os.path.join(root, m + ext)
    if os.path.exists(f): os.remove(f)
json.dump({"engine": dst, "weights": os.path.join(root, m + ".pt"), "imgsz": imgsz, "tensorrt": tensorrt.__version__,
           "torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__,
           "gpu": torch.cuda.get_device_name(0), "build_s": round(time.time() - t, 1),
           "size_mb": round(os.path.getsize(dst) / 2**20, 1)}, open(dst + ".meta.json", "w"), indent=1)
print("built", dst)
PY
done
