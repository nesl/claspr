"""Build the edge-tier TensorRT FP16 engine (YOLO11l) on the local GPU via ultralytics export.

Run under the GPU lock with CUDA_DEVICE_ORDER=PCI_BUS_ID (ultralytics overrides CUDA_VISIBLE_DEVICES
from --device, so pass the physical index). Engines are specific to
the GPU, TensorRT and CUDA version they were built with: build where it will run, never copy.
"""
import argparse
import json
import os
import shutil

import torch
import ultralytics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/claspr_models/yolo11l.pt"))
    ap.add_argument("--out", default=os.path.expanduser("~/claspr_models/engines/yolo11l_fp16_a6000.engine"))
    ap.add_argument("--device", type=int, default=1)   # PCI-bus-ordered GPU index (A6000)
    ap.add_argument("--imgsz", type=int, nargs=2, default=[480, 640])
    a = ap.parse_args()
    import tensorrt
    from ultralytics import YOLO
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    m = YOLO(a.weights)
    path = m.export(format="engine", half=True, imgsz=a.imgsz, device=a.device, batch=1, workspace=4, simplify=True)
    shutil.move(path, a.out)
    meta = {"engine": a.out, "weights": a.weights, "imgsz": a.imgsz, "tensorrt": tensorrt.__version__,
            "torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0)}
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
