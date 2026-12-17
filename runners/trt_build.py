"""Build FP16 TensorRT engines (batch 1, 640) for ultralytics and RF-DETR detectors, on the device that uses them.

    python -m runners.trt_build yolo26n yoloe26s ...   (engine is written next to the .pt in CLASPR_MODELS)
Run under runners/gpulock.sh; a failed build is retried up to 3 times, then reported and skipped.
"""
import sys

from runners.fm.backends import make_backend

if __name__ == "__main__":
    for name in sys.argv[1:]:
        for attempt in range(3):
            try:
                be = make_backend(name).load()
                if hasattr(be, "export_engine"):
                    be.export_engine()
                else:
                    be.model.export(format="engine", half=True, imgsz=640, device=0, batch=1)
                print("BUILT", name, flush=True)
                break
            except Exception as e:
                print("FAILED", name, attempt + 1, repr(e)[:200], flush=True)
