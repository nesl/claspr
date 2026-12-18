"""Build FP16 (or, with --fp32, FP32) TensorRT engines (batch 1, 640) for ultralytics and RF-DETR detectors, on the device that uses them.

    python -m runners.trt_build yolo26n yoloe26s ...   (engine is written next to the .pt in CLASPR_MODELS)
Run under runners/gpulock.sh; a failed build is retried up to 3 times, then reported and skipped.
"""
import os
import sys

GPU = int(os.environ.get("A6000_INDEX", "1"))   # ultralytics rewrites CUDA_VISIBLE_DEVICES from device=, so the card is named here; run with CUDA_DEVICE_ORDER=PCI_BUS_ID

from runners.fm.backends import MODELS_DIR, SB_CLASSES, YoloWorldBackend, make_backend


def open_for_export(be, path):
    """The checkpoint at ``path`` opened the way ``be`` opens its own: YOLO-World with the SB vocabulary baked in."""
    if isinstance(be, YoloWorldBackend):
        from ultralytics import YOLOWorld
        model = YOLOWorld(path)
        model.set_classes(SB_CLASSES)
        return model
    from ultralytics import YOLO
    return YOLO(path, task="segment" if "seg" in os.path.basename(path) else "detect")   # YOLOE engines are segmentation graphs


if __name__ == "__main__":
    # --fp32: FP32 engine of a plain detector, MODELS/fp32; --rect: static 480x640 (the rectangular letterbox PyTorch uses for
    # 800x600 frames), MODELS/rect (FP16) or MODELS/rect32 (FP32). Never written over the default FP16 square engine.
    fp32, rect = "--fp32" in sys.argv, "--rect" in sys.argv
    folder = {(False, False): "", (True, False): "fp32", (False, True): "rect", (True, True): "rect32"}[(fp32, rect)]
    for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
        for attempt in range(3):
            try:
                be = make_backend(name).load()
                if folder:
                    link = os.path.join(MODELS_DIR, folder, be.stem + ".pt")
                    os.makedirs(os.path.dirname(link), exist_ok=True)
                    if not os.path.exists(link):
                        os.symlink(os.path.abspath(be.artifact), link)   # the checkpoint the backend loaded, wherever it was found
                    open_for_export(be, link).export(format="engine", half=not fp32, imgsz=[480, 640] if rect else 640, device=GPU, batch=1)
                elif hasattr(be, "export_engine"):
                    be.export_engine()
                else:
                    be.model.export(format="engine", half=True, imgsz=640, device=GPU, batch=1)
                print("BUILT", name, flush=True)
                break
            except Exception as e:
                print("FAILED", name, attempt + 1, repr(e)[:200], flush=True)
