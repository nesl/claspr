"""Build FP16 TensorRT engines ON the Thor (never copy engines between devices) and write a sidecar json with the versions.
  python -m deploy.thor.build_engine yolo11m [--sizes 640 960] [--workspace 4] [--force]
sizes: 640 -> <base>_fp16_thor.engine (640x640 static); 960 -> <base>_fp16_thor_960.engine (544x960 static, the SB camera)
Sidecar <engine>.meta.json: tensorrt, torch, cuda, gpu, jetpack/l4t, ultralytics, imgsz, build_s. An existing engine whose
sidecar TensorRT version differs from the installed one is rebuilt."""
import argparse
import json
import os
import time

from deploy.thor import thor_lib

SIZES = {"640": ([640, 640], ""), "960": ([544, 960], "_960")}


def target(models, base, size):
    imgsz, suffix = SIZES[size]
    return imgsz, os.path.join(models, "%s_fp16_thor%s.engine" % (base, suffix))


def is_current(dst, trt_version):
    side = dst + ".meta.json"
    if not (os.path.exists(dst) and os.path.exists(side)):
        return False
    try:
        return json.load(open(side)).get("tensorrt") == trt_version
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--sizes", nargs="+", default=["640", "960"], choices=list(SIZES))
    ap.add_argument("--models", default=os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr_thor/models")))
    ap.add_argument("--workspace", type=float, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    import tensorrt
    import torch
    import ultralytics
    from ultralytics import YOLO
    plat = thor_lib.platform_info()
    for size in a.sizes:
        imgsz, dst = target(a.models, a.base, size)
        if not a.force and is_current(dst, tensorrt.__version__):
            print("engine current:", dst)
            continue
        t = time.time()
        p = YOLO(os.path.join(a.models, a.base + ".pt")).export(format="engine", half=True, imgsz=imgsz, batch=1,
                                                                 workspace=a.workspace, device=0, verbose=False)
        os.replace(p, dst)
        onnx = os.path.join(a.models, a.base + ".onnx")
        if os.path.exists(onnx):
            os.remove(onnx)
        thor_lib.write_sidecar(dst, base=a.base, fp16=True, imgsz=imgsz, batch=1, tensorrt=tensorrt.__version__, torch=torch.__version__,
                               cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), ultralytics=ultralytics.__version__,
                               l4t=plat.get("l4t"), jetpack=plat.get("jetpack_pkg") or plat.get("jetpack"),
                               build_s=round(time.time() - t, 1), built_on=os.uname().nodename)
        print("built", dst, round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
