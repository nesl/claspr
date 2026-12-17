"""Bake the fixed SB prompts into YOLOE-26: set_classes once, save a detector that needs no text encoder, export its ONNX.

    python -m runners.yoloe_bake [n s m l x]      -> MODELS/yoloe_baked/yoloe-26<size>-seg-baked.{pt,onnx} + MANIFEST.sha256
Engines are device specific and are built from these files on the target (SOP section 7).
"""
import hashlib
import os
import sys

from runners.fm.backends import MODELS_DIR, SB_CLASSES

if __name__ == "__main__":
    from ultralytics import YOLOE
    out = os.path.join(MODELS_DIR, "yoloe_baked")
    os.makedirs(out, exist_ok=True)
    for s in sys.argv[1:] or "nsmlx":
        m = YOLOE(os.path.join(MODELS_DIR, "yoloe-26%s-seg.pt" % s))
        m.set_classes(SB_CLASSES, m.get_text_pe(SB_CLASSES))
        pt = os.path.join(out, "yoloe-26%s-seg-baked.pt" % s)
        m.save(pt)
        YOLOE(pt).export(format="onnx", imgsz=640, batch=1, device="cpu")
    with open(os.path.join(out, "MANIFEST.sha256"), "w") as fh:
        for f in sorted(os.listdir(out)):
            if f != "MANIFEST.sha256":
                fh.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest(), f))
