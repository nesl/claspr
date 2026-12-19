"""Detector / VLM backends with a common interface.

Each backend: load(), warmup(n), detect(frame_rgb) -> (dets, timing)
dets   : list of {cls, conf, x1, y1, x2, y2} in pixels of the input frame
timing : {preprocess_ms, model_ms, postprocess_ms, ...extra keys}
Frames are RGB-ordered uint8 ndarrays (H, W, 3) as sent by the SB client.
"""
import glob
import hashlib
import json
import os
import re
import time

import numpy as np

from runners.paths import MODELS as MODELS_DIR
SB_CLASSES = ["car", "truck", "motorcycle", "bicycle", "person"]
# classes that count for the SB brake rule (truck is requested from open-vocab models only)
TARGET_CLASSES = ["car", "motorcycle", "bicycle", "person"]
NATIVE_IMGSZ = (608, 800)   # rect inference size of 800x600 frames (stride-32 padded), no downscale
GDINO_PROMPT = "car. truck. person. bicycle. motorcycle."


def sha256_file(path):
    """The sha256 of a file, hex."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_suffix(s, suffix):
    return s[:-len(suffix)] if s.endswith(suffix) else s


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Backend:
    name = "base"
    # extra target class names this backend may emit (e.g. "vehicle")
    target_classes = TARGET_CLASSES
    mode = "detector"
    artifact = ""         # the weights or engine file load() opened, and its sha256, for the profile rows and manifests
    artifact_sha256 = ""

    def load(self):
        raise NotImplementedError

    def detect(self, frame):
        raise NotImplementedError

    def warmup(self, n=3):
        dummy = np.full((600, 800, 3), 114, np.uint8)
        for _ in range(n):
            self.detect(dummy)

    def meta(self):
        return {"name": self.name}


class UltralyticsBackend(Backend):
    conf = None     # detection confidence floor; None = the library default (0.25)
    half = False    # FP16 PyTorch inference (suffix _pt16)
    imgsz = None    # inference size (h, w); None = the library default letterbox (suffix _pt16n: native 608x800 rect)

    def __init__(self, name, ext=".pt"):
        self.name = self.stem = name
        self.ext = ext

    def _artifact(self, path):
        """Remember the file a model was loaded from (and its sha256 when it is a local file)."""
        self.artifact, self.artifact_sha256 = path, sha256_file(path) if os.path.isfile(path) else ""

    def load(self):
        from ultralytics import YOLO
        w = os.path.join(MODELS_DIR, self.stem + self.ext)
        if not os.path.exists(w):
            if self.ext != ".pt":   # an engine that is not there is an error, never a quiet switch to PyTorch timings
                raise FileNotFoundError("{}: no {} engine at {}".format(self.name, self.ext, w))
            w = self.stem + ".pt"   # a checkpoint name ultralytics may fetch
        self._artifact(w)
        self.model = YOLO(w, task="segment" if "seg" in self.stem else "detect")
        self.names = self.model.names
        return self

    def detect(self, frame):
        _sync()
        t0 = time.perf_counter()
        res = self.model.predict(frame, verbose=False, half=self.half, **({"imgsz": self.imgsz} if self.imgsz else {}), **({"conf": self.conf} if self.conf else {}))
        _sync()
        t1 = time.perf_counter()
        r = res[0]
        dets = []
        for b in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
            dets.append({"cls": self.names[int(b.cls[0])], "conf": float(b.conf[0]),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        t2 = time.perf_counter()
        sp = getattr(r, "speed", {}) or {}
        pre, inf, post = sp.get("preprocess"), sp.get("inference"), sp.get("postprocess")
        if pre is None:
            pre, inf, post = 0.0, (t1 - t0) * 1000, 0.0
        return dets, {"preprocess_ms": pre, "model_ms": inf,
                      "postprocess_ms": post + (t2 - t1) * 1000}


class YoloWorldBackend(UltralyticsBackend):
    def __init__(self, name="yolov8x-worldv2"):
        self.name = self.stem = name

    def load(self):
        from ultralytics import YOLOWorld
        w = os.path.join(MODELS_DIR, self.name + ".pt")
        w = w if os.path.exists(w) else self.name + ".pt"
        self._artifact(w)
        self.model = YOLOWorld(w)
        self.model.set_classes(SB_CLASSES)
        self.names = self.model.names
        return self


class YoloeBackend(UltralyticsBackend):
    def load(self):
        from ultralytics import YOLOE
        self._artifact(os.path.join(MODELS_DIR, self.name + ".pt"))
        self.model = YOLOE(self.artifact)
        self.model.set_classes(SB_CLASSES, self.model.get_text_pe(SB_CLASSES))
        self.names = self.model.names
        return self


class RfdetrBackend(Backend):
    """RF-DETR (rfdetr package, COCO ids); timing is one model_ms (the package does not split stages).
    XL and 2XL come from rfdetr_plus. engine=True loads the FP16 TensorRT engine written by export_engine()."""
    CLASSES = {"nano": "Nano", "small": "Small", "medium": "Medium", "large": "Large", "xl": "XLarge", "2xl": "2XLarge"}

    def __init__(self, size, thr=0.25, engine=False):
        self.name = "rfdetr_" + size + ("_trt" if engine else "")
        self.size = size
        self.thr = thr
        self.use_engine = engine
        self.half = False   # FP16 PyTorch predictor (suffix _pt16)
        self.engine_dir = os.path.join(MODELS_DIR, "rfdetr_trt", size)

    def load(self):
        import rfdetr
        from rfdetr.assets.coco_classes import COCO_CLASSES
        self.names = COCO_CLASSES
        if self.use_engine:
            found = glob.glob(os.path.join(self.engine_dir, "*_fp16.trt"))
            if not found:
                raise FileNotFoundError("{}: no *_fp16.trt engine in {}".format(self.name, self.engine_dir))
            self.artifact, self.artifact_sha256 = found[0], sha256_file(found[0])
            self.model = rfdetr.RFDETRInference(found[0], device="cuda")
        else:
            if self.size in ("xl", "2xl"):
                import rfdetr_plus as rfdetr
            self.model = getattr(rfdetr, "RFDETR" + self.CLASSES[self.size])(device="cuda")
            if self.half:
                import torch
                self.model = self.model.inference(compile=False, dtype=torch.float16)
        return self

    def export_engine(self):
        self.model.export(output_dir=self.engine_dir, format="tensorrt", fp16=True)

    def detect(self, frame):
        _sync()
        t0 = time.perf_counter()
        d = self.model.predict(frame, threshold=self.thr)
        _sync()
        t1 = time.perf_counter()
        dets = [{"cls": self.names[int(c)], "conf": float(s), "x1": float(b[0]), "y1": float(b[1]),
                 "x2": float(b[2]), "y2": float(b[3])} for b, s, c in zip(d.xyxy, d.confidence, d.class_id)]
        return dets, {"preprocess_ms": 0.0, "model_ms": (t1 - t0) * 1000, "postprocess_ms": 0.0}


class OvDeimBackend(Backend):
    """OV-DEIM (LibreYOLO port, CC BY-NC weights). Run in the envs/ovdeim environment."""
    def __init__(self, size):
        self.name = "ovdeim_" + size
        self.size = size

    def load(self):
        from libreyolo import LibreOpenVocab
        self.model = LibreOpenVocab("ov-deim-" + self.size)
        self.model.set_classes(SB_CLASSES)
        return self

    def detect(self, frame):
        _sync()
        t0 = time.perf_counter()
        r = self.model.predict(frame)
        r = r[0] if isinstance(r, (list, tuple)) else r
        _sync()
        t1 = time.perf_counter()
        dets = [{"cls": r.names[int(c)], "conf": float(s), "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]),
                 "y2": float(b[3])} for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        return dets, {"preprocess_ms": 0.0, "model_ms": (t1 - t0) * 1000, "postprocess_ms": 0.0}


class HFDetectorBase(Backend):
    device = "cuda"

    def _dev(self):
        import torch
        return "cuda" if (torch.cuda.is_available() and self.device == "cuda") else "cpu"


class DetrBackend(HFDetectorBase):
    def __init__(self, name="facebook/detr-resnet-50", thr=0.1, device="cuda"):
        self.name = "detr"
        self.hf = name
        self.thr = thr
        self.device = device

    def load(self):
        from transformers import AutoImageProcessor, DetrForObjectDetection
        self.proc = AutoImageProcessor.from_pretrained(self.hf)
        self.model = DetrForObjectDetection.from_pretrained(self.hf).eval().to(self._dev())
        self.id2label = self.model.config.id2label
        return self

    def detect(self, frame):
        import torch
        dev = self._dev()
        t0 = time.perf_counter()
        inp = self.proc(images=frame, return_tensors="pt").to(dev)
        _sync(); t1 = time.perf_counter()
        with torch.no_grad():
            out = self.model(**inp)
        _sync(); t2 = time.perf_counter()
        h, w = frame.shape[:2]
        r = self.proc.post_process_object_detection(out, threshold=self.thr, target_sizes=[(h, w)])[0]
        dets = []
        for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()):
            dets.append({"cls": self.id2label[l], "conf": s, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]})
        t3 = time.perf_counter()
        return dets, {"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000,
                      "postprocess_ms": (t3 - t2) * 1000}


class GroundingDinoBackend(HFDetectorBase):
    def __init__(self, hf="IDEA-Research/grounding-dino-tiny", name="gdino_tiny", box_thr=0.25,
                 text_thr=0.25, device="cuda"):
        self.name = name
        self.hf = hf
        self.box_thr = box_thr
        self.text_thr = text_thr
        self.device = device

    def load(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(self.hf)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.hf).eval().to(self._dev())
        return self

    def detect(self, frame):
        import torch
        dev = self._dev()
        t0 = time.perf_counter()
        inp = self.proc(images=frame, text=GDINO_PROMPT, return_tensors="pt").to(dev)
        _sync(); t1 = time.perf_counter()
        with torch.no_grad():
            out = self.model(**inp)
        _sync(); t2 = time.perf_counter()
        h, w = frame.shape[:2]
        kw = dict(threshold=self.box_thr, text_threshold=self.text_thr, target_sizes=[(h, w)])
        try:
            r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, **kw)[0]
        except TypeError:
            kw["box_threshold"] = kw.pop("threshold")
            r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, **kw)[0]
        labels = r.get("text_labels", r.get("labels"))
        dets = []
        for s, l, b in zip(r["scores"].tolist(), labels, r["boxes"].tolist()):
            l = str(l).strip().lower()
            # phrase may be merged ("car truck"): keep first known class word
            c = next((k for k in SB_CLASSES if k in l), l)
            dets.append({"cls": c, "conf": s, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]})
        t3 = time.perf_counter()
        return dets, {"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000,
                      "postprocess_ms": (t3 - t2) * 1000}


# ---------------------------------------------------------------- VLM ---
GROUNDING_PROMPT = "Locate every car, truck, motorcycle, bicycle and person in the image, output bbox coordinates in JSON format."
# NOTE: an explicit 'output [] if none' clause made Qwen2.5-VL-3B answer [] even for visible cars (tested), so it is omitted.
DECISION_PROMPT = ("Is there a car, truck, pedestrian or cyclist anywhere ahead on the road in front of the camera, "
                   "even far away? Answer with exactly one word: yes or no.")


def parse_boxes(text):
    """Robust parse of Qwen2.5-VL grounding output. Returns (list of dets, ok_flag)."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    items = None
    try:
        items = json.loads(s)
    except Exception:
        # truncated or malformed: salvage individual objects
        objs = re.findall(r"\{[^{}]*\}", s)
        items = []
        for o in objs:
            try:
                items.append(json.loads(o))
            except Exception:
                m = re.search(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", o)
                if m:
                    lab = re.search(r"label\"?\s*:\s*\"([^\"]+)\"", o)
                    items.append({"bbox_2d": [float(g) for g in m.groups()], "label": lab.group(1) if lab else "car"})
        if not items:
            m = re.findall(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", s)
            items = [{"bbox_2d": [float(g) for g in t], "label": "car"} for t in m]
        if not items and s not in ("[]", ""):
            return [], False
    if isinstance(items, dict):
        items = [items]
    dets = []
    for it in items if isinstance(items, list) else []:
        try:
            b = it.get("bbox_2d") or it.get("bbox")
            lab = str(it.get("label", "car")).lower()
            c = next((k for k in SB_CLASSES if k in lab), None)
            if c is None:
                c = "car" if "vehicle" in lab else "person" if "pedestrian" in lab else "bicycle" if ("bike" in lab or "cyclist" in lab) else lab
            dets.append({"cls": c, "conf": 1.0, "x1": float(b[0]), "y1": float(b[1]),
                         "x2": float(b[2]), "y2": float(b[3])})
        except Exception:
            return dets, False
    return dets, True


class QwenVLBackend(Backend):
    """Qwen2.5-VL through vLLM (in-process LLM). Run with the claspr-vlm env.

    mode='grounding': detect() returns the parsed boxes (conf fixed to 1.0, so the server's
    conf>0.3 test always passes; ROI + class tests still apply).
    mode='decision' : detect() returns a single synthetic full-frame box (0,0,W,H, cls 'car',
    conf 1.0) when the answer is 'yes', else []. The full-frame box centre x = W/2 = 400 lies in
    the default ROI 300-500, so a 'yes' counts as one hit in the consecutive-hit logic; 'no'
    resets the counter. (For other frame widths, centre stays W/2.)
    """
    def __init__(self, size="3B", mode="grounding", gpu_mem=None, max_model_len=4096,
                 max_pixels=800 * 600, hf_root=None):
        self.size = size
        self.mode = mode
        self.name = "qwen25vl_%s_%s" % (size.lower(), mode)
        self.gpu_mem = gpu_mem or float(os.environ.get("CLASPR_QWEN_GPU_MEM", 0) or 0) or {"3B": 0.30, "7B": 0.70}[size]   # 7B: 0.55 failed with 8 GB held by other processes
        self.max_model_len = max_model_len
        self.max_pixels = max_pixels
        self.parse_failures = 0
        self.last_raw = ""
        self.last_out_tokens = 0

    def meta(self):
        return {"name": self.name, "max_pixels": self.max_pixels, "min_pixels": 28 * 28 * 4,
                "gpu_memory_utilization": self.gpu_mem, "max_model_len": self.max_model_len,
                "note": "800x600 = 480000 px <= max_pixels, so no downscale; resized to multiples of 28"}

    def load(self):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # in-process engine: manual stepping + torch mem stats
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        hf = "Qwen/Qwen2.5-VL-%s-Instruct" % self.size
        self.processor = AutoProcessor.from_pretrained(hf, min_pixels=28 * 28 * 4, max_pixels=self.max_pixels)
        self.llm = LLM(model=hf, max_model_len=self.max_model_len, gpu_memory_utilization=self.gpu_mem,
                       limit_mm_per_prompt={"image": 1}, dtype="bfloat16", enforce_eager=False,
                       enable_prefix_caching=False, disable_mm_preprocessor_cache=True,
                       mm_processor_kwargs={"min_pixels": 28 * 28 * 4, "max_pixels": self.max_pixels},
                       disable_log_stats=True, seed=0)
        if self.mode == "grounding":
            self.sp = SamplingParams(temperature=0.0, max_tokens=256)
            self.prompt = GROUNDING_PROMPT
        else:
            self.sp = SamplingParams(temperature=0.0, max_tokens=4)
            self.prompt = DECISION_PROMPT
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        self.text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self

    def detect(self, frame):
        """Single request through the in-process engine, stepped manually so that
        preprocess (HF image processor + tokenization inside add_request), prefill (steps until the
        first output token = TTFT) and decode (remaining steps) are timed separately."""
        from PIL import Image
        h, w = frame.shape[:2]
        eng = self.llm.llm_engine
        self._rid = getattr(self, "_rid", 0) + 1
        rid = "r%d" % self._rid
        img = Image.fromarray(frame)
        t0 = time.perf_counter()
        eng.add_request(rid, {"prompt": self.text, "multi_modal_data": {"image": img}}, self.sp)
        t1 = time.perf_counter()
        t_first = None
        final = None
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.request_id != rid:
                    continue
                if t_first is None and len(o.outputs[0].token_ids) > 0:
                    t_first = time.perf_counter()
                if o.finished:
                    final = o
        t2 = time.perf_counter()
        if t_first is None:
            t_first = t2
        text = final.outputs[0].text
        self.last_raw = text
        ntok = len(final.outputs[0].token_ids)
        self.last_out_tokens = ntok
        tim = {"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000, "postprocess_ms": 0.0,
               "prefill_ms": (t_first - t1) * 1000, "decode_ms": (t2 - t_first) * 1000,
               "out_tokens": ntok, "prompt_tokens": len(final.prompt_token_ids)}
        t3 = time.perf_counter()
        if self.mode == "grounding":
            dets, ok = parse_boxes(text)
            if not ok:
                self.parse_failures += 1
                tim["parse_fail"] = 1
        else:
            yes = text.strip().lower().startswith("yes")
            dets = [{"cls": "car", "conf": 1.0, "x1": 0.0, "y1": 0.0, "x2": float(w), "y2": float(h)}] if yes else []
        tim["postprocess_ms"] = (time.perf_counter() - t3) * 1000
        return dets, tim


# named rungs from the VLM ablation (results/summaries/vlm_ablation.md): name -> (model, fmt, max_pixels, roi, precision)
ABLATION_RUNGS = {
    "qwen3vl2b_decision_roi": ("qwen3vl_2b", "sb_decision", 480000, "road2x", "bf16"),
    "florence2_base_roi": ("florence2_base", "compact", 480000, "road2x", "bf16"),
}


def make_backend(name, **kw):
    n = name.lower()
    if n in ("simlingo", "epona", "alpamayo15", "fastworld"):
        from runners.fm import backends_vla
        return {"simlingo": backends_vla.SimLingoBackend, "epona": backends_vla.EponaBackend,
                "alpamayo15": backends_vla.AlpamayoBackend, "fastworld": backends_vla.FastWorldBackend}[n]()
    if n.endswith("_pt16n"):
        be = make_backend(n[:-6])
        be.half, be.imgsz = True, NATIVE_IMGSZ
        return be
    if n.startswith("rfdetr_") and not n.endswith("_pt16"):
        return RfdetrBackend(strip_suffix(n[7:], "_trt"), engine=n.endswith("_trt"))
    if n.endswith("_pt16"):
        be = make_backend(n[:-5])
        be.half = True      # the weights path of open-vocab backends is derived from their name, which therefore stays
        return be
    if re.search(r"_trt(32)?r?$", n):
        # TensorRT engine built by runners.trt_build (vocabulary of open-vocab models is baked in). Suffix: _trt FP16 640x640
        # square; _trt32 FP32 square (MODELS/fp32); _trtr / _trt32r FP16 / FP32 at the rectangular 480x640 shape PyTorch uses for
        # 800x600 frames (MODELS/rect, MODELS/rect32); the FP32 and rect variants are for plain detectors.
        suffix = re.search(r"_trt(32)?r?$", n).group()
        folder = {"_trt": "", "_trt32": "fp32", "_trtr": "rect", "_trt32r": "rect32"}[suffix]
        stem = make_backend(n[:-len(suffix)]).name
        be = UltralyticsBackend(os.path.join(folder, stem), ".engine")
        be.name = n
        return be
    if re.fullmatch(r"yolo26[nsmlx]|yolo11[nmlx]|yolov8[sx]", n):
        return UltralyticsBackend(n)
    if re.fullmatch(r"yoloe26[nsmlx]_baked", n):
        return UltralyticsBackend("yoloe_baked/yoloe-26%s-seg-baked" % n[7])
    if re.fullmatch(r"yoloe26[nsmlx]", n):
        return YoloeBackend("yoloe-26%s-seg" % n[-1])
    if re.fullmatch(r"ovdeim_[sml]", n):
        return OvDeimBackend(n[7])
    if n.startswith("yolov8") and "world" in n:
        return YoloWorldBackend(n)
    if n.startswith("yolo-world"):
        return YoloWorldBackend(kw.get("weights", "yolov8x-worldv2"))
    if n == "yoloworld":
        return YoloWorldBackend(kw.get("weights", "yolov8x-worldv2"))
    if n in ("detr",):
        return DetrBackend()
    if n in ("gdino_tiny", "gdino"):
        return GroundingDinoBackend()
    if n == "gdino_base":
        return GroundingDinoBackend("IDEA-Research/grounding-dino-base", "gdino_base")
    if n in ABLATION_RUNGS:
        # VLM-ablation variants (runners/fm/backends_ablation.py): same detect() interface; decision = synthetic
        # full-frame box on 'yes', grounding = boxes in full-frame coordinates (ROI crop mapped back)
        from runners.fm.backends_ablation import make_ablation_backend
        model, fmt, px, roi, quant = ABLATION_RUNGS[n]
        be = make_ablation_backend(model, fmt, px, roi, quant)
        be.name = n
        return be
    if n.startswith(("qwen35", "gemma4", "gemma3")):
        # qwen35_2b / gemma4_e2b (vLLM only), optional _fp8 suffix: yes/no decision, thinking off
        from runners.fm.backends_ablation import make_ablation_backend
        be = make_ablation_backend(strip_suffix(n, "_fp8"), "sb_decision", quant="fp8" if n.endswith("_fp8") else "bf16")
        be.name = n
        return be
    if n.startswith("qwen"):
        # qwen3b_grounding, qwen7b_decision
        size = "7B" if "7b" in n else "3B"
        mode = "decision" if "decision" in n else "grounding"
        return QwenVLBackend(size, mode)
    raise ValueError(name)
