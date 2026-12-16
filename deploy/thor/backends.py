"""Thor backends for runners.fm.backends.make_backend (import this module for its side effect: it patches make_backend).

Reuses runners.orin.profile_orin (QwenOrin = vLLM constructor adapted to a recent vLLM; Orin variants) and only adds:
  * TensorRT engines built on THIS Thor:  <base>_fp16_thor.engine (640)  <base>_fp16_thor_960.engine (544x960)
      rung names  yolo11n_trt yolo11m_trt (640)   yolo11n_trt960 yolo11m_trt960 (544x960, canonical)   *_pt16 *_pt32 (PyTorch)
  * SimLingo action-only (merged LoRA + sdpa, persistent) fed with saved model inputs, rung name simlingo_action
Everything else (yoloworld_x, gdino_tiny, gdino_base, qwen3b_decision, qwen7b_decision, ...) falls through unchanged.
"""
import json
import os
import re
import time

import numpy as np

import runners.orin.profile_orin as po   # noqa: F401  (patches make_backend with the Orin variants; we wrap it below)
from runners.fm import backends as B

MODELS = os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr_thor/models"))
YOLO_RE = re.compile(r"^(yolo11[nmx])_(trt960|trt|pt16|pt32)$")


def engine_path(base, kind, models=None):
    """yolo11m + trt960 -> <models>/yolo11m_fp16_thor_960.engine ; trt -> yolo11m_fp16_thor.engine"""
    suffix = "_960" if kind == "trt960" else ""
    return os.path.join(models or MODELS, "%s_fp16_thor%s.engine" % (base, suffix))


class YoloThor(B.UltralyticsBackend):
    def __init__(self, name, base, kind):
        self.name, self.base, self.kind = name, base, kind

    def load(self):
        from ultralytics import YOLO
        if self.kind.startswith("trt"):
            p = engine_path(self.base, self.kind)
            if not os.path.exists(p):
                raise FileNotFoundError("%s missing: build it ON the Thor (deploy/thor/setup.sh --stage engines); never copy engines" % p)
            self.model = YOLO(p, task="detect")
        else:
            self.model = YOLO(os.path.join(MODELS, self.base + ".pt"))
            if self.kind == "pt16":
                import functools
                self.model.predict = functools.partial(self.model.predict, half=True)
        self.names = self.model.names
        return self

    def meta(self):
        m = {"name": self.name, "kind": self.kind, "device": "thor"}
        if self.kind.startswith("trt"):
            side = engine_path(self.base, self.kind) + ".meta.json"
            if os.path.exists(side):
                m["engine_meta"] = json.load(open(side))
        return m


class SimLingoAction(B.Backend):
    """SimLingo action-only, merged LoRA + sdpa (same variant as runners/orin/simlingo_bench.py 'merge_sdpa').
    The model input is a saved post-preprocessing DrivingInput dump (cycled), NOT the frame sent by the client: image
    preprocessing (crop/JPEG/tiling) is not part of the measurement, as in the Orin protocol. detect() returns no boxes.
    env: THOR_SL_DIR (checkout with simlingo_training), THOR_SL_CKPT, THOR_SL_CFG (hydra config.yaml), THOR_SL_DUMPS (space-separated .pt)."""
    name = "simlingo_action"
    mode = "action"
    target_classes = []

    def load(self):
        import sys
        import torch
        d = os.environ["THOR_SL_DIR"]
        os.chdir(d)
        sys.path.insert(0, d)
        os.environ["SL_COT"] = "0"
        os.environ["SL_LANG"] = "0"
        import hydra
        from omegaconf import OmegaConf
        from transformers import AutoProcessor
        from simlingo_training.utils.custom_types import DrivingInput
        cfg = OmegaConf.load(os.environ["THOR_SL_CFG"])
        cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
        proc = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
        tok = proc.tokenizer if "tokenizer" in proc.__dict__ else proc
        tok.add_special_tokens({"additional_special_tokens": ["<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
                                                              "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>"]})
        tok.padding_side = "left"
        dd = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        model = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module, processor=proc,
                                        cache_dir="pretrained/" + cfg.model.vision_model.variant.split("/")[1], _recursive_=False).to("cuda")
        torch.set_default_dtype(dd)
        model.load_state_dict(torch.load(os.environ["THOR_SL_CKPT"], map_location="cpu", weights_only=False))
        model.eval()
        lm = model.language_model
        lm.model = lm.model.merge_and_unload()
        base = lm.model.get_base_model() if hasattr(lm.model, "get_base_model") else lm.model
        from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention
        for mod in base.modules():
            if type(mod).__name__ == "Qwen2Attention":
                mod.__class__ = Qwen2SdpaAttention
        base.config._attn_implementation = "sdpa"
        self.model = model
        self.inputs = [DrivingInput(**torch.load(p, map_location="cuda", weights_only=False)["input"])
                       for p in os.environ["THOR_SL_DUMPS"].split()]
        self.i = 0
        return self

    def detect(self, frame):
        import torch
        mi = self.inputs[self.i % len(self.inputs)]
        self.i += 1
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            self.model(mi)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000.0
        return [], {"preprocess_ms": 0.0, "model_ms": ms, "postprocess_ms": 0.0}

    def warmup(self, n=3):
        for _ in range(n):
            self.detect(None)

    def meta(self):
        return {"name": self.name, "variant": "merge_sdpa", "input": "saved DrivingInput dumps (no image preprocessing)"}


_prev = B.make_backend


def make_backend(name, **kw):
    m = YOLO_RE.match(name)
    if m:
        return YoloThor(name, m.group(1), m.group(2))
    if name == "simlingo_action":
        return SimLingoAction()
    if name.startswith("qwen"):
        os.environ.setdefault("CLASPR_QWEN_GPU_MEM", "0.25" if "3b" in name else "0.35")   # 128 GB unified memory shared with the OS
    return _prev(name, **kw)


B.make_backend = make_backend
B.MODELS_DIR = MODELS
