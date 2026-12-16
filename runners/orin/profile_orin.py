"""Orin wrapper around analysis.profiling.run_profile: adds TensorRT / fp16 YOLO backends, then runs the same driver.

  python -m runners.orin.profile_orin --model yolo11m_trt --runs cloud=DIR device=DIR --out OUT
Backend names: yolo11n_trt, yolo11m_trt (engine built on this Orin, FP16, 640 static),
yolo11n_pt16, yolo11m_pt16 (PyTorch fp16), yolo11n_pt32, yolo11m_pt32; others fall through to runners.fm.backends.
"""
import os
import sys

from runners.fm import backends as B

MODELS = os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr/models"))


class YoloVariant(B.UltralyticsBackend):
    def __init__(self, name, base, kind):
        self.name, self.base, self.kind = name, base, kind

    def load(self):
        from ultralytics import YOLO
        if self.kind == "trt":
            p = os.path.join(MODELS, "%s_fp16_orin.engine" % self.base)
            self.model = YOLO(p, task="detect")
        else:
            self.model = YOLO(os.path.join(MODELS, self.base + ".pt"))
        if self.kind == "pt16":
            import functools
            self.model.predict = functools.partial(self.model.predict, half=True)
        self.names = self.model.names
        return self

    def meta(self):
        return {"name": self.name, "kind": self.kind}


class QwenOrin(B.QwenVLBackend):
    """Same prompts/parsing as runners.fm.backends.QwenVLBackend; only the vLLM constructor is adapted to vLLM 0.20 on Jetson."""
    def load(self):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        hf = "Qwen/Qwen2.5-VL-%s-Instruct" % self.size
        self.processor = AutoProcessor.from_pretrained(hf, min_pixels=28 * 28 * 4, max_pixels=self.max_pixels)
        eager = os.environ.get("QWEN_EAGER", "1") == "1"
        self.llm = LLM(model=hf, max_model_len=self.max_model_len, gpu_memory_utilization=self.gpu_mem,
                       limit_mm_per_prompt={"image": 1}, dtype="bfloat16", enforce_eager=eager,
                       enable_prefix_caching=False, mm_processor_cache_gb=0,
                       mm_processor_kwargs={"min_pixels": 28 * 28 * 4, "max_pixels": self.max_pixels},
                       disable_log_stats=True, seed=0)
        self._eager = eager
        if self.mode == "grounding":
            self.sp = SamplingParams(temperature=0.0, max_tokens=256)
            self.prompt = B.GROUNDING_PROMPT
        else:
            self.sp = SamplingParams(temperature=0.0, max_tokens=4)
            self.prompt = B.DECISION_PROMPT
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        self.text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self

    def meta(self):
        m = super().meta(); m.update({"runtime": "vllm", "dtype": "bfloat16", "quant": "none", "enforce_eager": getattr(self, "_eager", None)})
        return m


_orig = B.make_backend


def make_backend(name, **kw):
    if name in B.ABLATION_RUNGS:
        return _orig(name, **kw)
    for kind in ("trt", "pt16", "pt32"):
        if name.endswith("_" + kind):
            return YoloVariant(name, name[:-len(kind) - 1], kind)
    if name.startswith("qwen"):
        size = "7B" if "7b" in name else "3B"
        mode = "decision" if "decision" in name else "grounding"
        return QwenOrin(size, mode)
    if name == "yoloworld_x":
        return B.YoloWorldBackend("yolov8x-worldv2")
    return _orig(name, **kw)


B.make_backend = make_backend
B.MODELS_DIR = MODELS

if __name__ == "__main__":
    from analysis.profiling import run_profile
    run_profile.main()
