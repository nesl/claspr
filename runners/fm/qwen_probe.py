"""Offline probe of the Qwen2.5-VL decision rung on saved SB frames (not used by the live rung).

Same model, processor settings, sampling (greedy, max_tokens 4) and live prompt as
runners.fm.backends.QwenVLBackend(mode='decision'); in addition records the first-token
log-probability of yes / no, and supports one alternative prompt ('ped').
Run in the claspr-vlm env on the A6000 (see analysis/qwen_person/run_probe.py).
"""
import math
import os

from runners.fm.backends import DECISION_PROMPT

# The only variant tested: explicit pedestrian wording, otherwise the same one-word format.
PED_PROMPT = ("This is a forward-facing car camera. Is there a person (a pedestrian standing or walking) "
              "on or near the road ahead, even if small or far away? Answer with exactly one word: yes or no.")
PROMPTS = {"live": DECISION_PROMPT, "ped": PED_PROMPT}


class Probe:
    def __init__(self, size="7B", gpu_mem=0.70, max_pixels=800 * 600):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        hf = "Qwen/Qwen2.5-VL-%s-Instruct" % size
        self.processor = AutoProcessor.from_pretrained(hf, min_pixels=28 * 28 * 4, max_pixels=max_pixels)
        self.llm = LLM(model=hf, max_model_len=4096, gpu_memory_utilization=gpu_mem,
                       limit_mm_per_prompt={"image": 1}, dtype="bfloat16", enforce_eager=False,
                       enable_prefix_caching=False, disable_mm_preprocessor_cache=True,
                       mm_processor_kwargs={"min_pixels": 28 * 28 * 4, "max_pixels": max_pixels},
                       disable_log_stats=True, seed=0)
        self.sp = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20)

    def _text(self, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def ask(self, img, prompt_key):
        """img: PIL RGB. Returns (text, p_yes, p_no) with first-token probabilities (top-20 only)."""
        out = self.llm.generate([{"prompt": self._text(PROMPTS[prompt_key]), "multi_modal_data": {"image": img}}],
                                self.sp, use_tqdm=False)[0].outputs[0]
        text = out.text
        lp = out.logprobs[0] if out.logprobs else {}
        py = pn = 0.0
        for _, v in lp.items():
            tok = (v.decoded_token or "").strip().lower()
            if tok == "yes":
                py += math.exp(v.logprob)
            elif tok == "no":
                pn += math.exp(v.logprob)
        return text, py, pn
