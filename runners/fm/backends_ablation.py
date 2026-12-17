"""VLM ablation backends (additive; runners/fm/backends.py is untouched).

Same interface as runners/fm/backends.py: load(), warmup(n), detect(frame_rgb) -> (dets, timing),
dets in pixels of the FULL input frame (ROI crops and resizes are mapped back), timing has
preprocess_ms / model_ms / postprocess_ms plus prefill_ms (time to first token), decode_ms, out_tokens,
prompt_tokens.

Axes of one backend (AblSpec):
  model    qwen25vl_3b | qwen25vl_7b | qwen3vl_2b | florence2_base | florence2_large | internvl | smolvlm_256m |
           smolvlm_500m | smolvlm2_256m | moondream2
  fmt      sb_decision | sc_perception | sc_decision | sa_perception (constrained-output policy modes, see
           MODE_PROMPT / CONSTRAINT), full (= grounding_long), compact; decision (yes/no -> synthetic full-frame box), compact (<=1 box, <=24 new tokens, constrained prompt),
           full (the existing grounding prompt, <=256 new tokens). Unsupported combos raise NotSupported.
  pixels   max image pixels after the optional ROI crop: 480000 (full, as the existing wrappers), 240000, 120000
  roi      None or 'road' (fixed crop (200,85,600,285) of the 800x600 frame, see ROI_ROAD) or 'road2x' (same crop
           upscaled x2 before the model)
  quant    bf16 | awq (Qwen2.5-VL only, vLLM)
"""
import glob
import os
import re
import time
from dataclasses import dataclass


from runners.paths import MODELS
from runners.fm.backends import (Backend, DECISION_PROMPT, GROUNDING_PROMPT, SB_CLASSES, parse_boxes, strip_suffix)

# ROI of the road ahead: all 248 screen2 GT boxes lie in x 378..429, y 176..194 (68..221 m, 800x600 frame).
# The crop is the union of the GT boxes padded to a 400x200 window centred on it (>=170 px side and >=80 px
# vertical margin so a lead object that moves laterally or a nearer object still falls inside).
ROI_ROAD = (200, 85, 600, 285)

# v2: no "output [] if none" clause (it made Qwen answer [] for visible cars, see QwenVLBackend note); v1 results kept in stale_prompt_v1/
COMPACT_PROMPT = ("Output only the bounding box of the closest car, truck, motorcycle, bicycle or person ahead as "
                  "[x1,y1,x2,y2] in pixels.")
COMPACT_PROMPT_REL = ("Output only the bounding box of the closest car, truck, motorcycle, bicycle or person ahead as "
                      "[x1,y1,x2,y2] with coordinates scaled to 0-1000.")
FULL_PROMPT_REL = ("Locate every car, truck, motorcycle, bicycle and person in the image, output bbox coordinates "
                   "in JSON format with coordinates scaled to 0-1000.")
DEV = os.environ.get("ABL_DEVICE", "cuda")
DEVMAP = DEV
MAX_TOK = {"decision": 4, "compact": 24, "full": 256,
           "sb_decision": 2, "sc_perception": 6, "sc_decision": 2, "sa_perception": 6}
# Output policy (constrained decoding): mode -> (kind, spec). Numeric modes: regex ^\d{1,3}(\.\d)?$, max 6 tokens.
NUM_REGEX = r"^\d{1,3}(\.\d)?$"
CONSTRAINT = {"sb_decision": ("choice", ["yes", "no"]),
              "sc_decision": ("choice", ["brake", "hold", "accelerate"]),
              "sc_perception": ("regex", NUM_REGEX), "sa_perception": ("regex", NUM_REGEX)}
SC_PERCEPTION_PROMPT = ("This is the forward-facing camera image of a car that is following a lead vehicle on the road ahead. "
                        "Estimate the distance in metres from the camera to the rear of the lead vehicle. "
                        "Answer with only the number of metres (at most one decimal), nothing else.")
SC_DECISION_PROMPT = ("This is the forward-facing camera image of a car that is following a lead vehicle on the road ahead. "
                      "Choose the longitudinal action for the following car: brake if the lead vehicle is close or "
                      "slowing down, hold if the gap is appropriate and the current speed should be kept, accelerate "
                      "if the gap to the lead vehicle is large. Answer with exactly one word: brake, hold or accelerate.")
SA_PERCEPTION_PROMPT = ("This is the forward-facing camera image of a car driving on a road. Estimate the distance in "
                        "metres from the camera to the nearest vehicle ahead on the road. "
                        "Answer with only the number of metres (at most one decimal), nothing else.")
MODE_PROMPT = {"sb_decision": DECISION_PROMPT, "decision": DECISION_PROMPT, "sc_perception": SC_PERCEPTION_PROMPT,
               "sc_decision": SC_DECISION_PROMPT, "sa_perception": SA_PERCEPTION_PROMPT}
NUMERIC = ("sc_perception", "sa_perception")
def local_vlm(model):
    """Local dir of a Qwen3.5 / Gemma 4 model name: qwen35_4b, gemma4_e2b."""
    fam, size = model.split("_")[:2]
    fam = strip_suffix(fam, "hf")
    if fam == "gemma3":   # gated google/gemma-3-4b-it, downloaded to the HF cache
        return glob.glob(os.path.join(os.environ["HF_HOME"], "hub", "models--google--gemma-3-4b-it", "snapshots", "*"))[0]
    return os.path.join(MODELS, fam, size.upper())

NO_THINK = {True: {"enable_thinking": False}, False: {}}


def parse_number(text):
    m = re.fullmatch(r"\s*(\d{1,3}(?:\.\d)?)\s*", text)
    return (float(m.group(1)), True) if m else (float("nan"), False)


def parse_choice(text, choices):
    t = text.strip().lower()
    for c in choices:
        if t == c:
            return c, True
    hit = [c for c in choices if t and c.startswith(t)]       # truncated by max_tokens (e.g. 'accel')
    return (hit[0], False) if len(hit) == 1 else (None, False)


class NotSupported(Exception):
    pass


@dataclass
class AblSpec:
    model: str
    fmt: str = "full"
    pixels: int = 480000
    roi: str = None
    quant: str = "bf16"

    def tag(self):
        return "%s|%s|px%d|%s|%s" % (self.model, self.fmt, self.pixels, self.roi or "none", self.quant)


def prep_image(frame, pixels, roi, mult=1):
    """Crop (ROI), resize to <= pixels (and to a multiple of `mult` per side). Returns (PIL image, ox, oy, sx, sy):
    full-frame x = ox + x_img * sx, y = oy + y_img * sy."""
    from PIL import Image
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = 0, 0, w, h
    if roi:
        rx0, ry0, rx1, ry1 = ROI_ROAD
        x0, y0, x1, y1 = rx0, ry0, min(rx1, w), min(ry1, h)
    cw, ch = x1 - x0, y1 - y0
    img = Image.fromarray(frame[y0:y1, x0:x1])
    scale = 2.0 if roi == "road2x" else 1.0
    tw, th = cw * scale, ch * scale
    if tw * th > pixels:
        f = (pixels / (tw * th)) ** 0.5
        tw, th = tw * f, th * f
    tw = max(mult, int(round(tw / mult)) * mult) if mult > 1 else int(round(tw))
    th = max(mult, int(round(th / mult)) * mult) if mult > 1 else int(round(th))
    if (tw, th) != (cw, ch):
        img = img.resize((tw, th), Image.BICUBIC)
    return img, x0, y0, cw / tw, ch / th


def _first_floats(text, n=4):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", text)[:n]]


def parse_compact(text):
    """First 4-number box in a compact reply ([x1,y1,x2,y2] possibly inside JSON / fences). [] -> no box."""
    t = text.strip()
    m = re.search(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", t)
    if m:
        return [[float(g) for g in m.groups()]], True
    m = re.search(r"(-?\d+(?:\.\d+)?)\D{1,6}(-?\d+(?:\.\d+)?)\D{1,6}(-?\d+(?:\.\d+)?)\D{1,6}(-?\d+(?:\.\d+)?)", t)
    if m:
        return [[float(g) for g in m.groups()]], True
    return [], bool(re.fullmatch(r"\W*(\[\s*\]|none|no)?\W*", t.lower()))


class AblationBackend(Backend):
    mode = "vlm"

    def __init__(self, spec):
        self.spec = spec
        self.name = spec.tag()
        self.parse_failures = 0
        self.last_raw = ""
        self.last_out_tokens = 0
        self.dev = "cuda"

    def meta(self):
        d = dict(self.spec.__dict__)
        d.update({"name": self.name, "roi_box": ROI_ROAD if self.spec.roi else None})
        return d

    # ------------------------------------------------------------ shared
    def _finish(self, frame, dets_img, geo, text, tim, t_post0):
        h, w = frame.shape[:2]
        ox, oy, sx, sy = geo
        out = []
        for d in dets_img:
            out.append({"cls": d["cls"], "conf": 1.0, "x1": ox + d["x1"] * sx, "y1": oy + d["y1"] * sy,
                        "x2": ox + d["x2"] * sx, "y2": oy + d["y2"] * sy})
        tim["postprocess_ms"] = (time.perf_counter() - t_post0) * 1000
        self.last_raw = text
        return out, tim

    def _decision(self, frame, text, tim):
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        yes = text.strip().lower().startswith("yes")
        dets = [{"cls": "car", "conf": 1.0, "x1": 0.0, "y1": 0.0, "x2": float(w), "y2": float(h)}] if yes else []
        tim["postprocess_ms"] = (time.perf_counter() - t0) * 1000
        self.last_raw = text
        return dets, tim

    def _constrained_result(self, frame, text, tim):
        """Output-policy modes: yes/no -> synthetic box; choice/number stored in timing (choice / value)."""
        fmt = self.spec.fmt
        if fmt in ("sb_decision", "decision"):
            dets, tim = self._decision(frame, text, tim)
            c, ok = parse_choice(text, ["yes", "no"])
            tim["choice"] = c
        elif fmt == "sc_decision":
            c, ok = parse_choice(text, CONSTRAINT[fmt][1])
            tim["choice"] = c
            dets = []
            tim["postprocess_ms"] = 0.0
            self.last_raw = text
        else:
            v, ok = parse_number(text)
            tim["value"] = v
            dets = []
            tim["postprocess_ms"] = 0.0
            self.last_raw = text
        if fmt != "decision" and (not ok) and fmt != "sc_decision":
            self.parse_failures += 1
            tim["parse_fail"] = 1
        if fmt == "sc_decision" and tim["choice"] is None:
            self.parse_failures += 1
            tim["parse_fail"] = 1
        return dets, tim

    def _norm_boxes(self, boxes, iw, ih, scale):
        """boxes in units where full range is `scale` (1000 or 1.0) -> image pixels"""
        return [{"cls": "car", "x1": b[0] / scale * iw, "y1": b[1] / scale * ih, "x2": b[2] / scale * iw,
                 "y2": b[3] / scale * ih} for b in boxes]


# ------------------------------------------------------------------ HF generate with TTFT hook
class _TimedGen:
    """model.generate with a stopping-criteria hook that stamps the time of the first generated token."""

    def __init__(self, torch):
        self.torch = torch

    def run(self, model, inputs, max_new_tokens, **kw):
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        stamp = {}

        class Hook(StoppingCriteria):
            def __call__(s, input_ids, scores, **k):
                if "t" not in stamp:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    stamp["t"] = time.perf_counter()
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([Hook()]), **kw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        return out, t0, stamp.get("t", t1), t1


def _hf_root():
    return os.environ.get("HF_HOME", "")


def _vllm_constraint(c):
    """SamplingParams kwargs for guided choice / regex decoding (vLLM 0.8.x: guided_decoding; 0.10+: structured_outputs)."""
    kind, spec = c
    try:
        from vllm.sampling_params import GuidedDecodingParams
        return {"guided_decoding": GuidedDecodingParams(**{"choice" if kind == "choice" else "regex": spec})}
    except Exception:
        pass
    from vllm.sampling_params import StructuredOutputsParams
    return {"structured_outputs": StructuredOutputsParams(**{"choice" if kind == "choice" else "regex": spec})}


def _hf_prefix_fn(tok, c, prompt_len_ref):
    """prefix_allowed_tokens_fn equivalent of guided choice / number regex for transformers models.
    choice: trie over the tokenised choices (+EOS when complete). number: only digit/'.' tokens (and EOS once a digit
    was emitted); the exact regex is verified at parse time (character-class approximation)."""
    kind, spec = c
    eos = tok.eos_token_id
    if kind == "choice":
        seqs = [tok.encode(x, add_special_tokens=False) for x in spec]

        def fn(b, ids):
            n = prompt_len_ref[0]
            gen = ids[n:].tolist()
            out = set()
            for sq in seqs:
                if sq[:len(gen)] == gen:
                    out.add(sq[len(gen)] if len(gen) < len(sq) else eos)
            return list(out) or [eos]
        return fn
    vocab = tok.get_vocab()
    okt = [i for t, i in vocab.items() if re.fullmatch(r"[0-9.]+", tok.convert_tokens_to_string([t]).strip() or "x")]

    pref = re.compile(r"^\d{1,3}(\.\d?)?$")
    full = re.compile(NUM_REGEX)
    strs = {i: tok.decode([i]).strip() for i in okt}

    def fn(b, ids):
        gen = ids[prompt_len_ref[0]:].tolist()
        txt = tok.decode(gen).strip() if gen else ""
        ok = [i for i in okt if pref.match(txt + strs[i])]
        if gen and full.match(txt):
            ok.append(eos)
        return ok or [eos]
    return fn


# ------------------------------------------------------------------ Qwen2.5-VL through vLLM
class QwenVLLM(AblationBackend):
    def __init__(self, spec):
        super().__init__(spec)
        self.q35 = spec.model.startswith(("qwen35", "gemma4", "gemma3"))
        self.size = spec.model.split("_")[1].upper() if self.q35 else "7B" if "7b" in spec.model else "3B"
        if spec.fmt not in MAX_TOK:
            raise NotSupported(spec.fmt)

    def load(self):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        awq = self.spec.quant == "awq"
        hf = local_vlm(self.spec.model) if self.q35 else "Qwen/Qwen2.5-VL-%s-Instruct%s" % (self.size, "-AWQ" if awq else "")
        gm = float(os.environ.get("CLASPR_QWEN_GPU_MEM", 0) or 0) or (0.30 if self.q35 else {"3B": 0.30, "7B": 0.55 if not awq else 0.35}[self.size])
        mp = max(self.spec.pixels, 480000)
        self.processor = AutoProcessor.from_pretrained(hf) if self.q35 else AutoProcessor.from_pretrained(hf, min_pixels=28 * 28 * 4, max_pixels=mp)
        kw = dict(model=hf, max_model_len=4096, gpu_memory_utilization=gm, limit_mm_per_prompt={"image": 1},
                  dtype="float16" if awq else "bfloat16", enforce_eager=os.environ.get("QWEN_EAGER", "1") == "1",
                  enable_prefix_caching=False, disable_log_stats=True, seed=0)
        if self.q35:
            kw["quantization"] = "fp8" if self.spec.quant == "fp8" else None
        else:
            kw["mm_processor_kwargs"] = {"min_pixels": 28 * 28 * 4, "max_pixels": mp}
        try:
            self.llm = LLM(mm_processor_cache_gb=0, **kw)
        except TypeError:
            self.llm = LLM(disable_mm_preprocessor_cache=True, **kw)
        kw = {}
        c = CONSTRAINT.get(self.spec.fmt)
        if c:
            kw = _vllm_constraint(c)
        self.sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOK[self.spec.fmt], **kw)
        self.prompt = MODE_PROMPT.get(self.spec.fmt) or {"compact": COMPACT_PROMPT, "full": GROUNDING_PROMPT}[self.spec.fmt]
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        self.text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **NO_THINK[self.q35 and not self.spec.model.startswith("gemma3")])
        return self

    def detect(self, frame):
        h, w = frame.shape[:2]
        tp = time.perf_counter()
        img, ox, oy, sx, sy = prep_image(frame, self.spec.pixels, self.spec.roi, mult=32 if self.q35 else 28)
        eng = self.llm.llm_engine
        self._rid = getattr(self, "_rid", 0) + 1
        rid = "r%d" % self._rid
        eng.add_request(rid, {"prompt": self.text, "multi_modal_data": {"image": img}}, self.sp)
        t1 = time.perf_counter()
        t_first, final = None, None
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.request_id != rid:
                    continue
                if t_first is None and len(o.outputs[0].token_ids) > 0:
                    t_first = time.perf_counter()
                if o.finished:
                    final = o
        t2 = time.perf_counter()
        t_first = t_first or t2
        text = final.outputs[0].text
        ntok = len(final.outputs[0].token_ids)
        self.last_out_tokens = ntok
        tim = {"preprocess_ms": (t1 - tp) * 1000, "model_ms": (t2 - t1) * 1000, "prefill_ms": (t_first - t1) * 1000,
               "decode_ms": (t2 - t_first) * 1000, "out_tokens": ntok, "prompt_tokens": len(final.prompt_token_ids),
               "img_wh": [img.size[0], img.size[1]]}
        t3 = time.perf_counter()
        if self.spec.fmt in MODE_PROMPT:
            return self._constrained_result(frame, text, tim)
        if self.spec.fmt == "full":
            dets, ok = parse_boxes(text)
        else:
            bx, ok = parse_compact(text)
            dets = [{"cls": "car", "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]} for b in bx[:1]]
        if not ok:
            self.parse_failures += 1
            tim["parse_fail"] = 1
        return self._finish(frame, dets, (ox, oy, sx, sy), text, tim, t3)


# ------------------------------------------------------------------ HF transformers VLMs
class HFVLM(AblationBackend):
    """Generic HF chat-template VLM (Qwen3-VL, SmolVLM, InternVL3-hf). Subclass hooks: _load_model, _coords."""
    HF = None
    MULT = 1
    COORD = "abs"   # abs | rel1000 | rel1
    SKIP_SPECIAL = True
    CHAT_KW = {}

    def load(self):
        import torch
        self.torch = torch
        self.tg = _TimedGen(torch)
        self._load()
        return self

    def _load(self):
        raise NotImplementedError

    def _prompt(self):
        f = self.spec.fmt
        rel = self.COORD == "rel1000"
        if f in MODE_PROMPT:
            return MODE_PROMPT[f]
        return {"compact": COMPACT_PROMPT_REL if rel else COMPACT_PROMPT,
                "full": FULL_PROMPT_REL if rel else GROUNDING_PROMPT}[f]

    def _inputs(self, img, text):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        chat = self.processor.apply_chat_template(msgs, add_generation_prompt=True, **self.CHAT_KW)
        return self.processor(text=chat, images=[img], return_tensors="pt")

    def detect(self, frame):
        torch = self.torch
        tp = time.perf_counter()
        img, ox, oy, sx, sy = prep_image(frame, self.spec.pixels, self.spec.roi, mult=self.MULT)
        inp = self._inputs(img, self._prompt()).to(self.model.device)
        for k, v in list(inp.items()):
            if torch.is_floating_point(v):
                inp[k] = v.to(self.model.dtype)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        n_in = inp["input_ids"].shape[1]
        gkw = {}
        c = CONSTRAINT.get(self.spec.fmt)
        if c:
            gkw["prefix_allowed_tokens_fn"] = _hf_prefix_fn(self.processor.tokenizer, c, [n_in])
        out, t0, tf, t1 = self.tg.run(self.model, inp, MAX_TOK[self.spec.fmt], **gkw)
        gen = out[0, n_in:]
        text = self.processor.tokenizer.decode(gen, skip_special_tokens=self.SKIP_SPECIAL)
        text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        tim = {"preprocess_ms": (t0 - tp) * 1000, "model_ms": (t1 - t0) * 1000, "prefill_ms": (tf - t0) * 1000,
               "decode_ms": (t1 - tf) * 1000, "out_tokens": int(gen.shape[0]), "prompt_tokens": int(n_in),
               "img_wh": [img.size[0], img.size[1]]}
        self.last_out_tokens = int(gen.shape[0])
        t3 = time.perf_counter()
        if self.spec.fmt in MODE_PROMPT:
            return self._constrained_result(frame, text, tim)
        dets, ok = self._parse(text, img.size)
        if not ok:
            self.parse_failures += 1
            tim["parse_fail"] = 1
        return self._finish(frame, dets, (ox, oy, sx, sy), text, tim, t3)

    def _parse(self, text, wh):
        iw, ih = wh
        if self.spec.fmt == "full":
            dets, ok = parse_boxes(text)
            if not dets and ok is False or not dets:
                bx, ok2 = parse_compact(text)
                dets = [{"cls": "car", "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]} for b in bx]
                ok = ok or ok2
        else:
            bx, ok = parse_compact(text)
            dets = [{"cls": "car", "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]} for b in bx[:1]]
        if self.COORD != "abs":
            sc = 1000.0 if self.COORD == "rel1000" else 1.0
            for d in dets:
                for k, m in (("x1", iw), ("x2", iw), ("y1", ih), ("y2", ih)):
                    d[k] = d[k] / sc * m
        else:
            dets = self._abs_fix(dets, iw, ih)
        return dets, ok

    def _abs_fix(self, dets, iw, ih):
        return dets


class Qwen3VL(HFVLM):
    MULT = 32
    COORD = "rel1000"

    def _load(self):
        from transformers import AutoProcessor
        try:
            from transformers import Qwen3VLForConditionalGeneration as M
        except Exception as e:
            raise NotSupported("Qwen3-VL not in this transformers: %s" % e)
        mp = max(self.spec.pixels, 480000)
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", min_pixels=32 * 32 * 4, max_pixels=mp)
        self.model = M.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", dtype=self.torch.bfloat16).eval().to(DEV)


class Gemma4HF(HFVLM):
    """Gemma 4 E2B through HF transformers (>=5), thinking off. vLLM supports Gemma 4 upstream, but our vLLM 0.19.1 build fails on its per-layer head_dim; this path is only for that rung."""
    MULT = 32
    COORD = "rel1000"
    CHAT_KW = NO_THINK[True]

    def _load(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        hf = local_vlm(self.spec.model)
        self.processor = AutoProcessor.from_pretrained(hf)
        self.model = AutoModelForImageTextToText.from_pretrained(hf, dtype=self.torch.bfloat16).eval().to(DEV)


class SmolVLM(HFVLM):
    """SmolVLM / SmolVLM2 (Idefics3). Coordinates are not a trained output format: heuristic scaling (see _abs_fix)."""
    HF = {"smolvlm_256m": "HuggingFaceTB/SmolVLM-256M-Instruct", "smolvlm_500m": "HuggingFaceTB/SmolVLM-500M-Instruct",
          "smolvlm2_256m": "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
          "smolvlm2_500m": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"}

    def _load(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        hf = self.HF[self.spec.model]
        self.processor = AutoProcessor.from_pretrained(hf)
        self.model = AutoModelForImageTextToText.from_pretrained(hf, dtype=self.torch.bfloat16).eval().to(DEV)

    def _abs_fix(self, dets, iw, ih):
        # unknown convention: if every value <= 1.5 treat as normalised 0-1; if <= 1000 and some > image side treat as 0-1000
        for d in dets:
            v = [d["x1"], d["y1"], d["x2"], d["y2"]]
            if max(v) <= 1.5:
                d.update(x1=v[0] * iw, y1=v[1] * ih, x2=v[2] * iw, y2=v[3] * ih)
            elif max(v[0], v[2]) > iw * 1.05 or max(v[1], v[3]) > ih * 1.05:
                d.update(x1=v[0] / 1000 * iw, y1=v[1] / 1000 * ih, x2=v[2] / 1000 * iw, y2=v[3] / 1000 * ih)
        return dets


class InternVL(HFVLM):
    """InternVL3-1B-hf (native transformers) or InternVL2-1B (remote code). Grounding output <ref>..</ref><box>[[x1,y1,x2,y2]]</box>, 0-1000."""
    COORD = "rel1000"
    SKIP_SPECIAL = False    # keep <ref>/<box> tags

    def _load(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        hf = "OpenGVLab/InternVL3-1B-hf"
        self.processor = AutoProcessor.from_pretrained(hf)
        self.model = AutoModelForImageTextToText.from_pretrained(hf, dtype=self.torch.bfloat16).eval().to(DEV)

    def _prompt(self):
        if self.spec.fmt in MODE_PROMPT:
            return MODE_PROMPT[self.spec.fmt]
        return {"decision": DECISION_PROMPT,
                "compact": "Please provide the bounding box coordinate of the region this sentence describes: <ref>the closest car or person ahead</ref>",
                "full": "Please detect and locate every car, truck, motorcycle, bicycle and person in the image."}[self.spec.fmt]

    def _parse(self, text, wh):
        iw, ih = wh
        dets = []
        for m in re.finditer(r"<ref>(.*?)</ref>\s*<box>\s*\[\[?\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)", text):
            lab = m.group(1).lower()
            c = next((k for k in SB_CLASSES if k in lab), "car")
            v = [float(m.group(i)) for i in range(2, 6)]
            dets.append({"cls": c, "x1": v[0] / 1000 * iw, "y1": v[1] / 1000 * ih, "x2": v[2] / 1000 * iw, "y2": v[3] / 1000 * ih})
        if not dets:
            bx, ok = parse_compact(text) if "[" in text else ([], "[]" in text or not text.strip())
            dets = [{"cls": "car", "x1": b[0] / 1000 * iw, "y1": b[1] / 1000 * ih, "x2": b[2] / 1000 * iw,
                     "y2": b[3] / 1000 * ih} for b in bx]
            return (dets[:1] if self.spec.fmt == "compact" else dets), (ok or bool(dets))
        return (dets[:1] if self.spec.fmt == "compact" else dets), True


# ------------------------------------------------------------------ Florence-2 (native transformers port)
class Florence2(AblationBackend):
    """florence-community/Florence-2-{base,large} (transformers port of microsoft/Florence-2-*, same weights family).
    full = <OD> (<=256 tokens); compact = <CAPTION_TO_PHRASE_GROUNDING> 'car' (<=24 tokens, first box). No decision format."""

    def __init__(self, spec):
        super().__init__(spec)
        if spec.fmt in MODE_PROMPT:
            raise NotSupported("Florence-2 has no free-text answer head (N/A for choice/number modes)")

    def load(self):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.torch = torch
        self.tg = _TimedGen(torch)
        hf = "florence-community/Florence-2-%s" % self.spec.model.split("_")[1]
        self.processor = AutoProcessor.from_pretrained(hf)
        self.model = Florence2ForConditionalGeneration.from_pretrained(hf, dtype=torch.float16).eval().to(DEV)
        return self

    def detect(self, frame):
        tp = time.perf_counter()
        img, ox, oy, sx, sy = prep_image(frame, self.spec.pixels, self.spec.roi, mult=1)
        if self.spec.fmt == "full":
            task, text_in = "<OD>", "<OD>"
        else:
            task, text_in = "<CAPTION_TO_PHRASE_GROUNDING>", "<CAPTION_TO_PHRASE_GROUNDING>car"
        inp = self.processor(text=text_in, images=img, return_tensors="pt").to(self.model.device)
        inp["pixel_values"] = inp["pixel_values"].to(self.model.dtype)
        out, t0, tf, t1 = self.tg.run(self.model, inp, MAX_TOK[self.spec.fmt], num_beams=1)
        n_in = inp["input_ids"].shape[1]
        gen = out[0]
        text = self.processor.batch_decode(out, skip_special_tokens=False)[0]
        ntok = int(gen.shape[0])
        t3 = time.perf_counter()
        tim = {"preprocess_ms": (t0 - tp) * 1000, "model_ms": (t1 - t0) * 1000, "prefill_ms": (tf - t0) * 1000,
               "decode_ms": (t1 - tf) * 1000, "out_tokens": ntok, "prompt_tokens": int(n_in),
               "img_wh": [img.size[0], img.size[1]]}
        self.last_out_tokens = ntok
        dets = []
        try:
            r = self.processor.post_process_generation(text, task=task, image_size=img.size)
            r = r.get(task, r)
            for b, l in zip(r["bboxes"], r.get("labels", ["car"] * len(r["bboxes"]))):
                l = str(l).lower().replace("</s>", "").strip()
                c = next((k for k in SB_CLASSES if k in l), None)
                if self.spec.fmt == "compact":
                    c = c or "car"
                if c is None and any(k in l for k in ("vehicle", "van", "bus", "suv", "taxi")):
                    c = "car"
                if c is None and any(k in l for k in ("man", "woman", "pedestrian", "boy", "girl", "people", "child")):
                    c = "person"
                dets.append({"cls": c or l, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]})
            if self.spec.fmt == "compact":
                dets = dets[:1]
        except Exception:
            self.parse_failures += 1
            tim["parse_fail"] = 1
        return self._finish(frame, dets, (ox, oy, sx, sy), text, tim, t3)


# ------------------------------------------------------------------ Moondream2 (remote code detect())
class Moondream2(AblationBackend):
    def __init__(self, spec):
        super().__init__(spec)
        if spec.fmt in MODE_PROMPT:
            raise NotSupported("choice/number modes not implemented for detect()-only use (N/A)")

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained("vikhyatk/moondream2", trust_remote_code=True,
                                                          dtype=torch.bfloat16).eval().to(DEV)
        return self

    def detect(self, frame):
        torch = self.torch
        tp = time.perf_counter()
        img, ox, oy, sx, sy = prep_image(frame, self.spec.pixels, self.spec.roi, mult=1)
        iw, ih = img.size
        objs = ["car"] if self.spec.fmt == "compact" else ["car", "person"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        dets = []
        for o in objs:
            r = self.model.detect(img, o)
            for b in r["objects"][:1 if self.spec.fmt == "compact" else 50]:
                dets.append({"cls": o, "x1": b["x_min"] * iw, "y1": b["y_min"] * ih, "x2": b["x_max"] * iw, "y2": b["y_max"] * ih})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        tim = {"preprocess_ms": (t0 - tp) * 1000, "model_ms": (t1 - t0) * 1000, "out_tokens": float("nan"),
               "img_wh": [iw, ih]}
        return self._finish(frame, dets, (ox, oy, sx, sy), "", tim, time.perf_counter())


def make_ablation_backend(model, fmt="full", pixels=480000, roi=None, quant="bf16"):
    spec = AblSpec(model, fmt, int(pixels), None if roi in (None, "none", "") else roi, quant)
    if fmt not in MAX_TOK:
        raise NotSupported("format " + fmt)
    if model.startswith("qwen25vl"):
        return QwenVLLM(spec)
    if model.startswith("gemma4hf"):
        return Gemma4HF(spec)
    if model.startswith(("qwen35", "gemma4", "gemma3")):
        return QwenVLLM(spec)
    if quant != "bf16":
        raise NotSupported("quant only for Qwen")
    if model == "qwen3vl_2b":
        return Qwen3VL(spec)
    if model.startswith("smolvlm"):
        return SmolVLM(spec)
    if model.startswith("florence2"):
        return Florence2(spec)
    if model == "internvl":
        return InternVL(spec)
    if model == "moondream2":
        return Moondream2(spec)
    raise NotSupported(model)
