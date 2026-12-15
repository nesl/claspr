"""SimLingo action-only model-call benchmark on saved real inputs (post-preprocessing DrivingInput dumps).
Same model, weights, prompt and variants as runners/simlingo (action-only: use_cot False; baseline eager LoRA vs merged+sdpa).
  python simlingo_bench.py --sl-dir DIR --ckpt pytorch_model.pt --dumps step60.pt step120.pt step180.pt --variant base|merge_sdpa --out out.json
The preprocessing (crop, JPEG, tiling) is NOT part of the dump and not measured here."""
import argparse, json, os, sys, time, types
ap = argparse.ArgumentParser()
ap.add_argument("--sl-dir", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--hydra-cfg", required=True); ap.add_argument("--dumps", nargs="+", required=True)
ap.add_argument("--variant", default="base"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.chdir(a.sl_dir); sys.path.insert(0, a.sl_dir)
os.environ["SL_COT"] = "0"; os.environ["SL_LANG"] = "0"   # action-only: no text decode (patched local clone honours SL_LANG)
import numpy as np, torch, hydra
from omegaconf import OmegaConf
from transformers import AutoProcessor
from simlingo_training.utils.custom_types import DrivingInput

cfg = OmegaConf.load(a.hydra_cfg)
cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
processor = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
tok = processor.tokenizer if "tokenizer" in processor.__dict__ else processor
tok.add_special_tokens({"additional_special_tokens": ["<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>", "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>"]})
tok.padding_side = "left"
dev = torch.device("cuda")
t0 = time.time()
dd = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
model = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module, processor=processor,
                                cache_dir="pretrained/" + cfg.model.vision_model.variant.split("/")[1], _recursive_=False).to(dev)
torch.set_default_dtype(dd)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False))
load_s = time.time() - t0
model.eval()
if a.variant == "merge_sdpa":
    import torch.nn.functional as F
    from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention
    lm = model.language_model; lm.model = lm.model.merge_and_unload()
    def _sdpa_attn(self_, x):
        B, N, C = x.shape
        qkv = self_.qkv(x).reshape(B, N, 3, self_.num_heads, C // self_.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self_.qk_normalization:
            B_, H_, N_, D_ = q.shape
            q = self_.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
            k = self_.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, scale=self_.scale)
        return self_.proj(o.transpose(1, 2).reshape(B, N, C))
    for mod in model.vision_model.image_encoder.model.vision_model.modules():
        if type(mod).__name__ == "InternAttention":
            mod._naive_attn = types.MethodType(_sdpa_attn, mod)
    base = lm.model.get_base_model() if hasattr(lm.model, "get_base_model") else lm.model
    for mod in base.modules():
        if type(mod).__name__ == "Qwen2Attention":
            mod.__class__ = Qwen2SdpaAttention
    base.config._attn_implementation = "sdpa"
inputs = []
for p in a.dumps:
    d = torch.load(p, map_location=dev, weights_only=False)
    inputs.append(DrivingInput(**d["input"]))
torch.cuda.reset_peak_memory_stats()
tot, emb, hd = [], [], []
out = None
with torch.no_grad():
    for i in range(a.warmup + a.n):
        mi = inputs[i % len(inputs)]
        torch.cuda.synchronize(); t = time.perf_counter()
        out = model(mi)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) * 1e3
        if i >= a.warmup:
            tot.append(dt); st = getattr(model, "stage", {}); emb.append(st.get("embed_ms", float("nan"))); hd.append(st.get("head_ms", float("nan")))
pc = lambda x, q: float(np.percentile(x, q))
res = {"variant": a.variant, "n": len(tot), "load_s": load_s, "total_p50_ms": pc(tot, 50), "total_p95_ms": pc(tot, 95), "total_p99_ms": pc(tot, 99),
       "embed_p50_ms": pc(emb, 50), "head_p50_ms": pc(hd, 50), "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2**20,
       "torch": torch.__version__, "samples_ms": tot}
json.dump(res, open(a.out, "w"))
print(json.dumps({k: v for k, v in res.items() if k != "samples_ms"}))
