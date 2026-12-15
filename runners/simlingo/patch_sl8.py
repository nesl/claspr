"""SL_SDPA=1: use torch scaled_dot_product_attention in the InternViT blocks (naive matmul-softmax in the remote code
when flash-attn is absent) and switch the Qwen2 layers from the eager to the sdpa attention class. Idempotent."""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_S8" in s:
    sys.exit(0)
old = "        c = os.environ.get('SL_COMPILE', '')\n"
assert s.count(old) == 1
new = '''        if os.environ.get('SL_SDPA') == '1':
            import types, torch.nn.functional as F
            from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention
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
            nv = 0
            for mod in self.model.vision_model.image_encoder.model.vision_model.modules():
                if type(mod).__name__ == 'InternAttention':
                    mod._naive_attn = types.MethodType(_sdpa_attn, mod); nv += 1
            lm = self.model.language_model.model
            base = lm.get_base_model() if hasattr(lm, 'get_base_model') else lm
            nl = 0
            for mod in base.modules():
                if type(mod).__name__ == 'Qwen2Attention':
                    mod.__class__ = Qwen2SdpaAttention; nl += 1
            base.config._attn_implementation = 'sdpa'
            print('CLASPR sdpa: vit attn', nv, 'llm attn', nl, flush=True)
''' + old
s = s.replace(old, new)
p.write_text("# CLASPR_S8\n" + s)
