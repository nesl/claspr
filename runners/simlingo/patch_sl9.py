"""SL_COMPILE=vit+layers: compile the vision tower and each Qwen2 decoder layer separately (the sdpa mask logic of the
transformers version used here cannot be traced by dynamo as a whole model). Idempotent."""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_L9" in s:
    sys.exit(0)
old = "        if c:\n            print('CLASPR compiled', c, mode, flush=True)\n"
assert s.count(old) == 1
new = '''        if c in ('vit+layers', 'layers'):
            if c == 'vit+layers':
                enc = self.model.vision_model.image_encoder.model
                enc.vision_model = torch.compile(enc.vision_model, mode=mode)
            lm = self.model.language_model.model
            base = lm.get_base_model() if hasattr(lm, 'get_base_model') else lm
            layers = base.model.layers if hasattr(base, 'model') else base.layers
            for i in range(len(layers)):
                layers[i] = torch.compile(layers[i], mode=mode, dynamic=True)
''' + old
s = s.replace(old, new)
p.write_text("# CLASPR_L9\n" + s)
