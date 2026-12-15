"""Third variant patch: speed variants of the action-only path. Idempotent. Switches:
  SL_MERGE=1          merge LoRA adapters into the base weights after loading (peft merge_and_unload)
  SL_COMPILE=vit|llm|both   torch.compile the vision tower and/or the LLM body (SL_COMPILE_MODE=default|reduce-overhead|max-autotune-no-cudagraphs)
  SL_WARMUP=n         run the model n times on the first frame before the route starts (compile / cudnn warm-up)
  SL_DUMP=<dir>       save the model input and outputs of steps 60, 120, 180 for the numerical check
"""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_X" in s:
    sys.exit(0)
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:50]
    s = s.replace(old, new)
rep("        if os.environ.get('SL_COT') == '0':\n            self.config.use_cot = False\n",
    "        if os.environ.get('SL_COT') == '0':\n            self.config.use_cot = False\n"
    "        self._speed_variants()\n")
rep("    def run_step(self, input_data, timestamp, sensors=None):\n        if os.environ.get('SL_ASYNC')",
    '''    def _speed_variants(self):
        if os.environ.get('SL_MERGE') == '1':
            lm = self.model.language_model
            lm.model = lm.model.merge_and_unload()
            print('CLASPR merged LoRA', type(lm.model).__name__, flush=True)
        c = os.environ.get('SL_COMPILE', '')
        mode = os.environ.get('SL_COMPILE_MODE', 'default')
        if c in ('vit', 'both'):
            enc = self.model.vision_model.image_encoder.model
            enc.vision_model = torch.compile(enc.vision_model, mode=mode)
        if c in ('llm', 'both'):
            lm = self.model.language_model
            lm.model = torch.compile(lm.model, mode=mode, dynamic=True)
        if c:
            print('CLASPR compiled', c, mode, flush=True)

    def _warmup(self):
        n = int(os.environ.get('SL_WARMUP', '0'))
        if n:
            t = time.perf_counter()
            with torch.no_grad():
                mi = DrivingInput(**self.DrivingInput)
                for _ in range(n):
                    self.model(mi)
            torch.cuda.synchronize()
            print('CLASPR warmup %d calls %.1f s' % (n, time.perf_counter() - t), flush=True)

    def run_step(self, input_data, timestamp, sensors=None):
        if os.environ.get('SL_ASYNC')''')
rep("            tick_data = self.tick(input_data)\n            return control\n",
    "            tick_data = self.tick(input_data)\n            self._warmup()\n            return control\n")
rep("        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None\n",
    "        if os.environ.get('SL_DUMP') and self.step in (60, 120, 180):\n"
    "            os.makedirs(os.environ['SL_DUMP'], exist_ok=True)\n"
    "            torch.save({'speed_wps': pred_speed_wps.float().cpu(), 'route': pred_route.float().cpu(), 'input': {k: v for k, v in self.DrivingInput.items()}},\n"
    "                       os.path.join(os.environ['SL_DUMP'], 'step%d.pt' % self.step))\n"
    "        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None\n")
p.write_text("# CLASPR_X\n" + s)
