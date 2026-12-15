"""Patch the Bench2Drive evaluator (in the cloned SimLingo repo) so it attaches to an
already running CARLA server instead of spawning its own. Idempotent.
Usage: python patch_evaluator.py <simlingo_repo_dir>"""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"
t = p.read_text()
if "CLASPR_EXTERNAL_CARLA" not in t:
  old = t[t.index("        self.carla_path = os.environ[\"CARLA_ROOT\"]"):t.index("        time.sleep(60)\n") + len("        time.sleep(60)\n")]
  new = ("        if not os.environ.get('CLASPR_EXTERNAL_CARLA'):\n" +
         "".join("    " + l + "\n" for l in old.rstrip("\n").split("\n")))
  t = t.replace(old, new)
  t = t.replace("        if crashed:\n            cmd2", "        if crashed and not os.environ.get('CLASPR_EXTERNAL_CARLA'):\n            cmd2")
  p.write_text(t)


# Instrument the agent: per-step wall time of tick (preprocess) and model forward (CUDA-synced).
a = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = a.read_text()
if "CLASPR_TIMING" not in s:
    s = s.replace("        tick_data = self.tick(input_data)\n\n        # initialize DrivingInput",
                  "        _t0 = time.perf_counter()\n        tick_data = self.tick(input_data)\n        _t1 = time.perf_counter()\n\n        # initialize DrivingInput")
    s = s.replace("        pred_speed_wps, pred_route, language = self.model(model_input)\n",
                  "        torch.cuda.synchronize(); _t2 = time.perf_counter()\n"
                  "        pred_speed_wps, pred_route, language = self.model(model_input)\n"
                  "        torch.cuda.synchronize(); _t3 = time.perf_counter()\n"
                  "        print(f'CLASPR_TIMING step={self.step} tick_ms={(_t1-_t0)*1e3:.1f} prep_ms={(_t2-_t1)*1e3:.1f} model_ms={(_t3-_t2)*1e3:.1f} gpu_mem_mb={torch.cuda.max_memory_allocated()/2**20:.0f} speed={float(tick_data[\"speed\"]):.2f}', flush=True)\n", 1)
    a.write_text(s)
