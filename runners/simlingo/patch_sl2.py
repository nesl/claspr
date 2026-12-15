"""Second variant patch (hooks for the async-slowdown study and the compile variants). Idempotent.
SL_BENCH=<step>: run bench_hook.run at that step (sync mode) then exit.
SL_THREADS=n, SL_SWITCH=sec, SL_AFF_WORKER=a-b, SL_AFF_MAIN=a-b: async-run knobs applied in the worker/main thread."""
import sys, pathlib
R = pathlib.Path(sys.argv[1])
p = R / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_W" in s:
    sys.exit(0)
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:50]
    s = s.replace(old, new)
rep("        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None\n",
    "        if os.environ.get('SL_BENCH') and self.step == int(os.environ['SL_BENCH']) and os.environ.get('SL_ASYNC') != '1':\n"
    "            import bench_hook; bench_hook.run(self, model_input)\n"
    "        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None\n")
rep("        try:\n            self.step = s - 1\n",
    "        try:\n            self._apply_knobs('SL_AFF_WORKER')\n            self.step = s - 1\n")
rep("    def _plan_worker(self,",
    "    def _apply_knobs(self, aff_var):\n"
    "        if getattr(self, '_knobs_' + aff_var, False):\n            return\n"
    "        setattr(self, '_knobs_' + aff_var, True)\n"
    "        if os.environ.get('SL_THREADS'): torch.set_num_threads(int(os.environ['SL_THREADS']))\n"
    "        if os.environ.get('SL_SWITCH'): sys.setswitchinterval(float(os.environ['SL_SWITCH']))\n"
    "        v = os.environ.get(aff_var)\n"
    "        if v:\n            a, b = v.split('-'); os.sched_setaffinity(0, set(range(int(a), int(b) + 1)))\n\n"
    "    def _plan_worker(self,")
rep("        a = self._as\n        a['s'] += 1\n", "        a = self._as\n        self._apply_knobs('SL_AFF_MAIN')\n        a['s'] += 1\n")
p.write_text("# CLASPR_W\n" + s)
