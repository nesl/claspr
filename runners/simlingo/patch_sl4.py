"""Instrumentation: per-plan CPU time of the model call (CLASPR_CPU) and per-tick CPU time of the main thread (CLASPR_MAIN). Idempotent."""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_Y" in s:
    sys.exit(0)
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:50]
    s = s.replace(old, new)
rep("        torch.cuda.synchronize(); _t2 = time.perf_counter()\n", "        torch.cuda.synchronize(); _t2 = time.perf_counter(); _c2 = time.thread_time()\n")
rep("        torch.cuda.synchronize(); _t3 = time.perf_counter()\n        _st =", "        torch.cuda.synchronize(); _t3 = time.perf_counter(); _c3 = time.thread_time()\n        print('CLASPR_CPU step=%d cpu_ms=%.1f wall_ms=%.1f' % (self.step, (_c3-_c2)*1e3, (_t3-_t2)*1e3), flush=True)\n        _st =")
rep("        a['cap'][s] = time.perf_counter()\n", "        a['cap'][s] = time.perf_counter()\n        _mc = time.thread_time()\n        if 'mc' in a:\n            print('CLASPR_MAIN step=%d cpu_ms=%.1f wall_ms=%.1f' % (s, (_mc-a['mc'])*1e3, (a['cap'][s]-a['cap'][s-1])*1e3), flush=True)\n        a['mc'] = _mc\n")
p.write_text("# CLASPR_Y\n" + s)
