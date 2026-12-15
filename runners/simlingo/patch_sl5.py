"""Numerical check hook: SL_CHECK=<dumpdir> compares this variant's outputs with outputs saved from the baseline model
(SL_DUMP) on the same saved inputs (steps 60/120/180), printing CLASPR_CHECK lines. Idempotent."""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_Z" in s:
    sys.exit(0)
old = "        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None\n"
assert s.count(old) == 1
new = '''        if os.environ.get('SL_CHECK') and self.step == 60:
            import glob
            for f in sorted(glob.glob(os.path.join(os.environ['SL_CHECK'], 'step*.pt'))):
                d = torch.load(f, map_location=self.device)
                inp = DrivingInput(**d['input'])
                for _ in range(2):
                    sw, rt, _l = self.model(inp)
                torch.cuda.synchronize(); t = time.perf_counter()
                sw, rt, _l = self.model(inp)
                torch.cuda.synchronize(); dt = (time.perf_counter() - t) * 1e3
                print('CLASPR_CHECK %s speed_wps max_abs_diff %.5f (ref range %.2f) route max_abs_diff %.5f (ref range %.2f) call_ms %.1f' % (
                    os.path.basename(f), (sw.float().cpu() - d['speed_wps'].cpu()).abs().max(), d['speed_wps'].cpu().abs().max(),
                    (rt.float().cpu() - d['route'].cpu()).abs().max(), d['route'].cpu().abs().max(), dt), flush=True)
''' + old
s = s.replace(old, new)
p.write_text("# CLASPR_Z\n" + s)
