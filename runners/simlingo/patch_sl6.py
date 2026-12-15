"""Per-thread CPU accounting for the async study: every 100 ticks print CPU ms/s of each thread (CLASPR_THREADS). Idempotent."""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_T6" in s:
    sys.exit(0)
old = "        a['mc'] = _mc\n"
assert s.count(old) == 1
new = old + '''        if s % 100 == 0:
            import glob
            cur = {}
            for f in glob.glob('/proc/self/task/*/stat'):
                try:
                    t = open(f).read(); nm = t[t.index('(') + 1:t.rindex(')')]; fl = t[t.rindex(')') + 2:].split()
                    cur[f] = (nm, (int(fl[11]) + int(fl[12])) * 10.0)
                except Exception:
                    pass
            prev, tprev = a.get('thr', ({}, a['cap'][s]))
            dt = a['cap'][s] - tprev
            rows = sorted(((v[1] - prev.get(k, (0, 0))[1]) / dt, v[0], k.split('/')[4]) for k, v in cur.items() if k in prev)
            print('CLASPR_THREADS step=%d busiest(ms cpu per s): %s' % (s, ', '.join('%s/%s=%.0f' % (n, tid, x) for x, n, tid in rows[-8:][::-1])), flush=True)
            a['thr'] = (cur, a['cap'][s])
'''
s = s.replace(old, new)
p.write_text("# CLASPR_T6\n" + s)
