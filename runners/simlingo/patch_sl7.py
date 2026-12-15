"""SL_WORKER=persistent: one long-lived planning thread fed through a queue instead of a new thread per plan. Idempotent."""
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "team_code/agent_simlingo.py"
s = p.read_text()
if "CLASPR_P7" in s:
    sys.exit(0)
old = "            threading.Thread(target=self._plan_worker, args=(dict(input_data), timestamp, s), daemon=True).start()\n"
assert s.count(old) == 1
new = '''            if os.environ.get('SL_WORKER') == 'persistent':
                if not hasattr(self, '_pq'):
                    import queue
                    self._pq = queue.Queue()
                    def _loop():
                        while True:
                            args = self._pq.get()
                            self._plan_worker(*args)
                    threading.Thread(target=_loop, daemon=True).start()
                self._pq.put((dict(input_data), timestamp, s))
            else:
                threading.Thread(target=self._plan_worker, args=(dict(input_data), timestamp, s), daemon=True).start()
'''
s = s.replace(old, new)
p.write_text("# CLASPR_P7\n" + s)
