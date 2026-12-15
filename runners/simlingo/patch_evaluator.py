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


