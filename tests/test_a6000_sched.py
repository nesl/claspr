import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from runners import a6000_sched as s

def test_higher_alive_matches_driver_not_exec_one():
    cl = [(1, "python -m runners.sd.run_sweep --live"), (2, "python -m analysis.run_screen --exec-one {\"x\":\"--matrix qwen7b\"}"),
          (3, "python -u -m analysis.run_screen --matrix qwen7b --reps 5")]
    assert s.higher_alive(2, cl) == 1
    assert s.higher_alive(1, cl) is None
    assert s.higher_alive(4, cl) == 1
    assert s.higher_alive(3, [cl[1], cl[2]]) is None   # exec-one wrapper ignored, qwen is prio 3 itself

def test_runs_command(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "higher_alive", lambda prio, cmdlines=None: None)
    monkeypatch.setattr(s, "LOCK", str(tmp_path / "l")); monkeypatch.setattr(s, "QDIR", str(tmp_path / "q"))
    monkeypatch.setattr(sys, "argv", ["x", "--prio", "9", "--poll", "0.05", "--", "true"])
    try:
        s.main()
    except SystemExit as e:
        assert e.code == 0
