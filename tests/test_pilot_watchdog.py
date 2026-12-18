import json
import os
import time

from pilots import run as R


def spec(tmp_path, seed, max_wall=300.0):
    d = R.run_dir(str(tmp_path), "tests.pilot_support", "fake:GO", "stop", seed)
    return {"id": "tests.pilot_support", "arm": "fake:GO", "variant": "stop", "seed": seed, "directory": d, "host": "h", "port": 0,
            "arm_host": "", "arm_port": 0, "pace": "fast", "save_frames": False, "argv": ["x"], "world": "sync", "max_wall": max_wall}


def test_a_hung_run_is_killed_and_the_chain_moves_on(tmp_path, monkeypatch):
    monkeypatch.setenv("PILOT_CONNECT", "tests.pilot_support:connect")
    monkeypatch.setattr(R, "PROGRESS_EVERY", 20)
    monkeypatch.setenv("PILOT_HANG", "1")
    t0 = time.monotonic()
    hung = spec(tmp_path, 1)
    assert R.supervise(hung, 4.0) == "timeout_wall"
    assert time.monotonic() - t0 < 30
    out = json.load(open(os.path.join(hung["directory"], "outcome.json")))
    assert out["outcome"] == "timeout_wall" and out["last_tick"] == 40 and out["wall_limit_s"] == 4.0
    monkeypatch.setenv("PILOT_HANG", "0")
    ok = spec(tmp_path, 2)
    assert R.supervise(ok, 60.0) == "ok"
    assert json.load(open(os.path.join(ok["directory"], "outcome.json")))["outcome"] != "timeout_wall"


def test_main_runs_each_seed_in_its_own_process_and_survives_a_hang(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PILOT_CONNECT", "tests.pilot_support:connect")
    monkeypatch.setenv("PILOT_HANG", "1")
    monkeypatch.setattr(R, "HARD_GRACE_S", 0.0)
    monkeypatch.setattr(R, "PROGRESS_EVERY", 20)
    from tests import fake_carla as fc
    fc.install(monkeypatch)
    code = R.main(["--id", "tests.pilot_support", "--arm", "fake:GO", "--variant", "stop", "--seeds", "1-2", "--out", str(tmp_path),
                   "--world", "sync", "--pace", "fast", "--max-wall", "4", "--hard-grace", "0"])
    assert code == 0
    for seed in (1, 2):
        d = R.run_dir(str(tmp_path), "tests.pilot_support", "fake:GO", "stop", seed)
        assert json.load(open(os.path.join(d, "outcome.json")))["outcome"] == "timeout_wall"


def test_c2_gets_a_longer_default_max_wall():
    assert R.max_wall_for("c2") == 900.0 and R.max_wall_for("b3") == 300.0
    assert R.max_wall_for("c2", 120.0) == 120.0
