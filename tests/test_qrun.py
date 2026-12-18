"""tools/qrun.py with a fake GPU source and a fake clock; jobs are real (tiny) shell scripts."""
import importlib.util
import os
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("qrun", Path(__file__).resolve().parents[1] / "tools" / "qrun.py")
qrun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qrun)


class FakeGpus:
    def __init__(self):
        self.utils = {"gpu0": 0, "gpu1": 0}
        self.foreign_on = set()
        self.jetson = False

    def util(self, lane):
        return self.utils.get(lane)

    def foreign(self, lane, our_sids):
        return lane in self.foreign_on


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def env(tmp_path):
    gpus, clock = FakeGpus(), Clock()
    q = qrun.Queue(str(tmp_path), gpus, clock, idle_s=900, cpu_jobs=2)
    return q, gpus, clock


def job(q, lane="gpu0", body="true", timed="no", max_runtime="1h", name="j"):
    return q.add("#!/bin/bash\n" + body + "\n", lane, timed == "yes", max_runtime, name)


def wait_exit(q, name, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end and not os.path.exists(q.path("running", name + ".exit")):
        time.sleep(0.02)


def settle(q, clock, minutes=16):
    q.tick()                    # the GPU is first seen idle
    clock.t += minutes * 60
    q.tick()


def test_header_name_and_durations(tmp_path):
    f = tmp_path / "03_gpu1_x.sh"
    f.write_text("#!/bin/bash\n# timed: yes\n# max_runtime: 90m\necho hi\n")
    assert qrun.read_header(str(f)) == {"lane": "gpu1", "timed": True, "max_s": 5400.0}
    f.write_text("#!/bin/bash\n# lane: cpu\n")
    assert qrun.read_header(str(f))["lane"] == "cpu" and qrun.seconds("2h") == 7200 and qrun.seconds("45") == 45
    f.write_text("# lane: gpu7\n")
    with pytest.raises(ValueError):
        qrun.read_header(str(f))


def test_add_numbers_jobs_and_writes_the_header(env):
    q, _, _ = env
    assert job(q, name="a") == "01_gpu0_a.sh" and job(q, "gpu1", name="b b") == "02_gpu1_b_b.sh"
    head = open(q.path("pending", "02_gpu1_b_b.sh")).read().splitlines()[:4]
    assert head == ["#!/usr/bin/env bash", "# lane: gpu1", "# timed: no", "# max_runtime: 1h"]


def test_a_gpu_job_waits_for_fifteen_idle_minutes_then_runs_to_done(env):
    q, gpus, clock = env
    job(q, body="echo ran $QRUN_LANE $CUDA_VISIBLE_DEVICES")
    q.tick()
    clock.t += 14 * 60
    q.tick()
    assert q.pending("gpu0") == ["01_gpu0_j.sh"]                   # idle for 14 minutes: not yet
    clock.t += 2 * 60
    q.tick()
    assert q.pending("gpu0") == [] and [n for n, _ in q.running()] == ["01_gpu0_j"]
    wait_exit(q, "01_gpu0_j")
    q.tick()
    assert os.listdir(q.path("done")) == ["01_gpu0_j.meta", "01_gpu0_j.sh"] or sorted(os.listdir(q.path("done"))) == ["01_gpu0_j.meta", "01_gpu0_j.sh"]
    assert "ran gpu0 0" in open(q.path("logs", "01_gpu0_j.log")).read() and "[qrun] exit 0" in open(q.path("logs", "01_gpu0_j.log")).read()


def test_a_busy_gpu_restarts_the_idle_clock(env):
    q, gpus, clock = env
    job(q)
    q.tick()
    clock.t += 10 * 60
    gpus.utils["gpu0"] = 80                                         # someone else starts using it
    q.tick()
    gpus.utils["gpu0"] = 0
    clock.t += 10 * 60
    q.tick()
    assert q.running() == []                                        # 10 idle minutes since the busy tick
    gpus.utils["gpu0"] = None                                       # unreadable: never start
    clock.t += 30 * 60
    q.tick()
    assert q.running() == []


def test_a_failing_job_goes_to_failed_and_one_job_per_lane_runs_at_a_time(env):
    q, gpus, clock = env
    job(q, body="exit 3", name="bad")
    job(q, body="true", name="next")
    settle(q, clock)
    assert [n for n, _ in q.running()] == ["01_gpu0_bad"]
    wait_exit(q, "01_gpu0_bad")
    q.tick()
    assert "01_gpu0_bad.sh" in os.listdir(q.path("failed")) and "exit 3" in open(q.path("logs", "01_gpu0_bad.log")).read()
    assert q.running() == [] and q.pending("gpu0") == ["02_gpu0_next.sh"]   # the next one waits for a fresh idle spell
    settle(q, clock)
    wait_exit(q, "02_gpu0_next")
    q.tick()
    assert "02_gpu0_next.sh" in os.listdir(q.path("done"))


def test_a_job_past_its_max_runtime_is_killed_and_fails(env):
    q, _, clock = env
    job(q, body="sleep 60", max_runtime="1", name="slow")
    settle(q, clock)
    meta = dict(q.running())["01_gpu0_slow"]
    clock.t += 5
    q.tick()
    assert q.running() == [] and "01_gpu0_slow.sh" in os.listdir(q.path("failed"))
    assert "past its max runtime" in open(q.path("logs", "01_gpu0_slow.log")).read()
    with pytest.raises(ProcessLookupError):
        os.killpg(meta["pid"], 0)                                   # the whole process group is gone


def test_a_timed_job_needs_a_gpu_without_foreign_processes(env):
    q, gpus, clock = env
    job(q, timed="yes", name="timed")
    gpus.foreign_on.add("gpu0")
    settle(q, clock)
    assert q.running() == []                                        # idle by utilisation, but a foreign process is on it
    gpus.foreign_on.clear()
    q.tick()
    assert [n for n, _ in q.running()] == ["01_gpu0_timed"]


def test_lanes_are_independent_and_cpu_jobs_run_alongside_up_to_the_limit(env):
    q, gpus, clock = env
    job(q, "gpu0", name="a")
    job(q, "gpu1", name="b")
    for i in range(3):
        job(q, "cpu", body="sleep 2", name="c%d" % i)
    gpus.utils["gpu1"] = 50                                         # gpu1 is busy with something else
    settle(q, clock)
    running = sorted(n for n, _ in q.running())
    assert "01_gpu0_a" in running and not any("gpu1" in n for n in running)
    assert len([n for n in running if "_cpu_" in n]) == 2           # QRUN_CPU_JOBS = 2
    for n, m in q.running():
        qrun.Queue._kill(m["pid"])


def test_a_timed_cpu_job_runs_alone(env):
    q, _, _ = env
    job(q, "cpu", body="sleep 2", name="first")
    job(q, "cpu", body="true", timed="yes", name="timed")
    job(q, "cpu", body="true", name="after")
    q.tick()
    assert [n for n, _ in q.running()] == ["01_cpu_first"]          # the timed one waits for the cpu to empty
    for n, m in q.running():
        qrun.Queue._kill(m["pid"])


def test_status_lines_and_parsers(env):
    q, gpus, clock = env
    job(q, name="x")
    gpus.utils["gpu0"] = 3
    q.tick()
    lines = open(q.path("status.txt")).read().splitlines()
    assert [l.split()[0] for l in lines] == ["gpu0", "gpu1", "cpu"] and "util=3%" in lines[0] and "queue=1" in lines[0]
    assert "changed=never" in lines[0]
    assert qrun.parse_smi_util("0\n 87\n") == [0, 87]
    assert qrun.parse_tegrastats("RAM 1/2MB CPU [1%@729] EMC_FREQ 0% GR3D_FREQ 42% tj@50C") == 42
    assert qrun.parse_tegrastats("nothing") is None
    assert qrun.parse_compute_apps("123, GPU-a\n456, GPU-b\n", "0, GPU-a\n1, GPU-b\n") == {0: [123], 1: [456]}


def test_cron_line_and_overlapping_ticks_do_nothing(tmp_path, monkeypatch):
    assert qrun.install_cron("/x/qrun.py", show_only=True).endswith("# qrun") and "*/5 * * * *" in qrun.cron_line("/x/qrun.py")
    monkeypatch.setattr(qrun, "HOME", str(tmp_path))
    import fcntl
    os.makedirs(tmp_path, exist_ok=True)
    with open(tmp_path / ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        monkeypatch.setattr(qrun, "Queue", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a second tick ran")))
        assert qrun.main(["tick"]) == 0


def test_on_a_jetson_a_timed_job_needs_no_other_qrun_job_and_a_free_orin_lock(env):
    q, gpus, clock = env
    gpus.jetson = True
    job(q, "cpu", body="sleep 5", name="side")
    job(q, timed="yes", body="sleep 5", name="timed")
    q.tick()
    clock.t += 16 * 60
    q.tick()
    assert [n for n, _ in q.running()] == ["01_cpu_side"]                   # idle for 16 minutes, but a qrun job is running
    for _, m in q.running():
        qrun.Queue._kill(m["pid"])
    gpus.foreign_on.add("gpu0")                                              # the Orin lock is held by someone
    q.tick()
    assert q.running() == []
    gpus.foreign_on.clear()
    q.tick()
    assert [n for n, _ in q.running()] == ["02_gpu0_timed"]
    for _, m in q.running():
        qrun.Queue._kill(m["pid"])


def test_the_jetson_foreign_check_is_the_orin_lock(tmp_path, monkeypatch):
    lock = tmp_path / "orin.lock"
    monkeypatch.setattr(qrun, "ORIN_LOCK", str(lock))
    monkeypatch.setattr(qrun.shutil, "which", lambda name: "/bin/tegrastats" if name == "tegrastats" else None)
    gpus = qrun.Gpus()
    assert gpus.jetson and gpus.foreign("gpu0", set()) is False             # no lock file: free
    lock.write_text("")
    monkeypatch.setattr(qrun.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
    assert gpus.foreign("gpu0", set()) is True                              # fuser finds a holder
    monkeypatch.setattr(qrun.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})())
    assert gpus.foreign("gpu0", set()) is False
