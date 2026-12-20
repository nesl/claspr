"""tools/qrun.py with a fake GPU source and a fake clock; jobs are real (tiny) shell scripts."""
import importlib.util
import os
import time
import types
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

    unknown = False

    def foreign(self, lane, our_sids):
        return None if self.unknown else lane in self.foreign_on


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("QRUN_GPU_IDLE_S", "0")
    monkeypatch.setenv("QRUN_STALL_S", "0")                         # these tests run on a fake clock against real file times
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
    assert qrun.read_header(str(f)) == {"lane": "gpu1", "timed": True, "carla": False, "idle_ok": False, "max_s": 5400.0, "after": [], "after_any": [], "when_exists": []}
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
    assert [n for n, _ in q.running()] == ["02_gpu0_next"]                  # ours ended on a quiet GPU: the next goes at once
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
    """Platform-independent: tegrastats is faked present and nvidia-smi answers [N/A] (a Jetson), whatever this machine is."""
    lock = tmp_path / "orin.lock"
    fuser = {"code": 0}
    monkeypatch.setattr(qrun, "ORIN_LOCK", str(lock))
    monkeypatch.setattr(qrun.shutil, "which", lambda name: "/bin/tegrastats" if name == "tegrastats" else None)

    def fake_run(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            return type("R", (), {"returncode": 0, "stdout": "[N/A]\n"})()
        return type("R", (), {"returncode": fuser["code"], "stdout": ""})()      # fuser

    monkeypatch.setattr(qrun.subprocess, "run", fake_run)
    gpus = qrun.Gpus()
    assert gpus.jetson and gpus.foreign("gpu0", set()) is False             # no lock file: free
    lock.write_text("")
    assert gpus.foreign("gpu0", set()) is True                              # fuser finds a holder
    fuser["code"] = 1
    assert gpus.foreign("gpu0", set()) is False


def test_force_starts_an_idle_lane_at_once_but_not_a_busy_or_unreadable_one(env):
    q, gpus, clock = env
    job(q, name="a")
    job(q, "gpu1", name="b")
    gpus.utils["gpu1"] = 60
    forced = qrun.Queue(q.home, gpus, clock, idle_s=900, force=True)
    forced.tick()
    assert [n for n, _ in forced.running()] == ["01_gpu0_a"]                # gpu0 idle: no 15 minute wait; gpu1 busy: no
    gpus.utils["gpu0"] = None
    job(q, name="c")
    forced.tick()
    wait_exit(forced, "01_gpu0_a")
    forced.tick()
    assert [n for n, _ in forced.running()] == []                           # an unreadable GPU never starts a job


def test_status_warns_when_work_waits_on_an_unreadable_gpu(env):
    q, gpus, _ = env
    job(q, name="x")
    gpus.utils["gpu0"] = None
    q.tick()
    lines = open(q.path("status.txt")).read().splitlines()
    assert "WARN=util-unreadable" in lines[0] and "util=-" in lines[0]
    assert "WARN" not in lines[1] and "WARN" not in lines[2]                # nothing queued on gpu1, and cpu has no GPU


def test_a_jetson_whose_nvidia_smi_says_na_reads_tegrastats(monkeypatch):
    monkeypatch.setattr(qrun.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(qrun, "_run", lambda cmd, timeout=10: "[N/A]\n" if cmd[0] == "nvidia-smi" else None)

    class Pipe:
        stdout = types.SimpleNamespace(readline=lambda: "RAM 1/2MB GR3D_FREQ 7% tj@40C")
        terminate = staticmethod(lambda: None)

    monkeypatch.setattr(qrun.subprocess, "Popen", lambda *a, **k: Pipe())
    gpus = qrun.Gpus()
    assert gpus.jetson and gpus.util("gpu0") == 7 and gpus.util("gpu1") is None
    monkeypatch.setattr(qrun, "_run", lambda cmd, timeout=10: "12\n34\n" if "utilization.gpu" in cmd[1] else None)
    assert not gpus.jetson and gpus.util("gpu1") == 34                       # a real nvidia-smi number wins


def test_add_keeps_the_scripts_own_header_unless_a_flag_overrides_it(env):
    q, _, _ = env
    script = "#!/bin/bash\n# lane: gpu1\n# timed: yes\n# max_runtime: 90m\necho hi\n"
    kept = q.add(script, name="kept")
    assert kept == "01_gpu1_kept.sh"
    head = open(q.path("pending", kept)).read()
    assert "# lane: gpu1\n# timed: yes\n# max_runtime: 90m\n" in head and head.count("# timed:") == 1 and "echo hi" in head
    assert qrun.read_header(q.path("pending", kept)) == {"lane": "gpu1", "timed": True, "carla": False, "idle_ok": False, "max_s": 5400.0, "after": [], "after_any": [], "when_exists": []}
    over = q.add(script, lane="cpu", timed=False, max_runtime="2h", name="over")
    assert qrun.read_header(q.path("pending", over)) == {"lane": "cpu", "timed": False, "carla": False, "idle_ok": False, "max_s": 7200.0, "after": [], "after_any": [], "when_exists": []}
    plain = q.add("echo hi\n", name="plain")                               # no header, no flags: the defaults
    assert qrun.read_header(q.path("pending", plain)) == {"lane": "gpu0", "timed": False, "carla": False, "idle_ok": False, "max_s": 4 * 3600.0, "after": [], "after_any": [], "when_exists": []}
    with pytest.raises(ValueError):
        q.add("echo hi\n", max_runtime="soon", name="bad")


def test_an_empty_meta_file_fails_that_job_and_the_queue_goes_on(env, capsys):
    q, gpus, clock = env
    job(q, name="victim")
    job(q, name="next")
    settle(q, clock)
    name = "01_gpu0_victim"
    wait_exit(q, name)
    open(q.path("running", name + ".meta"), "w").close()                   # a disk-full moment left it empty
    q.tick()                                                                # must not raise
    assert name + ".sh" in os.listdir(q.path("failed")) and name + ".sh" not in os.listdir(q.path("running"))
    assert "unreadable" in capsys.readouterr().err and "meta file unreadable" in open(q.path("logs", name + ".log")).read()
    settle(q, clock)                                                        # the next job is not held up
    assert [n for n, _ in q.running()] in (["02_gpu0_next"], []) and (
        "02_gpu0_next.sh" in os.listdir(q.path("done")) or [n for n, _ in q.running()] == ["02_gpu0_next"])


def test_a_corrupt_meta_file_with_no_script_is_cleared_too(env):
    q, _, _ = env
    open(q.path("running", "05_cpu_ghost.meta"), "w").write("{\"lane\": ")
    q.tick()
    assert os.listdir(q.path("running")) == [] and "05_cpu_ghost.meta" in os.listdir(q.path("failed"))


def test_the_queue_is_ordered_by_the_numeric_prefix(env):
    q, _, _ = env
    for n in ("100", "9", "20", "10"):
        open(q.path("pending", "{}_gpu0_x.sh".format(n)), "w").write("true\n")
    open(q.path("pending", "zz_gpu0_unnumbered.sh"), "w").write("# lane: gpu0\ntrue\n")
    assert q.pending("gpu0") == ["9_gpu0_x.sh", "10_gpu0_x.sh", "20_gpu0_x.sh", "100_gpu0_x.sh", "zz_gpu0_unnumbered.sh"]
    assert qrun.order("2_a.sh") < qrun.order("10_a.sh") < qrun.order("a.sh")


def test_state_and_meta_are_written_atomically(tmp_path):
    path = str(tmp_path / "x.json")
    qrun._write_json(path, {"a": 1})
    assert qrun._read_json(path) == {"a": 1} and not os.path.exists(path + ".tmp")
    open(path, "w").close()
    assert qrun._read_json(path) is None and qrun._read_json(str(tmp_path / "missing.json")) is None


def test_the_next_job_starts_at_once_when_ours_just_ended_and_nothing_foreign_is_on_the_gpu(env):
    q, gpus, clock = env
    job(q, name="first")
    job(q, name="second")
    settle(q, clock)
    wait_exit(q, "01_gpu0_first")
    q.tick()                                                        # reaped, and the second starts in the same tick: no 15 minutes
    assert [n for n, _ in q.running()] == ["02_gpu0_second"] and "01_gpu0_first.sh" in os.listdir(q.path("done"))
    assert q.state["own_done"].get("gpu0") is None                  # used up by that start


def test_the_full_idle_wait_applies_when_others_used_the_gpu(env):
    q, gpus, clock = env
    for name in ("first", "second", "third"):
        job(q, name=name)
    settle(q, clock)
    wait_exit(q, "01_gpu0_first")
    gpus.foreign_on.add("gpu0")                                     # a foreign process sits on the GPU when ours ends
    q.tick()
    assert q.running() == [] and "gpu0" not in q.state["own_done"]  # no restart, and the shortcut is gone
    gpus.foreign_on.clear()
    q.tick()
    assert q.running() == []                                        # idle again, but the clock starts over
    clock.t += 14 * 60
    q.tick()
    assert q.running() == []
    clock.t += 2 * 60
    q.tick()
    assert [n for n, _ in q.running()] == ["02_gpu0_second"]
    wait_exit(q, "02_gpu0_second")
    gpus.utils["gpu0"] = 70                                         # non-qrun work is using it when the second ends
    q.tick()
    assert q.running() == [] and "gpu0" not in q.state["own_done"]
    gpus.utils["gpu0"] = 0
    q.tick()
    assert q.running() == []                                        # a fresh 15 minutes
    clock.t += 16 * 60
    q.tick()
    assert [n for n, _ in q.running()] == ["03_gpu0_third"]


def test_no_way_to_tell_about_foreign_processes_means_the_full_wait(env):
    q, gpus, clock = env
    job(q, name="first")
    job(q, name="second")
    settle(q, clock)
    wait_exit(q, "01_gpu0_first")
    gpus.unknown = True
    q.tick()
    assert q.running() == []
    gpus.unknown = False
    clock.t += 16 * 60
    q.tick()
    assert [n for n, _ in q.running()] == ["02_gpu0_second"]


# ---- carla lane opt-in and stall check
def test_carla_job_starts_on_busy_gpu_with_foreign_process(env):
    q, gpus, clock = env
    gpus.utils["gpu0"], gpus.foreign_on = 99, {"gpu0"}
    plain = job(q, name="plain")
    q.tick()
    assert q.running() == []
    os.remove(q.path("pending", plain))
    carla = q.add("#!/bin/bash\n# carla: yes\ntrue\n", "gpu0", True, "1h", "c")
    q.add("#!/bin/bash\n# carla: yes\ntrue\n", "gpu0", False, "1h", "c2")
    q.tick()
    assert [n for n, _ in q.running()] == [carla[:-3]]
    q.tick()
    assert len(q.running()) == 1          # one job per lane


@pytest.fixture
def stall_env(env, tmp_path, monkeypatch):
    root = tmp_path / "watched"
    root.mkdir()
    monkeypatch.setenv("QRUN_STALL_ROOTS", str(root))
    monkeypatch.setenv("QRUN_STALL_S", "900")
    q, gpus, clock = env
    gpus.utils["gpu0"] = 99            # busy: the normal path never starts anything
    clock.t = time.time()
    return q, gpus, clock, root


def test_stall_forces_one_start_then_clears(stall_env):
    q, gpus, clock, root = stall_env
    name = job(q, body="sleep 30")
    job(q, name="second")
    q.tick()
    assert "STALL" not in open(q.path("status.txt")).read() and q.running() == []
    clock.t += 16 * 60
    q.tick()
    assert [n for n, _ in q.running()] == [name[:-3]]
    q.tick()
    status = open(q.path("status.txt")).read()
    assert "STALL" not in status and len(q.running()) == 1
    for _, m in q.running():
        qrun.Queue._kill(m["pid"])


def test_stall_not_declared_while_files_appear_or_log_grows(stall_env):
    q, gpus, clock, root = stall_env
    job(q)
    clock.t += 16 * 60
    (root / "new.txt").write_text("x")
    os.utime(root / "new.txt", (clock.t, clock.t))
    q.tick()
    assert q.running() == [] and "STALL" not in open(q.path("status.txt")).read()


def test_stalled_lanes_pure():
    sc = qrun.stall_check
    assert sc.stalled_lanes(1000, 0, set(), set(), 900) == ([], [])
    assert sc.stalled_lanes(1000, 200, {"gpu0"}, set(), 900) == ([], [])
    assert sc.stalled_lanes(1000, 0, {"gpu0", "gpu1"}, {"gpu1"}, 900) == (["gpu0", "gpu1"], ["gpu0"])


def run_cpu(q, body, name="chk"):
    fname = job(q, "cpu", body, name=name)
    q.tick()
    wait_exit(q, fname[:-3])
    q.tick()
    return fname


def verdict_of(q, fname):
    for d in ("done", "failed"):
        if os.path.exists(q.path(d, fname[:-3] + ".meta")):
            return d, qrun._read_json(q.path(d, fname[:-3] + ".meta"))["status"]


def test_a_traceback_in_the_log_fails_a_job_that_exited_zero(env):
    q, _, _ = env
    f = run_cpu(q, 'echo "Traceback (most recent call last):"; echo boom; exit 0')
    assert verdict_of(q, f) == ("failed", "exit=0 verdict=FAILED:traceback")
    assert "FAILED:traceback" in open(q.path("logs", f[:-3] + ".log")).read()


def test_allow_traceback_header_and_clean_job(env):
    q, _, _ = env
    f = run_cpu(q, '# allow_traceback: yes\necho "Traceback (most recent call last):"', "a")
    g = run_cpu(q, "echo fine", "b")
    assert verdict_of(q, f) == ("done", "exit=0 verdict=OK") and verdict_of(q, g)[0] == "done"


def test_declared_output_must_exist_and_have_rows(env, tmp_path, monkeypatch):
    q, _, _ = env
    monkeypatch.setenv("OUTD", str(tmp_path / "out"))
    (tmp_path / "out").mkdir()
    miss = run_cpu(q, '# output: $OUTD/r.csv\ntrue', "miss")
    assert verdict_of(q, miss) == ("failed", "exit=0 verdict=FAILED:output-missing $OUTD/r.csv")
    hdr = run_cpu(q, '# output: $OUTD/h.csv\necho a,b > $OUTD/h.csv', "hdr")
    assert verdict_of(q, hdr)[0] == "failed"                        # header only
    ok = run_cpu(q, '# output: $OUTD/o.csv\n# output: $OUTD/*.jsonl\nprintf "a\\n1\\n" > $OUTD/o.csv; echo {} > $OUTD/x.jsonl', "ok")
    assert verdict_of(q, ok) == ("done", "exit=0 verdict=OK")
    undefined = run_cpu(q, '# output: $NOPE_UNSET/r.txt\ntrue', "undef")
    assert verdict_of(q, undefined)[0] == "failed"


def test_has_rows_by_file_kind(tmp_path):
    def mk(name, text):
        p = tmp_path / name
        p.write_text(text)
        return str(p)
    assert not qrun.has_rows(mk("a.csv", "h\n")) and qrun.has_rows(mk("b.csv", "h\n1\n"))
    assert not qrun.has_rows(mk("c.json", "[]")) and qrun.has_rows(mk("d.json", "[1]"))
    assert not qrun.has_rows(mk("e.jsonl", "\n")) and qrun.has_rows(mk("f.txt", "x"))
    assert not qrun.has_rows(mk("g.txt", "")) and not qrun.has_rows(str(tmp_path / "none.csv"))


def test_output_glob_with_double_star(env, tmp_path):
    q, _, _ = env
    f = run_cpu(q, '# output: %s/**/outcome.json\nmkdir -p %s/a/b; echo "{\\"x\\": 1}" > %s/a/b/outcome.json' % ((str(tmp_path / "g"),) * 3), "gl")
    assert verdict_of(q, f) == ("done", "exit=0 verdict=OK")


def test_a_job_gets_the_data_root_even_from_cron(monkeypatch):
    monkeypatch.delenv("CLASPR_SSD", raising=False)
    assert qrun.Queue._job_env("01_gpu0_j", {"lane": "gpu0"})["CLASPR_SSD"] == qrun.DEFAULT_SSD
    monkeypatch.setenv("CLASPR_SSD", "/data")
    assert qrun.Queue._job_env("01_gpu0_j", {"lane": "gpu0"})["CLASPR_SSD"] == "/data"


def start_idle_job(q, gpus, clock, monkeypatch, header="", name="s"):
    monkeypatch.setenv("QRUN_GPU_IDLE_S", "900")
    fname = q.add("#!/bin/bash\n" + header + "sleep 60\n", "gpu0", False, "2h", name)
    job(q, name="next")
    settle(q, clock)
    assert [n for n, _ in q.running()] == [fname[:-3]]
    return fname[:-3]


def test_gpu_idle_job_is_killed_to_failed_stalled_and_the_next_starts(env, monkeypatch):
    q, gpus, clock = env
    name = start_idle_job(q, gpus, clock, monkeypatch)
    pid = q.running()[0][1]["pid"]
    q.tick()                                  # first look at the running job's GPU
    clock.t += 14 * 60
    q.tick()
    assert [n for n, _ in q.running()] == [name]
    clock.t += 2 * 60
    q.tick()
    assert not qrun._alive(pid)
    assert sorted(os.listdir(q.path("failed"))) == ["FAILED_STALLED_" + name + ".meta", "FAILED_STALLED_" + name + ".sh"]
    assert os.path.exists(q.path("logs", "FAILED_STALLED_" + name + ".log"))
    assert "STALLED " + name in open(q.path("status.txt")).read()
    assert [n for n, _ in q.running()] == ["02_gpu0_next"] or os.path.exists(q.path("done", "02_gpu0_next.meta"))


def test_gpu_idle_clock_resets_when_busy_and_skips_idle_ok_and_unreadable(env, monkeypatch):
    q, gpus, clock = env
    name = start_idle_job(q, gpus, clock, monkeypatch)
    q.tick()
    clock.t += 10 * 60
    gpus.utils["gpu0"] = 50
    q.tick()
    gpus.utils["gpu0"] = 0
    clock.t += 10 * 60
    q.tick()
    gpus.utils["gpu0"] = None                 # nvidia-smi fails: never kill
    clock.t += 60 * 60
    q.tick()
    assert [n for n, _ in q.running()] == [name]
    qrun.Queue._kill(q.running()[0][1]["pid"])


def test_idle_ok_header_exempts_a_job(env, monkeypatch):
    q, gpus, clock = env
    name = start_idle_job(q, gpus, clock, monkeypatch, header="# idle_ok: yes\n")
    q.tick()
    clock.t += 60 * 60
    q.tick()
    assert [n for n, _ in q.running()] == [name]
    qrun.Queue._kill(q.running()[0][1]["pid"])


# ---- dependencies: --after and --when-exists
def test_a_job_with_after_waits_until_that_job_is_done_and_does_not_block_later_ones(env):
    q, gpus, clock = env
    first = job(q, body="true", name="prep")
    second = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "use", after=["prep"])
    third = job(q, name="other")
    assert q.waiting_on(second) == ["after prep"] and q.waiting_on(first) == []
    assert q.ready("gpu0") == [first, third] and q.pending("gpu0") == [first, second, third]
    head = open(q.path("pending", second)).read().splitlines()[:6]
    assert "# after: prep" in head
    settle(q, clock)
    assert [n for n, _ in q.running()] == [first[:-3]]
    wait_exit(q, first[:-3])
    assert q.waiting_on(second) == ["after prep"]                    # finished but not reaped yet: still waiting
    q.tick()                                                         # prep is reaped into done/ and the dependent job, now ready and first in line, starts
    assert os.path.exists(q.path("done", first)) and [n for n, _ in q.running()] == [second[:-3]]
    wait_exit(q, second[:-3])
    q.tick()
    assert [n for n, _ in q.running()] == [third[:-3]]               # `other` ran after, in queue order
    wait_exit(q, third[:-3])


def test_a_failed_dependency_is_never_met_and_status_says_blocked(env):
    q, gpus, clock = env
    bad = job(q, body="exit 3", name="prep")
    dep = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "use", after=["prep"])
    settle(q, clock)
    wait_exit(q, bad[:-3])
    q.tick()
    assert os.path.exists(q.path("failed", bad)) and q.waiting_on(dep) == ["blocked: prep"]
    status = open(q.path("status.txt")).read()
    assert "waiting=1" in status and "blocked: prep" in status and q.running() == []


def test_when_exists_waits_for_the_path_and_expands_variables(env, tmp_path, monkeypatch):
    q, gpus, clock = env
    monkeypatch.setenv("QDEP", str(tmp_path / "dir"))
    f = q.add("#!/bin/bash\n# when_exists: $QDEP/ready.txt\ntrue\n", "gpu0", False, "1h", "w")
    assert q.waiting_on(f) == ["when_exists $QDEP/ready.txt"] and q.ready("gpu0") == []
    settle(q, clock)
    assert q.running() == []
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "ready.txt").write_text("x")
    assert q.waiting_on(f) == []
    q.tick()
    assert [n for n, _ in q.running()] == [f[:-3]]
    wait_exit(q, f[:-3])


def test_the_stall_check_ignores_waiting_jobs(stall_env):
    q, gpus, clock, root = stall_env
    q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "w", when_exists=["/nonexistent/never"])
    q.tick()
    clock.t += 16 * 60
    q.tick()
    status = open(q.path("status.txt")).read()
    assert "STALL" not in status and q.running() == [] and "queue=0" in status and "waiting=1" in status


def test_the_cli_flags_write_the_header_and_cpu_jobs_wait_too(env, tmp_path):
    q, gpus, clock = env
    qrun_home = q.home
    script = tmp_path / "s.sh"
    script.write_text("#!/bin/bash\n# lane: cpu\ntrue\n")
    old = qrun.HOME
    qrun.HOME = qrun_home
    try:
        assert qrun.main(["add", str(script), "--after", "x", "--after", "y", "--when-exists", "/nonexistent/p"]) == 0
    finally:
        qrun.HOME = old
    f = q.ready("cpu"), q.pending("cpu")
    assert f[0] == [] and len(f[1]) == 1
    assert qrun.read_header(q.path("pending", f[1][0]))["after"] == ["x", "y"]
    q.tick()
    assert q.running() == []


def test_a_failed_job_blocks_only_what_needs_it(env):
    q, gpus, clock = env
    bad = job(q, body="exit 3", name="prep")
    needs = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "needs", after=["prep"])
    orders = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "orders", after_any=["prep"])
    other = job(q, name="other")
    assert q.waiting_on(orders) == ["after_any prep"] and q.waiting_on(other) == []
    settle(q, clock)
    wait_exit(q, bad[:-3])
    q.tick()
    assert os.path.exists(q.path("failed", bad)) and q.waiting_on(needs) == ["blocked: prep"]
    assert [n for n, _ in q.running()] == [orders[:-3]]            # the ordering-only job started on the failure, the independent one is next
    wait_exit(q, orders[:-3])
    q.tick()
    assert [n for n, _ in q.running()] == [other[:-3]] and q.pending("gpu0") == [needs]
    wait_exit(q, other[:-3])


def test_a_stalled_failure_still_counts_as_the_jobs_end(env):
    q, gpus, clock = env
    open(q.path("failed", "FAILED_STALLED_01_gpu0_prep.sh"), "w").write("#!/bin/bash\n")
    dep = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "x", after=["prep"], after_any=["prep"])
    assert q.waiting_on(dep) == ["blocked: prep"]


def test_release_marks_the_dependents_of_a_failed_job_failed_and_the_command_prints_them(env, monkeypatch, capsys):
    q, gpus, clock = env
    bad = job(q, body="exit 3", name="prep")
    chain = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "chain", after=["prep"])
    tail = q.add("#!/bin/bash\ntrue\n", "gpu0", False, "1h", "tail", after=["chain"])
    free = job(q, name="free")
    assert q.release_blocked() == []                                          # prep has not failed yet
    settle(q, clock)
    wait_exit(q, bad[:-3])
    q.tick()
    assert [n for n, _ in q.running()] == [free[:-3]] or q.pending("gpu0") == [free]
    monkeypatch.setattr(qrun, "HOME", q.home)
    assert qrun.main(["release"]) == 0
    assert capsys.readouterr().out.splitlines() == ["released (marked failed): " + chain[:-3], "released (marked failed): " + tail[:-3]]
    meta = qrun._read_json(q.path("failed", chain[:-3] + ".meta"))
    assert meta["status"] == "exit=- verdict=FAILED:upstream prep failed" and "not run" in open(q.path("logs", chain[:-3] + ".log")).read()
    assert q.pending("gpu0") in ([], [free]) and qrun.main(["release"]) == 0 and capsys.readouterr().out == ""
