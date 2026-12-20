"""tools/guard.sh with a fake qrun (records its calls, prints a status you choose), a fake python3 for the server restart, and real sockets."""
import fcntl
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[1] / "tools" / "guard.sh"
FAKE_QRUN = """#!/usr/bin/env bash
echo "$@" >> "$FAKE_LOG"
case "$1" in status) cat "$FAKE_STATUS";; add) [ -n "${FAKE_ADD_FAILS:-}" ] && exit 1; exit 0;; esac
exit 0
"""


@pytest.fixture
def box(tmp_path):
    q = tmp_path / "q"
    q.mkdir()
    (tmp_path / "qrun").write_text(FAKE_QRUN)
    (tmp_path / "qrun").chmod(0o755)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python3").write_text('#!/usr/bin/env bash\necho "python3 $@ in $PWD" >> "$FAKE_LOG"\n')
    (tmp_path / "bin" / "python3").chmod(0o755)
    (tmp_path / "status").write_text("gpu0 job=- util=0% queue=0 changed=never\ngpu1 job=j1 util=80% queue=2 changed=never\ncpu job=- util=- queue=0 changed=never\n")
    env = dict(os.environ, CLASPR_QUEUE=str(q), CLASPR_QRUN=str(tmp_path / "qrun"), FAKE_LOG=str(tmp_path / "calls"), FAKE_STATUS=str(tmp_path / "status"),
               PATH=str(tmp_path / "bin") + ":" + os.environ["PATH"], GUARD_IDLE_S="600")
    (tmp_path / "calls").write_text("")

    def run():
        r = subprocess.run(["bash", str(GUARD)], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        return (tmp_path / "calls").read_text().splitlines()
    return tmp_path, q, env, run


def test_a_run_ticks_releases_and_appends_a_status_line_without_touching_status_txt(box):
    tmp, q, env, run = box
    (q / "status.txt").write_text("qrun's own lines\n")
    calls = run()
    assert calls[:2] == ["tick", "release"] and "status" in calls
    run()
    lines = (q / "guard.log").read_text().splitlines()
    assert len(lines) == 2 and "gpu0:job=-,util=0%,queue=0" in lines[0] and "gpu1:job=j1,util=80%,queue=2" in lines[0] and lines[0].endswith("servers_restarted:none")
    assert (q / "status.txt").read_text() == "qrun's own lines\n"


def test_an_idle_lane_gets_the_next_standing_script_after_ten_minutes_on_its_own_lane(box):
    tmp, q, env, run = box
    (q / "standing" / "gpu0").mkdir(parents=True)
    (q / "standing" / "gpu0" / "a.sh").write_text("true\n")
    (q / "standing" / "gpu0" / "b.sh").write_text("true\n")
    run()
    assert (q / ".idle_gpu0").exists() and not any(c.startswith("add") for c in (tmp / "calls").read_text().splitlines())      # first sight of idle: the clock starts
    (q / ".idle_gpu0").write_text(str(int(time.time()) - 700))
    calls = run()
    assert "add --lane gpu0 %s" % (q / "standing" / "gpu0" / "a.sh") in calls
    assert (q / "standing_done" / "a.sh").exists() and (q / "standing" / "gpu0" / "b.sh").exists() and not (q / ".idle_gpu0").exists()
    assert "standing:a.sh" in (q / "guard.log").read_text().splitlines()[-1]


def test_an_unreadable_gpu_a_busy_lane_or_a_failed_add_never_counts_as_idle(box):
    tmp, q, env, run = box
    (q / "standing" / "gpu0").mkdir(parents=True)
    (q / "standing" / "gpu0" / "a.sh").write_text("true\n")
    (tmp / "status").write_text("gpu0 job=- util=- queue=0 changed=never\ngpu1 job=- util=5% queue=0 changed=never\n")
    run()
    assert not (q / ".idle_gpu0").exists() and (q / ".idle_gpu1").exists()                  # util=- : no reading: not idle
    (tmp / "status").write_text("gpu0 job=- util=0% queue=0 changed=never\ngpu1 job=x util=5% queue=0 changed=never\n")
    run()
    assert not (q / ".idle_gpu1").exists()                                                    # it got a job: the clock is dropped
    (q / ".idle_gpu0").write_text(str(int(time.time()) - 700))
    env["FAKE_ADD_FAILS"] = "1"
    run()
    assert (q / "standing" / "gpu0" / "a.sh").exists() and not list((q / "standing_done").iterdir())      # qrun add failed: the script stays for the next run
    (tmp / "status").write_text("gpu0 job=- util=0% queue=3 changed=never\n")                          # work queued: not idle either
    run()
    assert not (q / ".idle_gpu0").exists()


def test_servers_that_do_not_answer_are_restarted_and_a_last_line_without_a_newline_counts(box):
    tmp, q, env, run = box
    live = socket.socket()
    live.bind(("127.0.0.1", 0))
    live.listen(1)
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    dead = closed.getsockname()[1]
    closed.close()
    (tmp / "srv").mkdir()
    (q / "servers.list").write_text("# file servers\n%d %s\n%d %s" % (live.getsockname()[1], tmp / "srv", dead, tmp / "srv"))
    calls = run()
    live.close()
    assert ["python3 -m http.server %d --bind 127.0.0.1 in %s" % (dead, tmp / "srv")] == [c for c in calls if c.startswith("python3")]
    assert (q / "guard.log").read_text().rstrip().endswith("servers_restarted: %d" % dead)


def test_a_second_guard_while_one_runs_exits_at_once(box):
    tmp, q, env, run = box
    with open(q / ".guard.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run() == [] and not (q / "guard.log").exists()


def test_a_server_bound_to_another_address_is_probed_and_restarted_there(box):
    tmp, q, env, run = box
    lan = socket.socket()
    lan.bind(("127.0.0.2", 0))                                   # stands in for a LAN address: nothing listens on 127.0.0.1 at this port
    lan.listen(1)
    port = lan.getsockname()[1]
    (tmp / "srv").mkdir()
    (q / "servers.list").write_text("%d %s 127.0.0.2\n" % (port, tmp / "srv"))
    assert [c for c in run() if c.startswith("python3")] == []                                # answers on its own address: left alone
    (q / "servers.list").write_text("%d %s\n" % (port, tmp / "srv"))
    assert [c for c in run() if c.startswith("python3")] == ["python3 -m http.server %d --bind 127.0.0.1 in %s" % (port, tmp / "srv")]      # the default probe misses it
    lan.close()
    (q / "servers.list").write_text("%d %s 127.0.0.2\n" % (port, tmp / "srv"))
    assert any("--bind 127.0.0.2" in c for c in run() if c.startswith("python3"))               # down: restarted on that address


def fail(q, name, status):
    (q / "failed").mkdir(exist_ok=True)
    (q / "failed" / (name + ".sh")).write_text("true\n")
    (q / "failed" / (name + ".meta")).write_text('{\n "lane": "gpu0",\n "status": "%s"\n}' % status)


def test_every_newly_failed_job_is_logged_once_and_counted_until_acknowledged(box):
    tmp, q, env, run = box
    fail(q, "01_gpu0_a", "exit=3 verdict=FAILED")
    fail(q, "02_gpu0_b", "exit=- verdict=FAILED:upstream a failed")
    run()
    run()
    lines = (q / "guard.log").read_text().splitlines()
    failed = [l for l in lines if l.startswith("FAILED")]
    assert len(failed) == 2                                                                  # each once, not once per guard run
    assert failed[0].startswith("FAILED 01_gpu0_a 3 ") and failed[0].endswith(" %s" % (q / "logs" / "01_gpu0_a.log"))
    assert failed[1].startswith("FAILED 02_gpu0_b - ")
    assert [l for l in lines if "failed_unacked:" in l][-1].count("failed_unacked:2") == 1
    fail(q, "03_gpu1_c", "exit=124 verdict=FAILED")
    run()
    lines = (q / "guard.log").read_text().splitlines()
    assert [l.split()[1] for l in lines if l.startswith("FAILED")] == ["01_gpu0_a", "02_gpu0_b", "03_gpu1_c"] and "failed_unacked:3" in lines[-1]
    subprocess.run(["bash", str(GUARD), "ack", "01_gpu0_a"], env=env, check=True)
    run()
    assert "failed_unacked:2" in (q / "guard.log").read_text().splitlines()[-1]
    subprocess.run(["bash", str(GUARD), "ack"], env=env, check=True)                         # all
    run()
    last = (q / "guard.log").read_text().splitlines()
    assert "failed_unacked:0" in last[-1] and len([l for l in last if l.startswith("FAILED")]) == 3


def test_no_failed_jobs_means_no_failed_lines_and_a_zero_count(box):
    tmp, q, env, run = box
    run()
    lines = (q / "guard.log").read_text().splitlines()
    assert len(lines) == 1 and "failed_unacked:0" in lines[0] and not lines[0].startswith("FAILED")
