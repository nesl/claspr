import subprocess

from runners import run_experiment as rx


def test_remote_server_without_logs_is_inert(tmp_path, monkeypatch):
    monkeypatch.setattr(rx.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(subprocess, "call", lambda *a, **k: calls.append(a))
    srv = rx.RemoteServer("", str(tmp_path))
    assert srv.poll() is None and srv.run_dir is None
    srv.kill()
    srv.wait(timeout=1)
    assert calls == []                      # nothing to fetch without --remote-logs


def test_remote_server_fetches_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(rx.time, "sleep", lambda s: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "/srv/run7\n")
    calls = []
    monkeypatch.setattr(subprocess, "call", lambda *a, **k: calls.append(a[0]))
    srv = rx.RemoteServer("user@host:/srv/state", str(tmp_path))
    srv.wait()
    assert srv.run_dir == "/srv/run7" and calls[0][:2] == ["rsync", "-a"] and calls[0][2] == "user@host:/srv/run7/"
