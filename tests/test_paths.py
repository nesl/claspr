import importlib
import sys



def load(monkeypatch, getuser):
    import getpass
    monkeypatch.setattr(getpass, "getuser", getuser)
    monkeypatch.setenv("ORIN_USER", "x")
    monkeypatch.delenv("ORIN_USER")                          # recorded: whatever the module sets by default is removed again at the end
    monkeypatch.setenv("CLASPR_ENV", "/nonexistent/claspr_env")   # not this machine's ~/.claspr/env, which may define ORIN_USER
    sys.modules.pop("runners.paths", None)
    return importlib.import_module("runners.paths")


def test_orin_user_falls_back_to_env_then_uid_when_the_passwd_lookup_fails(monkeypatch):
    def fail():
        raise KeyError("getpwuid(): uid not found: 1234")
    monkeypatch.setenv("USER", "runner")
    assert load(monkeypatch, fail).ORIN_USER == "runner"
    monkeypatch.delenv("USER")
    monkeypatch.delenv("LOGNAME", raising=False)
    import os
    assert load(monkeypatch, fail).ORIN_USER == str(os.getuid())
    assert load(monkeypatch, lambda: "dev").ORIN_USER == "dev"
    sys.modules.pop("runners.paths", None)


def test_data_root_defaults_to_the_flash_disk_and_follows_claspr_data(monkeypatch):
    monkeypatch.delenv("CLASPR_DATA", raising=False)
    monkeypatch.setenv("CLASPR_ENV", "/nonexistent/claspr_env")
    sys.modules.pop("runners.paths", None)
    assert importlib.import_module("runners.paths").DATA == "/mnt/ssd/claspr"
    monkeypatch.setenv("CLASPR_DATA", "/somewhere/else")
    sys.modules.pop("runners.paths", None)
    assert importlib.import_module("runners.paths").DATA == "/somewhere/else"
    sys.modules.pop("runners.paths", None)
