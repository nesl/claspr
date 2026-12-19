import importlib
import sys

import pytest


def load(monkeypatch, getuser):
    import getpass
    monkeypatch.setattr(getpass, "getuser", getuser)
    monkeypatch.delenv("ORIN_USER", raising=False)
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
