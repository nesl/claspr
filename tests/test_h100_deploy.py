"""Tests for deploy/h100 (no GPU, no downloads)."""
import glob
import hashlib
import os
import re
import socket
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, "deploy", "h100")
sys.path.insert(0, ROOT)
from deploy.h100 import h100_lib  # noqa: E402

ENVS = os.path.expanduser("~/miniconda3/envs")


def test_manifest_parser_matches_pyyaml():
    yaml = pytest.importorskip("yaml")
    mine = h100_lib.parse_models()
    ref = yaml.safe_load(open(os.path.join(H, "models.yaml")))["models"]
    assert mine == ref


def test_manifest_fields():
    items = h100_lib.parse_models()
    names = [m["name"] for m in items]
    assert len(names) == len(set(names))
    for want in ("yolo11m", "yolo11x", "yolo11l", "yolo11n", "yolov8x-worldv2", "grounding-dino-tiny",
                 "grounding-dino-base", "detr-resnet-50", "qwen2.5-vl-3b", "qwen2.5-vl-7b", "internvl2-1b", "simlingo"):
        assert want in names
    for m in items:
        assert m["kind"] in ("url", "hf") and m["size_mb"] > 0
        if m["kind"] == "url":
            assert re.fullmatch(r"[0-9a-f]{64}", m["sha256"]) and m["bytes"] > 0 and m["url"].startswith("https://")
        else:
            assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]) and "/" in m["repo"]
    # default install (core + vlm) must exclude the optional group
    sel = {m["name"] for m in h100_lib.select(items, {"core", "vlm"})}
    assert "simlingo" not in sel and "internvl2-1b" not in sel and "qwen2.5-vl-7b" in sel
    with pytest.raises(SystemExit):
        h100_lib.select(items, names={"nope"})


@pytest.mark.parametrize("name", ["yolo11m", "yolo11x", "yolo11l", "yolo11n", "yolov8x-worldv2"])
def test_sha256_matches_flash_copy(name):
    p = os.path.expanduser("~/claspr_models/%s.pt" % name)
    if not os.path.exists(p):
        pytest.skip("no local copy")
    m = [x for x in h100_lib.parse_models() if x["name"] == name][0]
    assert os.path.getsize(p) == m["bytes"]
    assert h100_lib.sha256(p) == m["sha256"]


def pins(name):
    return h100_lib.req_pins(os.path.join(H, name))


def test_key_pins():
    c, d, v, s = pins("requirements-core.txt"), pins("requirements-det.txt"), pins("requirements-vlm.txt"), pins("requirements-simlingo.txt")
    assert c["carla"] == "0.9.15" and c["torch"] == "2.2.0+cu121" and c["ultralytics"] == "8.3.253"
    assert d["torch"] == "2.5.1+cu121" and d["ultralytics"] == "8.3.253" and d["transformers"] == "4.49.0"
    assert v["vllm"] == "0.8.5"
    assert s["torch"].endswith("+cu121") and s["numpy"] == "1.23.0"
    for f in glob.glob(os.path.join(H, "requirements-*.txt")):
        txt = open(f).read()
        assert "file://" not in txt and "/home/" not in txt


@pytest.mark.parametrize("req,env", [("core", "claspr-core"), ("det", "claspr-det"), ("vlm", "claspr-vlm"), ("simlingo", "claspr-simlingo")])
def test_requirements_match_flash_env(req, env):
    py = os.path.join(ENVS, env, "bin", "python")
    if not os.path.exists(py):
        pytest.skip("env not present")
    out = subprocess.check_output([py, "-m", "pip", "freeze"], env=dict(os.environ, PYTHONNOUSERSITE="1"),
                                  stderr=subprocess.DEVNULL, text=True)
    have = {}
    for line in out.splitlines():
        if "==" in line:
            n, v = line.split("==", 1)
            have[n.lower().replace("_", "-")] = v
    mism = {k: (v, have.get(k)) for k, v in pins("requirements-%s.txt" % req).items() if have.get(k) != v}
    assert not mism, mism


def test_server_rung_table():
    txt = open(os.path.join(H, "servers.sh")).read()
    rows = re.findall(r"^(\w+)\s+(claspr-\w+)\s+([\w.]+)\s+(\d+)$", txt, re.M)
    assert len(rows) >= 10
    ports = [int(r[3]) for r in rows]
    assert len(set(ports)) == len(ports) and min(ports) >= 12000
    for name, env, mod, port in rows:
        assert os.path.exists(os.path.join(ROOT, mod.replace(".", "/") + ".py")), mod
        if mod == "runners.fm.server":
            from runners.fm.backends import make_backend
            make_backend(name)


def test_scripts_parse():
    for f in glob.glob(os.path.join(H, "*.sh")):
        subprocess.check_call(["bash", "-n", f])
    first = open(os.path.join(H, "setup.sh")).read().split("\n")
    assert "set -euo pipefail" in first


def test_setup_check_is_read_only(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), HF_HOME=str(home / "hf"), CONDA_ROOT=str(home / "mc"),
               CLASPR_MODELS=str(home / "models"))
    for stage in ("conda", "envs", "models", "engines"):
        r = subprocess.run(["bash", os.path.join(H, "setup.sh"), "--check", "--only", stage], env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "would run" in r.stdout or "would" in r.stdout
    assert list(home.iterdir()) == []   # nothing created, no log file


def test_probe_through_echo_server(tmp_path):
    from deploy.h100.echo_server import main as echo_main
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    t = threading.Thread(target=echo_main, args=(["--host", "127.0.0.1", "--port", str(port)],), daemon=True)
    t.start()
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    out = tmp_path / "t.txt"
    r = subprocess.run([sys.executable, os.path.join(H, "h100_client.py"), "probe", "--port", str(port), "--host", "127.0.0.1",
                        "--bytes", "20480", "--n", "10", "--interval", "0", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    vals = [float(x) for x in out.read_text().split()]
    assert len(vals) == 10 and all(v > 0 for v in vals)
    import json
    summ = json.loads(r.stdout.strip().splitlines()[-1])
    assert 19000 < summ["wire_bytes"] < 22000


def test_remote_patch_applies():
    r = subprocess.run(["git", "apply", "--check", os.path.join(H, "remote_server.patch")], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 and "already exists" not in r.stderr and "does not apply" in r.stderr:
        # already applied by the lead is fine
        rr = subprocess.run(["git", "apply", "--check", "--reverse", os.path.join(H, "remote_server.patch")], cwd=ROOT)
        assert rr.returncode == 0
