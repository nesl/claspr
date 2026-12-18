"""Tests for deploy/h100 (no GPU, no downloads)."""
import glob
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
    rows = re.findall(r"^(\w+)\s+(claspr-\w+)\s+([\w.]+)\s+(\d+)(?:\s+\w+)?$", txt, re.M)
    assert len(rows) >= 13
    ports = [int(r[3]) for r in rows]
    assert len(set(ports)) == len(ports)
    assert min(int(r[3]) for r in rows if not r[0].startswith("sd_")) >= 12000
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
    src = open(os.path.join(ROOT, "runners", "run_experiment.py")).read()
    if "--remote-server" in src:
        return  # already applied on main
    r = subprocess.run(["git", "apply", "--check", os.path.join(H, "remote_server.patch")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- run_all / cells (fakes only)
from deploy.h100 import cells as cells_mod  # noqa: E402

PYC = sys.executable


def test_plans():
    sb, sc, sd = cells_mod.plan_sb(3), cells_mod.plan_sc(3), cells_mod.plan_sd(3)
    assert len(sb) == 4 * 4 * 3 * 3 + 9 and len(sc) == 18 and len(sd) == 2
    ids = [c["id"] for c in sb + sc + sd]
    assert len(ids) == len(set(ids))
    assert len(cells_mod.plan_sb(5)) == 4 * 4 * 3 * 5 + 15
    assert {c["model"] for c in sb} == {"yolo11x", "yoloworld", "gdino_tiny", "qwen7b_decision"}
    assert {(c["speed"], c["obstacle"]) for c in sb} == {(40, "car"), (60, "car"), (20, "person"), (30, "person")}
    dn = [c for c in sb if c["trigger"] == "dnn_era"]
    assert len(dn) == 9 and all(c["model"] == "yolo11x" and c["speed"] == 40 and c["obstacle"] == "car" for c in dn)
    assert all(c["tier"] == "cloud_h100_dnn_era" for c in dn)
    last_y = max(i for i, c in enumerate(sb) if c["model"] == "yolo11x")
    assert all(c["model"] == "yolo11x" for c in sb[:last_y + 1])        # one server start per model
    assert {c["placement"] if "placement" in c else (c["perception"], c["control"]) for c in sc} == {("cloud", "device"), ("cloud", "cloud")}
    assert all(c["policies"] == ["arbiter", "always_edge"] and c["gap"] == 50 for c in sd)


class A:
    h100 = "u@h"; addr = ""; h100_repo = "claspr"; h100_state = ".claspr_h100"; gpu = "0"; carla_port = 2700
    dry_run = True; retry_failed = False; out_root = "/tmp/x_out"


def test_commands():
    ctx = cells_mod.Ctx(A())
    c = [x for x in cells_mod.plan_sb(1) if x["model"] == "qwen7b_decision"][0]
    cmd = cells_mod.sb_cmd(ctx, c)
    s = " ".join(cmd)
    for want in ("--remote-server", "--framing jpeg", "--server-host h", "--server-port 12009", "--tier cloud_h100",
                 "--remote-logs u@h:.claspr_h100/servers/qwen7b_decision", "--carla-port 2700"):
        assert want in s
    assert "--trigger" not in s and "a6000" not in s.replace("cloud_h100", "")
    d = [x for x in cells_mod.plan_sb(1) if x["trigger"]][0]
    assert "--trigger dnn_era" in " ".join(cells_mod.sb_cmd(ctx, d))
    sc = cells_mod.sc_cfg(ctx, cells_mod.plan_sc(1)[1])
    assert sc["cloud_host"] == "h" and sc["controller"] == "pid" and sc["perception"] == "cloud" and sc["gpu"] == "-1"
    sdc = " ".join(cells_mod.sd_cmd(ctx, cells_mod.plan_sd(3)[0]))
    assert "--edge-host h" in sdc and "--no-device" in sdc and "--reveal-gap 50" in sdc and "lock-per-episode" not in sdc


def test_resume_markers(tmp_path):
    a = A(); a.out_root = str(tmp_path)
    ctx = cells_mod.Ctx(a)
    c = cells_mod.plan_sb(1)[0]
    assert not cells_mod.sb_done(ctx, c)
    d = tmp_path / "SB" / c["id"]; d.mkdir(parents=True); (d / "summary.json").write_text("{}")
    assert cells_mod.sb_done(ctx, c) and cells_mod.should_skip(ctx, c, True)
    c2 = cells_mod.plan_sb(1)[1]
    open(cells_mod.failed_path(ctx, c2), "w").write("{}")
    assert cells_mod.should_skip(ctx, c2, False)
    ctx.retry_failed = True
    assert not cells_mod.should_skip(ctx, c2, False)


def test_sd_rows(tmp_path):
    b = tmp_path / "b"; b.mkdir()
    (b / "summary.csv").write_text("policy,rep,net,reveal_gap_m,run_id,min_gap_obstacle_m,collided,lat_p50_EMERGENCY,n_switches\n"
                                   "arbiter,1,wifi,50,x,5.0,0,90,1\narbiter,2,wifi,50,y,3.0,1,100,1\n")
    r = cells_mod.sd_rows([str(b)])
    assert r[0]["reps"] == 2 and r[0]["collided"] == 0.5 and r[0]["min_gap_obstacle_m"] == 4.0


def test_cli_hooks_exist():
    out = subprocess.run([PYC, "-m", "runners.sd.run_batch", "--help"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "--edge-host" in out
    out = subprocess.run([PYC, "-m", "runners.sc.servers", "--help"], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT)).stdout
    assert "--cloud-host" in out and "--bind" in out


def test_the_cloud_server_help_needs_none_of_the_pipelines_libraries():
    """``--help`` of the Ch3 server must work where pandas, cv2 and the rest are not installed (they load when a server starts)."""
    code = ("import sys, runpy; sys.modules.update(pandas=None, cv2=None, torch=None, cvxpy=None, ultralytics=None); "
            "sys.argv = ['servers', '--help']; runpy.run_module('runners.sc.servers', run_name='__main__')")
    done = subprocess.run([PYC, "-c", code], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
    assert done.returncode == 0 and "--cloud-host" in done.stdout and "--bind" in done.stdout, done.stderr[-400:]


def fake_bin(tmp_path):
    b = tmp_path / "bin"; b.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    for n in ("ssh", "rsync"):
        p = b / n
        p.write_text("#!/bin/bash\necho \"%s $*\" >> %s\ncat > /dev/null < /dev/stdin 2>/dev/null || true\nexit 0\n" % (n, log))
        p.chmod(0o755)
    return b, log


def run_all(tmp_path, *args):
    b, log = fake_bin(tmp_path)
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))
    return subprocess.run(["bash", os.path.join(H, "run_all.sh"), "--h100", "u@h", "--state", str(tmp_path / "state")] + list(args),
                          env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL), log


def test_run_all_dry_run_stage_order(tmp_path):
    r, log = run_all(tmp_path, "--dry-run", "--reps", "1", "--with-alpasim")
    assert r.returncode == 0, r.stderr
    order = [m for m in re.findall(r"^\S+\s+\[(\w+)\]", r.stdout, re.M)]
    assert order == ["setup", "verify", "netprobe", "profile", "sb", "sc", "sd", "summary", "alpasim"]
    assert not (tmp_path / "state").exists()          # dry run writes no state
    assert not log.exists() or "setup.sh" not in log.read_text()
    r2, _ = run_all(tmp_path, "--dry-run", "--reps", "1", "--from", "sc")
    assert [m for m in re.findall(r"^\S+\s+\[(\w+)\]", r2.stdout, re.M)] == ["sc", "sd", "summary"]
    r3, _ = run_all(tmp_path, "--dry-run", "--only", "verify")
    assert [m for m in re.findall(r"^\S+\s+\[(\w+)\]", r3.stdout, re.M)] == ["verify"]
    bad, _ = run_all(tmp_path, "--dry-run", "--only", "nope")
    assert bad.returncode != 0


def test_run_all_check_read_only(tmp_path):
    r, _ = run_all(tmp_path, "--check")
    assert "cells" in r.stdout
    assert not (tmp_path / "state").exists()


def test_run_all_resume_skips_done(tmp_path):
    r, log = run_all(tmp_path, "--only", "verify")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "state" / "stages" / "verify.done").exists()
    n = len(log.read_text().splitlines())
    r2, log2 = run_all(tmp_path, "--only", "verify")
    assert "skipped" in r2.stdout and len(log2.read_text().splitlines()) == n
    r3, log3 = run_all(tmp_path, "--only", "verify", "--force")
    assert len(log3.read_text().splitlines()) == n + 1


def test_alpasim_preflight_verdict():
    r = subprocess.run(["bash", os.path.join(H, "alpasim_preflight.sh")], capture_output=True, text=True)
    assert r.returncode in (0, 1)
    assert ("ALPASIM: GO" in r.stdout) == (r.returncode == 0) and "ALPASIM:" in r.stdout


def test_run_all_tunnel_default_and_no_tunnel(tmp_path):
    r, _ = run_all(tmp_path, "--check")
    assert "tunnels (default)" in r.stdout
    r2, _ = run_all(tmp_path, "--check", "--no-tunnel")
    assert "--no-tunnel" in r2.stdout
    d, _ = run_all(tmp_path, "--dry-run", "--reps", "1", "--only", "sd")
    assert "-L" in d.stdout and "addr=127.0.0.1" in d.stdout
    d2, _ = run_all(tmp_path, "--dry-run", "--reps", "1", "--only", "sd", "--no-tunnel")
    assert "addr=h " in d2.stdout and "-L" not in d2.stdout
