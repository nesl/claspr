"""Tests for deploy/thor (no GPU, no Thor, no network)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "deploy", "thor")
sys.path.insert(0, ROOT)
from deploy.thor import thor_lib  # noqa: E402
from deploy.thor import summarize_tegra as st  # noqa: E402

ORIN_LINE = ("12-15-2026 10:00:00 RAM 12000/62000MB (lfb 1x4MB) SWAP 0/31000MB (cached 0MB) CPU [10%@2201,5%@2201] EMC_FREQ 0%@3200 "
             "GR3D_FREQ 55%@[1300] cpu@45.5C tj@47.1C gpu@46.2C VDD_GPU_SOC 4000mW/4000mW VDD_CPU_CV 2000mW/2000mW VIN_SYS_5V0 5000mW/5000mW")
THOR_LINE = ("RAM 20000/125000MB (lfb 3x4MB) SWAP 0/0MB GR3D_FREQ 30%@[1575] cpu@50.0C gpu@48.0C soc0@44.5C tj@52.0C "
             "VDD_GPU 9000mW/9000mW VDD_CPU_SOC_MSS 3000mW/3000mW VDD_IN 40000mW/40000mW")


def run(cmd, env=None, timeout=60):
    e = dict(os.environ, **(env or {}))
    return subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True, timeout=timeout)


def test_parse_release_and_power_mode():
    r = thor_lib.parse_nv_tegra_release("# R38 (release), REVISION: 2.0, GCID: 1, BOARD: generic")
    assert r["l4t"] == "38.2.0" and r["jetpack"] == "7.x"
    assert thor_lib.parse_nv_tegra_release("# R36 (release), REVISION: 5.0, x")["jetpack"] == "6.x"
    assert thor_lib.parse_nv_tegra_release("garbage") == {}
    pm = thor_lib.parse_nvpmodel("NV Power Mode: MAXN\n0\n")
    assert pm == {"name": "MAXN", "id": 0} and thor_lib.is_maxn(pm)
    assert not thor_lib.is_maxn({"name": "30W"})
    assert thor_lib.parse_nvcc("Cuda compilation tools, release 13.0, V13.0.48")["release"] == "13.0"


def test_disk_check_rejects_tmpfs_and_small(tmp_path):
    ok, msg = thor_lib.check_disk(str(tmp_path / "x" / "y"), 0.001)
    assert ok, msg
    ok, msg = thor_lib.check_disk(str(tmp_path), 10 ** 6)
    assert not ok and "need >=" in msg
    if os.path.isdir("/dev/shm") and thor_lib.mount_fstype("/dev/shm") == "tmpfs":
        ok, msg = thor_lib.check_disk("/dev/shm/claspr_thor", 0.001)
        assert not ok and "RAM" in msg


def test_sidecar(tmp_path):
    e = tmp_path / "a.engine"
    e.write_bytes(b"x" * 10)
    m = thor_lib.write_sidecar(str(e), tensorrt="10.99", fp16=True)
    assert json.load(open(str(e) + ".meta.json"))["tensorrt"] == "10.99" and m["engine_bytes"] == 10


def test_tegra_summary_orin_and_thor_formats():
    s = st.summarize([ORIN_LINE, ORIN_LINE], ["1300500000", "1300500000"])
    assert s["gpu_temp_c"]["mean"] == 46.2 and s["gr3d_pct"]["mean"] == 55 and s["ram_mb"]["mean"] == 12000
    assert s["power_sum_mw"]["mean"] == 11000 and s["power_total_mw"] is None and s["gpu_mhz"]["mean"] == 1300.5
    t = st.summarize([THOR_LINE])
    assert t["soc0_temp_c"]["max"] == 44.5 and t["power_total_mw"]["mean"] == 40000 and t["ram_total_mb"] == 125000
    assert "VDD_GPU" in t["rails_mw"]
    assert st.summarize(["nothing useful here"])["n_samples"] == 0


def test_engine_naming_and_currency(tmp_path):
    from deploy.thor import build_engine as be
    imgsz, dst = be.target(str(tmp_path), "yolo11m", "960")
    assert imgsz == [544, 960] and dst.endswith("yolo11m_fp16_thor_960.engine")
    assert be.target(str(tmp_path), "yolo11n", "640")[1].endswith("yolo11n_fp16_thor.engine")
    assert not be.is_current(dst, "10.13")
    open(dst, "wb").write(b"e")
    thor_lib.write_sidecar(dst, tensorrt="10.13")
    assert be.is_current(dst, "10.13") and not be.is_current(dst, "11.0")      # TensorRT change -> rebuild


def test_backend_names():
    pytest.importorskip("cv2")
    from deploy.thor import backends as tb
    from runners.fm import backends as B
    be = B.make_backend("yolo11m_trt960")
    assert type(be).__name__ == "YoloThor" and be.kind == "trt960" and be.base == "yolo11m"
    assert tb.engine_path("yolo11n", "trt", "/m").endswith("/m/yolo11n_fp16_thor.engine")
    assert B.make_backend("yolo11n_pt16").kind == "pt16"
    assert B.make_backend("simlingo_action").mode == "action"
    assert B.make_backend("gdino_tiny").name == "gdino_tiny"
    assert B.make_backend("qwen7b_decision").size == "7B" and os.environ.get("CLASPR_QWEN_GPU_MEM")
    with pytest.raises(FileNotFoundError):
        tb.YoloThor("n", "nonexistent_base", "trt").load()      # engines are never fetched or copied: missing means build it on the Thor


def test_make_summary_parity_and_latency_files(tmp_path):
    pd = pytest.importorskip("pandas")
    from deploy.thor import make_summary as ms
    dets = json.dumps([{"cls": "car", "conf": 0.9, "x1": 10, "y1": 10, "x2": 50, "y2": 50}])
    shifted = json.dumps([{"cls": "car", "conf": 0.8, "x1": 12, "y1": 10, "x2": 52, "y2": 50}])

    def table(path, d, lat):
        rows = [{"tag": "cloud", "phase": "acc", "cap_idx": 0, "wall_ms": 5.0, "detections": d}]
        rows += [{"tag": "lat", "phase": "lat", "cap_idx": i, "wall_ms": lat + i, "detections": "[]"} for i in range(3)]
        pd.DataFrame(rows).to_csv(path, index=False)
    table(tmp_path / "fl.csv", dets, 10)
    table(tmp_path / "th.csv", shifted, 20)
    p = ms.parity(str(tmp_path / "fl.csv"), str(tmp_path / "th.csv"))
    assert p["parity_match_rate"] == 1.0 and p["parity_frames"] == 1
    raw, an, out, lat = (tmp_path / n for n in ("raw", "an", "out", "lat"))
    for d in (raw / "yolo11m_trt960", an, out, lat):
        d.mkdir(parents=True)
    table(raw / "yolo11m_trt960" / "all_yolo11m_trt960.csv", shifted, 20)
    json.dump({"torch_peak_alloc_mb": 33.0, "engine_meta": {"tensorrt": "10.13"}}, open(raw / "yolo11m_trt960" / "all_yolo11m_trt960.json", "w"))
    json.dump(st.summarize([THOR_LINE]), open(raw / "yolo11m_trt960" / "load_summary.json", "w"))
    json.dump(st.summarize([THOR_LINE.replace("40000mW", "20000mW")]), open(raw / "yolo11m_trt960" / "idle_summary.json", "w"))
    pd.DataFrame([{"rung": "yolo11m_trt960", "n_lat": 3, "total_p50_ms": 21.0, "total_p90_ms": 22.0, "total_p95_ms": 22.0, "total_p99_ms": 22.0}]).to_csv(an / "profiling_rungs.csv", index=False)
    pd.DataFrame([{"rung": "yolo11m", "total_p50_ms": 7.0}]).to_csv(out / "profiling_rungs.csv", index=False)
    (tmp_path / "fr").mkdir()
    (tmp_path / "fl.csv").rename(tmp_path / "fr" / "all_yolo11m.csv")
    ms.main(["--raw", str(raw), "--analysis", str(an), "--out", str(out), "--latency-dir", str(lat), "--flash-raw", str(tmp_path / "fr")])
    assert open(lat / "thor_yolo11m_trt960_ms.txt").read().split() == ["20.000", "21.000", "22.000"]
    row = pd.read_csv(out / "thor_profiling.csv").iloc[0]
    assert row.tensorrt == 10.13 and row.parity_match_rate == 1.0 and row.ratio_p50_thor_over_flash == 3.0
    assert row.power_total_mean_w == 40.0 and row.idle_power_total_mean_w == 20.0
    assert "Thor" in open(out / "thor_profiling.md").read()


def test_sd_profile_thor_csv_optional(tmp_path):
    from runners.sd.profile import ProfileSource
    (tmp_path / "profiling_rungs.csv").write_text("rung,total_p50_ms,total_p90_ms\nyolo11m,7.0,8.0\n")
    pl = {"edge_a6000": {"source": "a6000"}, "device_thor": {"source": "thor", "rung_map": {"yolo11m_trt960": "yolo11m", "yolo11m_trt": None}}}
    base = ProfileSource.from_dir(str(tmp_path), {"edge_a6000": {"source": "a6000"}})
    a = ProfileSource.from_dir(str(tmp_path), pl)
    assert a.placement_source["device_thor"] == "unavailable" and a.get("yolo11m", "device_thor") is None
    assert a.profiles == base.profiles and a.loaded == base.loaded                        # absence of the csv changes nothing
    (tmp_path / "thor_profiling.csv").write_text("rung,total_p50_ms,total_p90_ms\nyolo11m_trt960,15.0,16.0\nyolo11m_trt,12.0,13.0\n")
    b = ProfileSource.from_dir(str(tmp_path), pl)
    p = b.get("yolo11m", "device_thor")
    assert p and p.lat_p50_ms == 15.0 and p.lat_p90_ms == 16.0 and b.placement_source["device_thor"] == "measured_thor"
    assert b.get("yolo11m", "edge_a6000").lat_p50_ms == 7.0 and b.get("yolo11m_trt", "device_thor") is None


def test_tiers_and_sd_yaml_have_thor():
    yaml = pytest.importorskip("yaml")
    t = yaml.safe_load(open(os.path.join(ROOT, "configs/tiers.yaml")))["tiers"]
    assert "device_thor" in t and "device_thor_real" in t and t["device_thor"]["enabled"] is False
    sd = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/SD.yaml")))
    assert sd["decision_table"]["placements"]["device_thor"]["source"] == "thor"


def test_sd_table_unchanged_without_thor_csv():
    pytest.importorskip("yaml")
    from runners.sd.table import DecisionTable
    summ = os.path.join(ROOT, "results", "summaries")
    if not os.path.exists(os.path.join(summ, "profiling_rungs.csv")) or os.path.exists(os.path.join(summ, "thor_profiling.csv")):
        pytest.skip("needs the committed summaries and no thor csv")
    tab = DecisionTable.from_yaml(os.path.join(ROOT, "configs/scenarios/SD.yaml"), summ)
    assert tab.profiles.placement_source["device_thor"] == "unavailable"
    assert not [k for k in tab.profiles.profiles if k[1] == "device_thor"]


def test_setup_dry_run_and_stop_conditions(tmp_path):
    env = {"THOR_HOME": str(tmp_path / "h"), "THOR_ALLOW_NON_THOR": "1", "THOR_MIN_FREE_GB": "0.001"}
    r = run(["bash", T + "/setup.sh", "--dry-run"], env)
    assert r.returncode == 0, r.stderr
    for stage in ("[preflight]", "[env]", "[models]", "[engines]", "[services]", "[verify]"):
        assert stage in r.stdout
    assert "yolo11m_fp16_thor_960.engine" in r.stdout and not (tmp_path / "h").exists()
    # 80 GB persistent disk requirement: STOP with a clear message, installs nothing
    r = run(["bash", T + "/setup.sh", "--stage", "preflight"], dict(env, THOR_MIN_FREE_GB="100000000"))
    assert r.returncode != 0 and "STOP" in r.stdout + r.stderr and "need >=" in r.stdout + r.stderr
    r = run(["bash", T + "/setup.sh", "--stage", "nonsense"], env)
    assert r.returncode != 0
    r = run(["bash", T + "/setup.sh", "--check", "--stage", "engines"], env)
    assert r.returncode == 0 and "--check [engines]: not done" in r.stdout


def test_svc_list_and_dry_start(tmp_path):
    env = {"THOR_HOME": str(tmp_path / "h")}
    r = run(["bash", T + "/svc.sh", "list"], env)
    for rung in ("yolo11m_trt960", "yoloworld_x", "gdino_tiny", "gdino_base", "qwen3b_decision", "qwen7b_decision", "simlingo_action"):
        assert rung in r.stdout
    ports = [l.split()[1] for l in r.stdout.splitlines() if l.strip()]
    assert len(ports) == len(set(ports)) and not {"10500", "10510", "10512"} & set(ports)
    r = run(["bash", T + "/svc.sh", "--dry-run", "start", "qwen3b_decision"], env)
    assert "deploy.thor.service --model qwen3b_decision --port 10607" in r.stdout and "VLLM_ENABLE_V1_MULTIPROCESSING=0" in r.stdout
    assert run(["bash", T + "/svc.sh", "--dry-run", "start", "nope"], env).returncode != 0


def test_thorlock_serialises(tmp_path):
    lock = str(tmp_path / "l.lock")
    p = subprocess.Popen(["bash", T + "/thorlock.sh", "sleep", "1.5"], env=dict(os.environ, THOR_LOCK=lock))
    import time
    time.sleep(0.4)
    t0 = time.time()
    subprocess.run(["bash", T + "/thorlock.sh", "true"], env=dict(os.environ, THOR_LOCK=lock), check=True)
    assert time.time() - t0 > 0.8
    p.wait()


def test_profile_and_sb_device_dry_run(tmp_path):
    env = {"THOR_HOME": str(tmp_path / "h")}
    r = run(["bash", T + "/profile.sh", "--dry-run", "--rungs", "yolo11m_trt960,qwen3b_decision"], env)
    assert r.returncode == 0 and "profile_thor --model yolo11m_trt960" in r.stdout and "FLASHINFER_DISABLE_VERSION_CHECK=1" in r.stdout
    assert not (tmp_path / "h" / "results").exists()
    r = run(["bash", T + "/sb_device.sh", "--thor", "u@127.0.0.1", "--dry-run", "--reps", "3", "--rungs", "gdino_tiny", "--out-root", str(tmp_path / "o")], env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("--framing jpeg") == 3 and "--trigger time_window_rate" in r.stdout and "--tier device_thor_real" in r.stdout
    assert "--label device_thor" in r.stdout and "thorlock.sh" in r.stdout and "--server-port 10605" in r.stdout


def test_profile_fake_tegrastats_end_to_end(tmp_path):
    """sampler.sh with a fake tegrastats writes the logs the summary needs (Orin/Thor independent)."""
    fake = tmp_path / "tegrastats"
    fake.write_text("#!/bin/bash\nwhile true; do echo '%s' >> \"${@: -1}\"; sleep 0.1; done\n" % THOR_LINE)
    fake.chmod(0o755)
    p = subprocess.Popen(["bash", T + "/sampler.sh", str(tmp_path / "load")], env=dict(os.environ, TEGRASTATS=str(fake)))
    import time
    time.sleep(1.0)
    p.terminate()
    p.wait()
    subprocess.call(["pkill", "-f", str(fake)])
    s = st.summarize(open(str(tmp_path / "load.tegra")))
    assert s["n_samples"] >= 3 and s["power_total_mw"]["mean"] == 40000


def test_repo_hygiene():
    bad = ("cla" + "ude", "anthro" + "pic", "co-auth" + "ored")
    for dp, _, fs in os.walk(T):
        for f in fs:
            if f.endswith((".pyc",)):
                continue
            txt = open(os.path.join(dp, f), errors="ignore").read().lower()
            assert not any(b in txt for b in bad), f
    assert not [f for f in os.listdir(T) if f.endswith(".engine") or f.endswith(".pt")]
