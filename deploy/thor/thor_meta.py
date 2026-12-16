"""Add Thor facts to a finished SB run dir that used a persistent Thor service (run_meta.json -> "thor"), and apply the clock fix.
  python -m deploy.thor.thor_meta RUN_DIR --ssh USER@HOST [--rtt-n 10]
Same role as add_orin_meta in runners/orin/run_experiment_orin.py: the flash and Thor clocks are not synchronised, so e2e is
replaced by the model-based value of runners.orin.clockfix (idempotent)."""
import argparse
import json
import os
import re
import subprocess
import sys


def measure_rtt(host, n=10):
    try:
        o = subprocess.check_output(["ping", "-c", str(n), "-i", "0.2", host], text=True)
        m = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", o)
        return {"min": float(m.group(1)), "avg": float(m.group(2)), "max": float(m.group(3)), "mdev": float(m.group(4)), "n": n}
    except Exception as e:
        return {"error": str(e)}


def add_thor_meta(out, ssh, rtt_n=10):
    mp = os.path.join(out, "run_meta.json")
    meta = json.load(open(mp))
    host = ssh.split("@")[-1]
    try:
        plat = json.loads(subprocess.check_output(["ssh", ssh, "cd ${THOR_REPO:-~/claspr} && python3 deploy/thor/thor_lib.py platform 2>/dev/null || true"], text=True) or "null")
    except Exception:
        plat = None
    try:
        mode = subprocess.check_output(["ssh", ssh, "nvpmodel -q | tr '\\n' ' '"], text=True).strip()
    except Exception:
        mode = None
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from deploy.thor.summarize_tegra import summarize
        tg = summarize(open(os.path.join(out, "server.tegra")))
    except Exception as e:
        tg = {"error": str(e)}
    meta["thor"] = {"board": "NVIDIA Jetson AGX Thor", "power_mode": mode, "platform": plat, "tegrastats_server_run": tg,
                    "flash_thor_rtt_ms": measure_rtt(host, rtt_n),
                    "network_note": "real flash<->Thor LAN RTT is always present; NetWaggle delays (if --network is not none) come on top",
                    "server": "deploy/thor/service.py (persistent, TensorRT engine built on the Thor)"}
    meta["emulated"] = False
    json.dump(meta, open(mp, "w"), indent=1, default=str)
    from runners.orin.clockfix import fix
    meta["thor"]["clock_offset_ms"] = fix(out)
    json.dump(meta, open(mp, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ssh", required=True)
    ap.add_argument("--rtt-n", type=int, default=10)
    a = ap.parse_args()
    add_thor_meta(a.run_dir, a.ssh, a.rtt_n)
