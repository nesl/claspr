"""One-page queue status: per matrix runs done/total, ETA, lock holders, containers. Writes results/summaries/queue_status.md."""
import glob, os, subprocess, time, json, sys
from runners.paths import WT

W = WT
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "summaries", "queue_status.md")


def done(files, total):
    fs = sorted(files, key=os.path.getmtime)
    n = len(fs)
    if n > 1:
        rate = (os.path.getmtime(fs[-1]) - os.path.getmtime(fs[0])) / (n - 1)
    else:
        rate = 0.0
    eta = (total - n) * rate / 3600 if rate else float("nan")
    return n, rate / 60, eta


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def holders(lock):
    out = sh(f"fuser -v {lock} 2>&1 | tail -n +2")
    pids = [l.split()[-2] for l in out.splitlines() if l.split()[-2:-1] and l.split()[-2].isdigit()]
    names = []
    for p in pids:
        c = sh(f"ps -o args= -p {p} | cut -c1-90")
        if c:
            names.append(f"{p}: {c}")
    return names


def main():
    sweeps = sorted(glob.glob(f"{W}/sd/results/SD/sweep_*"))
    sd_files = [f for s in sweeps for f in glob.glob(s + "/SD_*/events.json")]
    rows = [
        ("1 SD reveal-gap sweep", done(sd_files, 176)),
        ("2 SC_stress", done(glob.glob(f"{W}/cc/results/SC/st_*/events.json"), 45)),
        ("3 Qwen7B decision", done(glob.glob(f"{W}/sb/results/SB/*qwen7b_dec*/summary.json"), 60)),
        ("6 rate5", done([f for f in glob.glob(f"{W}/sb/results/SB/*_rate/summary.json") if "_ph_" not in f], 120)),
    ]
    tot = {"1 SD reveal-gap sweep": 176, "2 SC_stress": 45, "3 Qwen7B decision": 60, "6 rate5": 120}
    lines = [f"# Queue status ({time.strftime('%Y-%m-%d %H:%M')} PST)", "",
             "| priority / matrix | done / total | min per run | ETA (h, own pace) |", "|---|---|---|---|"]
    for name, (n, r, e) in rows:
        lines.append(f"| {name} | {n} / {tot[name]} | {r:.1f} | {e:.1f} |")
    lines += ["", "A6000 lock holder: " + ("; ".join(holders('/tmp/claspr_a6000.lock')) or "none"),
              "Orin lock holder: " + ("; ".join(holders('/tmp/claspr_orin.lock')) or "none"),
              "Scheduler queue: " + (" ".join(sorted(os.listdir('/tmp/claspr_a6000_q'))) if os.path.isdir('/tmp/claspr_a6000_q') else "-"),
              "CARLA containers: " + (sh("docker ps --format '{{.Names}}' | grep claspr-carla | tr '\\n' ' '") or "none"),
              "GPU: " + sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\\n' ';'"),
              "Disk free: " + sh("df -h / | tail -1 | awk '{print $4}'")]
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
