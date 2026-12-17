"""6. Disk, GPU, containers, locks, repo hygiene: live state at build time."""
import os
import time

from runners.paths import SSD

from . import util_c as U

PY = os.path.expanduser("~/miniconda3/envs/claspr-core/bin/python")


def holders(lock):
    out = U.sh(f"fuser -v {lock} 2>&1 | tail -n +2")
    names = []
    for l in out.splitlines():
        parts = l.split()
        pid = next((p for p in parts if p.isdigit()), None)
        if pid:
            c = U.sh(f"ps -o args= -p {pid} | cut -c1-90")
            if c:
                names.append(f"{pid}: {c}")
    return names


def _df(path):
    o = U.sh("df -h " + path + " 2>/dev/null | tail -1")
    p = o.split()
    return f"{p[3]} free of {p[1]} ({p[4]} used)" if len(p) >= 5 else "n/a"


def tests_count():
    out = U.sh(f"cd {U.ROOT} && timeout 60 {PY} -m pytest --collect-only -q tests 2>&1 | tail -3", timeout=70)
    return out.splitlines()[-1] if out else "unknown"


def build(with_tests=True):
    root = U.ROOT
    gpu = U.sh("nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader")
    dock = U.sh("docker ps --format '{{.Names}} ({{.Status}})'")
    pyc = U.sh(f"git -C {root} ls-files | grep -c __pycache__") or "0"
    wts = U.sh(f"git -C {root} worktree list | wc -l")
    q = os.listdir("/tmp/claspr_a6000_q") if os.path.isdir("/tmp/claspr_a6000_q") else []
    lines = [
        f"State at {time.strftime('%Y-%m-%d %H:%M')} PST (live at build time).",
        "",
        f"- **Free disk**: `/` {_df('/')}, `$CLASPR_SSD` {_df(SSD)} (floor 40 GB on `/`).",
        f"- Disk `/`: {_df('/')} (floor 40 GB). `$CLASPR_SSD`: {_df(SSD)}.",
        "- GPUs (idx, name, util %, mem used, mem total, temp):",
    ]
    lines += [f"  - {g}" for g in gpu.splitlines()] or ["  - nvidia-smi unavailable"]
    lines += [
        "- Docker containers: " + (", ".join(dock.splitlines()) or "none"),
        "- A6000 lock holder: " + ("; ".join(holders("/tmp/claspr_a6000.lock")) or "none") + "; scheduler queue: " + (" ".join(sorted(q)) or "empty"),
        "- Orin lock holder: " + ("; ".join(holders("/tmp/claspr_orin.lock")) or "none"),
        f"- Tracked `__pycache__` files on main: {pyc}",
        f"- Git worktrees: {wts} (`git worktree list`); main HEAD: {U.sh(f'git -C {root} log --oneline -1')}",
        "- Test suite (collect only): " + (tests_count() if with_tests else "skipped"),
        "- Orin: root disk 2 to 3 GB free as of the last check (not re-queried here: the Orin is only touched under its lock).",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(build())
