"""Single strict-priority scheduler for the exclusive A6000 lock (/tmp/claspr_a6000.lock).

Usage: python -m runners.a6000_sched --prio N -- cmd args...
Same exclusion as `flock -x /tmp/claspr_a6000.lock cmd` (so legacy flock users still exclude us), but a
waiter of priority N only starts while no driver of a HIGHER priority (smaller number) is alive, and
waiters of equal priority are FIFO. No yields needed: the order is the scheduler's.

Tonight's table (2026-12-15/16, lead): 1 SD reveal-gap sweep, 2 SC_stress, 3 Qwen7B decision matrix,
4 Epona blocks, 5 VLA SimLingo matrix, 6 rate5 matrix, 7 everything else (vlm ablation). A priority is "alive" while a process whose command line matches
its pattern exists (the driver itself, not the single run).
"""
import argparse, fcntl, os, subprocess, sys, time

LOCK = "/tmp/claspr_a6000.lock"
QDIR = "/tmp/claspr_a6000_q"
# priority -> list of substrings that must ALL appear in a driver's command line
DRIVERS = {
    1: [["runners.sd.run_sweep"]],
    2: [["runners.sc.orchestrate", "stress"]],
    3: [["analysis.run_screen", "--matrix", "qwen7b"]],
    4: [["runners.wam"]],                                   # Epona planning-latency / delay-test blocks
    5: [["run_vla_matrix"]],                                # SimLingo VLA matrix (SB first, then SC_stress)
    6: [["analysis.run_screen", "--matrix", "rate5"]],      # rate5, paper-core cells first
}


def _cmdlines():
    out = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                out.append((int(pid), f.read().replace(b"\0", b" ").decode(errors="replace")))
        except OSError:
            pass
    return out


def higher_alive(prio, cmdlines=None):
    cmdlines = cmdlines if cmdlines is not None else _cmdlines()
    for p, pats in DRIVERS.items():
        if p >= prio:
            continue
        for pat in pats:
            for pid, cl in cmdlines:
                # ignore wrappers that merely carry the pattern in an exec-one JSON or our own scheduler line
                if "a6000_sched" in cl or "--exec-one" in cl:
                    continue
                if all(s in cl for s in pat):
                    return p
    return None


def _alive(pid):
    return os.path.exists(f"/proc/{pid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prio", type=int, default=7)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("no command")
    os.makedirs(QDIR, exist_ok=True)
    me = os.path.join(QDIR, f"{a.prio}-{int(time.time()*1000):016d}-{os.getpid()}")
    open(me, "w").write(" ".join(cmd)[:200])
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        while True:
            mine = (a.prio, os.path.basename(me).split("-")[1])
            ahead = False
            for n in os.listdir(QDIR):
                try:
                    pr, ts, pid = n.split("-")
                    pr = int(pr)
                except ValueError:
                    continue
                if not _alive(int(pid)):
                    try: os.remove(os.path.join(QDIR, n))
                    except OSError: pass
                    continue
                if (pr, ts) < mine:
                    ahead = True
            if not ahead and higher_alive(a.prio) is None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    pass
            time.sleep(a.poll)
        try: os.remove(me)
        except OSError: pass
        rc = subprocess.call(cmd)
    finally:
        try: os.remove(me)
        except OSError: pass
    sys.exit(rc)


if __name__ == "__main__":
    main()
