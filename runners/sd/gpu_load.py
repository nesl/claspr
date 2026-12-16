"""Background GPU load generator for the SD `edge_contention` condition (runners/sd/conditions.py).

    python -m runners.sd.gpu_load --gpu 1 --seed 3 --log load.jsonl     (CUDA_DEVICE_ORDER=PCI_BUS_ID, started inside the A6000 lock)

Protocol (stdin lines): `go` starts the load, `stop` pauses it, `quit` (or EOF, or the parent dying) exits. It prints `ready` once the
device buffers exist. Load = bursts of fp32 matmuls of random length (seeded, uniform 0.5..1.5 x burst_ms) followed by an idle gap
so that the duty cycle is `duty`. Every state change is appended to --log as a json line {event, wall, burst_count}.
`--device cpu` (numpy) exists for the CPU unit tests only. The process never outlives its parent: it polls getppid().
"""
import argparse
import json
import os
import random
import select
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0, help="CUDA ordinal inside the visible set (callers set CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duty", type=float, default=0.9)
    ap.add_argument("--burst-ms", type=float, default=40.0)
    ap.add_argument("--size", type=int, default=6144)
    ap.add_argument("--log", required=True)
    a = ap.parse_args(argv)
    ppid = os.getppid()
    rng = random.Random(a.seed)
    if a.device == "cuda":
        import torch
        dev = torch.device("cuda", a.gpu)
        x = torch.randn(a.size, a.size, device=dev)
        y = torch.randn(a.size, a.size, device=dev)
        torch.cuda.synchronize(dev)

        def work(sec):
            t0 = time.time()
            n = 0
            while time.time() - t0 < sec:
                x.matmul(y)
                n += 1
                torch.cuda.synchronize(dev)
            return n
    else:
        import numpy as np
        x = np.random.RandomState(a.seed).randn(256, 256)

        def work(sec):
            t0 = time.time()
            n = 0
            while time.time() - t0 < sec:
                x @ x
                n += 1
            return n

    fh = open(a.log, "a")
    n_bursts = 0

    def log(ev):
        fh.write(json.dumps({"event": ev, "wall": time.time(), "bursts": n_bursts}) + "\n")
        fh.flush()

    print("ready", flush=True)
    log("ready")
    active = False
    while True:
        if os.getppid() != ppid:
            break
        timeout = 0.0 if active else 0.2
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        if r:
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip()
            if cmd == "go" and not active:
                active = True
                log("start")
            elif cmd == "stop" and active:
                active = False
                log("stop")
            elif cmd == "quit":
                break
        if active:
            burst = a.burst_ms * rng.uniform(0.5, 1.5) / 1000.0
            work(burst)
            n_bursts += 1
            if a.duty < 1.0:
                time.sleep(burst * (1.0 - a.duty) / a.duty)
    log("exit")


if __name__ == "__main__":
    main()
