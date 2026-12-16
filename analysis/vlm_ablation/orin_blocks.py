"""Drive ablation cells on the real Orin in lock-bounded blocks (run on flash, nohup).

  python -m analysis.vlm_ablation.orin_blocks --queue analysis/vlm_ablation/queue_orin.txt --raw RAW --until 06:30
Per block: stage weights (outside the lock), take runners/orinlock.sh for ONE ssh call of run_cell.py (budget 170 s,
<= ~3 min Orin time incl. model load), copy results back, sleep 60 s (the lock is free in between). A cell that
fails 3 times is skipped and logged. Queue lines: model|fmt|pixels|roi|quant (# = comment).
"""
import argparse
import datetime
import json
import os
import subprocess
import time

O = "nesl@172.17.13.100"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
HUB = "/mnt/ssd/claspr/claspr_hf/hub"
HF = {"qwen25vl_3b_bf16": "Qwen--Qwen2.5-VL-3B-Instruct", "qwen25vl_3b_awq": "Qwen--Qwen2.5-VL-3B-Instruct-AWQ",
      "qwen25vl_7b_bf16": "Qwen--Qwen2.5-VL-7B-Instruct", "qwen25vl_7b_awq": "Qwen--Qwen2.5-VL-7B-Instruct-AWQ",
      "qwen3vl_2b": "Qwen--Qwen3-VL-2B-Instruct", "florence2_base": "florence-community--Florence-2-base",
      "florence2_large": "florence-community--Florence-2-large", "smolvlm_256m": "HuggingFaceTB--SmolVLM-256M-Instruct",
      "smolvlm_500m": "HuggingFaceTB--SmolVLM-500M-Instruct", "smolvlm2_256m": "HuggingFaceTB--SmolVLM2-256M-Video-Instruct",
      "smolvlm2_500m": "HuggingFaceTB--SmolVLM2-500M-Video-Instruct", "internvl": "OpenGVLab--InternVL3-1B-hf",
      "moondream2": "vikhyatk--moondream2"}
SET = {"sc_perception": "sc", "sc_decision": "sc", "sa_perception": "sa"}


def log(msg):
    line = "%s  [vlm]  %s" % (time.strftime("%H:%M"), msg)
    print(line, flush=True)
    with open("/home/pragya/claspr/docs/internal/overnight_log.md", "a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=900):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def stage(cell):
    model, fmt, px, roi, quant = cell.split("|")
    key = model + "_" + quant if model.startswith("qwen25vl") else model
    d = HF[key]
    # keep my RAM-disk copies small (shared 61 GB unified memory): drop my other models when above 9 GB
    sh("ssh %s 'cd /dev/shm/claspr_vlm/hf/hub && [ $(du -sm . | cut -f1) -gt 9000 ] && for m in models--*; do [ $m != models--%s ] && rm -rf $m; done; true'" % (O, d))
    r = sh("ssh %s 'ls /dev/shm/claspr_vlm/hf/hub/models--%s >/dev/null 2>&1 && echo yes'" % (O, d))
    if "yes" not in r.stdout:
        sh("ssh %s 'df /dev/shm | tail -1'" % O)
        r = sh("rsync -a %s/models--%s %s:/dev/shm/claspr_vlm/hf/hub/" % (HUB, d, O), timeout=1800)
        if r.returncode:
            raise RuntimeError("stage failed " + r.stderr[:200])
        log("staged %s on Orin /dev/shm" % d)


def block(cell, budget):
    fmt = cell.split("|")[1]
    man = "analysis/vlm_ablation/manifest_%s.json" % SET.get(fmt, "sb")
    rc = ("cd ~/claspr_vlm/repo && source ~/claspr_vlm/env.sh && timeout 235 $CLASPR_PY -m analysis.vlm_ablation.run_cell "
          "--cell '%s' --manifest %s --frames-root ~/claspr_vlm/frames --out ~/claspr_vlm/res --budget-s %d --tier orin" % (cell, man, budget))
    t0 = time.time()
    r = subprocess.run(["bash", os.path.join(REPO, "runners/orinlock.sh"), "ssh", "-o", "BatchMode=yes", O, rc],
                       capture_output=True, text=True, timeout=400)
    return r, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--until", default="06:30")
    ap.add_argument("--budget", type=int, default=170)
    ap.add_argument("--gap", type=int, default=60)
    a = ap.parse_args()
    os.makedirs(a.raw, exist_ok=True)
    cells = [l.strip() for l in open(a.queue) if l.strip() and not l.startswith("#")]
    h, m = map(int, a.until.split(":"))
    now = datetime.datetime.now()
    end = now.replace(hour=h, minute=m, second=0)
    if end < now:
        end += datetime.timedelta(days=1)
    for cell in cells:
        fails = 0
        cid = cell.replace("|", "__")
        while datetime.datetime.now() < end:
            if os.path.exists("%s/%s.done" % (a.raw, cid)) or os.path.exists("%s/%s.na" % (a.raw, cid)):
                break
            try:
                stage(cell)
                sh("rsync -a --exclude __pycache__ %s/runners %s/analysis %s:claspr_vlm/repo/" % (REPO, REPO, O))
                r, dt = block(cell, a.budget)
            except Exception as e:
                r, dt = None, 0
                log("cell %s: exception %s" % (cell, str(e)[:150]))
            tail = (r.stdout.strip().splitlines() or [""])[-1] if r else ""
            sh("rsync -a %s:claspr_vlm/res/ %s/" % (O, a.raw))
            if r is None or r.returncode not in (0, 3):
                fails += 1
                log("cell %s: block failed rc=%s (%d/3) %s" % (cell, getattr(r, "returncode", None), fails,
                    ((r.stderr if r else "")[-200:]).replace("\n", " ")))
                if fails >= 3:
                    open("%s/%s.na" % (a.raw, cid), "w").write("failed 3 times")
                    log("DECISION: skip cell %s after 3 failed blocks" % cell)
                    break
            else:
                print("block %s %.0fs %s" % (cell, dt, tail), flush=True)
            time.sleep(a.gap)
    log("orin_blocks finished/stopped")


if __name__ == "__main__":
    main()
