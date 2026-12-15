"""In-process micro-benchmark of the SimLingo model call on a real saved input (enabled with SL_BENCH=<step>).
Isolates why the model call is slower in the async harness: idle gaps, background GIL/CPU load,
torch threads, CPU affinity, GIL switch interval. Prints BENCH lines, then exits the process."""
import os, sys, time, threading, statistics as st
import numpy as np, torch

def nv():
    try:
        import pynvml
        pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(1)
        return (pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM), pynvml.nvmlDeviceGetPowerUsage(h) // 1000,
                pynvml.nvmlDeviceGetPerformanceState(h))
    except Exception as e:
        return (-1, -1, -1)

class BG(threading.Thread):
    """Mimics the harness main thread: 20 Hz tick, `work_ms` of GIL-holding python plus image-sized numpy work."""
    def __init__(self, work_ms, cores=None):
        super().__init__(daemon=True); self.work_ms, self.cores, self.stop = work_ms, cores, False
    def run(self):
        if self.cores: os.sched_setaffinity(0, self.cores)
        import cv2
        img = np.random.randint(0, 255, (512, 1024, 4), dtype=np.uint8)
        while not self.stop:
            t = time.perf_counter()
            cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
            while (time.perf_counter() - t) * 1e3 < self.work_ms:
                sum(i * i for i in range(2000))
            time.sleep(max(0.0, 0.05 - (time.perf_counter() - t)))

def prof(agent, mi):
    """Where do the embed and head stages go? Times extract_feature (ViT + mlp1), the LLM forward and the rest."""
    m = agent.model
    enc = m.vision_model.image_encoder.model
    acc = {"vit": [], "llm": []}
    def wrap(obj, name, key):
        f = getattr(obj, name)
        def g(*a, **k):
            torch.cuda.synchronize(); t0 = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize()
            acc[key].append((time.perf_counter() - t0) * 1e3); return r
        setattr(obj, name, g)
    wrap(enc, "extract_feature", "vit")
    wrap(m.language_model, "forward", "llm")
    tot, emb, hd = [], [], []
    for i in range(35):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(): m(mi)
        torch.cuda.synchronize()
        if i >= 8:
            tot.append((time.perf_counter() - t0) * 1e3); emb.append(m.stage["embed_ms"]); hd.append(m.stage["head_ms"])
    n = len(tot)
    print("PROF total %.1f embed %.1f head %.1f | vit(extract_feature) %.1f llm.forward %.1f | embed-vit (glue) %.1f head-llm (glue) %.1f" % (
        st.mean(tot), st.mean(emb), st.mean(hd), st.mean(acc["vit"][-n:]), st.mean(acc["llm"][-n:]),
        st.mean(emb) - st.mean(acc["vit"][-n:]), st.mean(hd) - st.mean(acc["llm"][-n:])), flush=True)
    os._exit(0)

def threadcost(agent, mi):
    """What does a brand-new OS thread pay on its first CUDA ops?"""
    import torch.nn.functional as F
    m = agent.model
    def probe(tag):
        out = {}
        def w():
            a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize()
            t0 = time.perf_counter(); (a @ a); torch.cuda.synchronize(); out["matmul"] = (time.perf_counter() - t0) * 1e3
            x = torch.randn(3, 3, 448, 448, device="cuda", dtype=torch.bfloat16); wt = torch.randn(1024, 3, 14, 14, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize()
            t0 = time.perf_counter(); F.conv2d(x, wt, stride=14); torch.cuda.synchronize(); out["conv"] = (time.perf_counter() - t0) * 1e3
            q = torch.randn(3, 16, 1025, 64, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize()
            t0 = time.perf_counter(); F.scaled_dot_product_attention(q, q, q); torch.cuda.synchronize(); out["sdpa"] = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            with torch.no_grad(): m(mi)
            torch.cuda.synchronize(); out["model_call"] = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            with torch.no_grad(): m(mi)
            torch.cuda.synchronize(); out["model_call_2nd"] = (time.perf_counter() - t0) * 1e3
        th = threading.Thread(target=w); th.start(); th.join()
        print("THREAD %s first-call ms: %s" % (tag, {k: round(v, 1) for k, v in out.items()}), flush=True)
    for i in range(4):
        probe("fresh thread %d" % i)
    os._exit(0)

def run(agent, mi):
    if os.environ.get("SL_PROF"):
        prof(agent, mi)
    if os.environ.get("SL_THREADCOST"):
        threadcost(agent, mi)
    m = agent.model
    base_aff = os.sched_getaffinity(0)
    def timed(n=40, gap=0.0, label=""):
        ts, em, hd = [], [], []
        c0 = nv()
        for i in range(n + 5):
            torch.cuda.synchronize(); t = time.perf_counter()
            with torch.no_grad(): m(mi)
            torch.cuda.synchronize()
            if i >= 5:
                ts.append((time.perf_counter() - t) * 1e3); em.append(m.stage['embed_ms']); hd.append(m.stage['head_ms'])
            if gap: time.sleep(gap)
        c1 = nv(); ts_s = sorted(ts)
        print("BENCH %-34s mean %6.1f p50 %6.1f p90 %6.1f p99 %6.1f | embed %5.1f head %5.1f | sm_clock %d MHz power %d W pstate %d | load1 %.1f"
              % (label, st.mean(ts), ts_s[len(ts) // 2], ts_s[int(.9 * len(ts))], ts_s[-1], st.mean(em), st.mean(hd), c1[0], c1[1], c1[2], os.getloadavg()[0]), flush=True)
        return st.mean(ts)
    print("BENCH torch_threads", torch.get_num_threads(), "switchinterval", sys.getswitchinterval(), "affinity", len(base_aff), "cores", flush=True)
    timed(label="baseline back-to-back")
    timed(label="baseline back-to-back (rep)")
    timed(gap=0.05, n=30, label="50 ms idle gap between calls")
    timed(gap=0.5, n=15, label="500 ms idle gap between calls")
    for w in (5, 15):
        bg = BG(w); bg.start(); time.sleep(0.2)
        timed(label="bg thread %d ms/tick" % w)
        for nt in (1, 4, 8):
            torch.set_num_threads(nt); timed(n=25, label="  bg %d ms, torch threads %d" % (w, nt))
        torch.set_num_threads(12)
        old = sys.getswitchinterval(); sys.setswitchinterval(5e-4); timed(n=25, label="  bg %d ms, switchinterval 0.5ms" % w); sys.setswitchinterval(old)
        cores = sorted(base_aff)
        os.sched_setaffinity(0, set(cores[:2])); timed(n=25, label="  bg %d ms, model pinned 2 cores" % w)
        os.sched_setaffinity(0, base_aff)
        bg.stop = True; time.sleep(0.2)
    # separate process-like isolation: bg pinned to its own core, model on others
    bg = BG(15, cores={sorted(base_aff)[-1]}); bg.start(); time.sleep(0.2)
    os.sched_setaffinity(0, set(sorted(base_aff)[:8])); timed(n=25, label="bg 15 ms on own core, model 8 cores")
    os.sched_setaffinity(0, base_aff); bg.stop = True
    # fresh OS thread per call (what the async harness does) versus the same thread
    def fresh(n=30, label=""):
        ts = []
        for i in range(n + 3):
            box = []
            def w():
                torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.no_grad(): m(mi)
                torch.cuda.synchronize(); box.append((time.perf_counter() - t0) * 1e3)
            th = threading.Thread(target=w); th.start(); th.join()
            if i >= 3: ts.append(box[0])
            time.sleep(0.02)
        s = sorted(ts); print("BENCH %-34s mean %6.1f p50 %6.1f p90 %6.1f p99 %6.1f" % (label, st.mean(ts), s[len(s)//2], s[int(.9*len(s))], s[-1]), flush=True)
    fresh(label="fresh thread per call")
    th_ = []
    def persistent():
        ts = []
        for i in range(33):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad(): m(mi)
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3); time.sleep(0.02)
        ts = ts[3:]; s = sorted(ts); print("BENCH %-34s mean %6.1f p50 %6.1f p90 %6.1f p99 %6.1f" % ("one non-main thread, reused", st.mean(ts), s[len(s)//2], s[int(.9*len(s))], s[-1]), flush=True)
    th = threading.Thread(target=persistent); th.start(); th.join()
    # scaling with GIL duty, and the same load in a separate PROCESS (no shared GIL)
    bg = BG(30); bg.start(); time.sleep(0.2); timed(n=25, label="bg thread 30 ms/tick"); bg.stop = True; time.sleep(0.2)
    import subprocess
    code = ("import time,numpy as np,cv2\nimg=np.random.randint(0,255,(512,1024,4),dtype=np.uint8)\n"
            "while True:\n t=time.perf_counter();cv2.cvtColor(img[:,:,:3],cv2.COLOR_BGR2RGB)\n"
            " while (time.perf_counter()-t)*1e3<%d: sum(i*i for i in range(2000))\n time.sleep(max(0.0,0.05-(time.perf_counter()-t)))\n")
    for w in (15, 30):
        pr = subprocess.Popen([sys.executable, "-c", code % w]); time.sleep(1.0)
        timed(n=25, label="bg PROCESS %d ms/tick" % w); pr.kill()
    print("BENCH done", flush=True)
    os._exit(0)
