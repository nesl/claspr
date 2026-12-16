"""SD timed episodes: arbiter versus baselines, N reps each. See docs/sd_design.md section 11 (protocol).

Live (CARLA Town01 on --carla-port, edge servers started here, device = Orin service on :10500 started by the
orin agent's svc.sh, `--orin-host`):
    flock -x /tmp/claspr_a6000.lock python -m runners.sd.run_batch --live --net wifi --reps 3 --carla-port 2600
Validation without GPU/CARLA/Orin (kinematic env, fake backends with rung-dependent detection range):
    python -m runners.sd.run_batch --fake --reps 1 --out-root /tmp/sd_fake
Episodes are ordered rep-major with the policy order rotated per rep so slow drift (thermal, load) hits all policies alike.
"""
import argparse
import contextlib
import csv
import fcntl
import json
import os
import subprocess
import sys
import time

import numpy as np

from runners.sd.backends import FakeBackend, TcpBackend
from runners.sd.build import ROOT, build_arbiter, fake_factory, load_cfg
from runners.sd.driver import KinEnv, bumper_gap
from runners.sd.loop import run_loop
from runners.sd.metrics import episode_metrics
from runners.sd.policies import make_policy, uses_orin
from runners.paths import ORIN_HOST, ORIN_USER
from runners.sd.resources import collect, write as write_resources
from runners.trigger import Trigger

POLICIES = ["arbiter", "always_edge", "always_device", "static_phase"]
TARGET_RANGE_M = {"yolo11n": 20.0, "yolo11m": 30.0, "yolo11x": 30.0, "yoloworld": 40.0, "gdino_tiny": 60.0}   # fake: person-like r50 (phantom_brake.md)
DET_RANGE_M = {"yolo11n": 70.0, "yolo11m": 85.0, "yolo11x": 95.0, "yoloworld": 100.0, "gdino_tiny": 150.0}


@contextlib.contextmanager
def a6000_sched(prio):
    """Hold the A6000 through the strict-priority scheduler (runners/a6000_sched.py): a child scheduler process takes the
    lock when it is our turn, prints `held`, and keeps it until we close its stdin."""
    child = subprocess.Popen([sys.executable, "-m", "runners.a6000_sched", "--prio", str(prio), "--", "bash", "-c",
                              "echo held; cat >/dev/null"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    try:
        line = child.stdout.readline()
        assert line.strip() == "held", "scheduler exited before granting the lock"
        print("a6000 granted after %.0f s" % (time.time() - t0), flush=True)
        yield
    finally:
        try:
            child.stdin.close()
        except Exception:
            pass
        child.wait(timeout=60)


@contextlib.contextmanager
def a6000_lock(enabled, path="/tmp/claspr_a6000.lock", prio=None):
    if enabled and prio is not None and path == "/tmp/claspr_a6000.lock":
        with a6000_sched(prio):
            yield
        return
    """Exclusive lock (same file as `flock -x /tmp/claspr_a6000.lock`), held per episode / per server start."""
    if not enabled:
        yield
        return
    fh = open(path, "w")
    t0 = time.time()
    fcntl.flock(fh, fcntl.LOCK_EX)
    print("lock acquired after %.0f s" % (time.time() - t0), flush=True)
    try:
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def git_info():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT] + list(a), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {"hash": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


def episode_order(policies, reps):
    out = []
    for r in range(reps):
        k = r % len(policies)
        for p in policies[k:] + policies[:k]:
            out.append((p, r + 1))
    return out


def load_trace(cfg_net, name):
    prof = cfg_net["profiles"][name]
    if not prof.get("trace"):
        return None
    return [float(x) for x in open(os.path.join(ROOT, "configs", prof["trace"])).read().split()]


def start_edge_servers(live, out_root):
    procs, ready = [], []
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(live.get("gpu", 1)), PYTHONPATH=ROOT)
    for rung, port in live["edge_servers"].items():
        d = os.path.join(out_root, "servers", rung)
        os.makedirs(d, exist_ok=True)
        py = os.path.expanduser(live.get("python", {}).get(rung, sys.executable))
        env = dict(env, PYTHONNOUSERSITE="1") if rung in live.get("python", {}) else env
        procs.append(subprocess.Popen([py, "-m", "runners.sd.server", "--model", rung, "--port", str(port), "--out-dir", d,
                                       "--warmup", "10"], env=env, cwd=ROOT,
                                      stdout=open(os.path.join(d, "server.log"), "w"), stderr=subprocess.STDOUT))
        ready.append(os.path.join(d, "ready"))
    t0 = time.time()
    while time.time() - t0 < 600 and not all(os.path.exists(r) for r in ready):
        if any(p.poll() is not None for p in procs):
            for p in procs:
                if p.poll() is None:
                    p.terminate()           # do not leave the healthy servers holding their ports
            raise SystemExit("an edge server exited early, see %s/servers/*/server.log" % out_root)
        time.sleep(1.0)
    if not all(os.path.exists(r) for r in ready):
        for p in procs:
            p.terminate()
        raise SystemExit("edge servers not ready")
    return procs


ORIN_POLICIES = ("arbiter", "arbiter_v0", "arbiter_emp", "always_device", "oracle", "rule_filled")     # policies that can connect to the real Orin


def cfg_reveal(cfg):
    for p_ in cfg["phases"]:
        if p_["name"] == "obstacle":
            return p_["obstacle"].get("reveal_gap_m")


ORIN_SSH = ["ssh", "-o", "BatchMode=yes", ORIN_USER + "@%s"]
ORIN_SVC = "bash ~/claspr/repo/runners/orin/svc.sh "


def _port_open(host, port):
    import socket
    try:
        socket.create_connection((host, port), timeout=2.0).close()
        return True
    except OSError:
        return False


def _wait_port(host, port, want_open, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _port_open(host, port) == want_open:
            return True
        time.sleep(1.0)
    return False


@contextlib.contextmanager
def orin_service(host, port=10500, timeout=240.0, svc="yolo11m_trt", fetch_to=None):
    """Start the Orin yolo11m TRT service (svc.sh) for this episode and stop it afterwards (called with the Orin lock held).
    Waits for the previous instance to release the port first (a lingering old process makes the new one fail to bind) and
    requires the port to stay open for 3 s after it first answers."""
    ssh = [x % host if "%s" in x else x for x in ORIN_SSH]
    if not _wait_port(host, port, False, 60.0):
        subprocess.call(ssh + [ORIN_SVC + "stop %s x" % svc], stdout=subprocess.DEVNULL)
        _wait_port(host, port, False, 30.0)
    t0 = time.time()
    try:
        for attempt in range(3):
            subprocess.call(ssh + [ORIN_SVC + "start %s %d --trigger frames_3 --k 1000000" % (svc, port)], stdout=subprocess.DEVNULL)
            if _wait_port(host, port, True, timeout):
                time.sleep(3.0)
                if _port_open(host, port):
                    break
            subprocess.call(ssh + [ORIN_SVC + "stop %s x" % svc], stdout=subprocess.DEVNULL)
            _wait_port(host, port, False, 30.0)
        else:
            raise RuntimeError("Orin service did not come up")
        print("orin service up after %.0f s" % (time.time() - t0), flush=True)
        yield
    finally:
        subprocess.call(ssh + [ORIN_SVC + "stop %s x" % svc], stdout=subprocess.DEVNULL)
        _wait_port(host, port, False, 30.0)
        if fetch_to:
            fetch_tegra(host, svc, fetch_to)


def fetch_tegra(host, svc, dest_dir):
    """Read-only copy of the tegrastats file of the service's current run (ssh cat current_run + scp server.tegra)."""
    try:
        ssh = [x % host if "%s" in x else x for x in ORIN_SSH]
        run = subprocess.check_output(ssh + ["cat ~/claspr/state/%s/current_run" % svc], text=True, timeout=30).strip()
        os.makedirs(dest_dir, exist_ok=True)
        subprocess.check_call(["scp", "-q", "-o", "BatchMode=yes", "%s@%s:%s/server.tegra" % (ORIN_USER, host, run),
                               os.path.join(dest_dir, "orin_server.tegra")], timeout=60)
    except Exception as e:
        print("tegra fetch failed: %r" % e, flush=True)


@contextlib.contextmanager
def episode_locks(pol, a, orin=None, out=None, svc=("yolo11m_trt", 10500)):
    """Orin lock first (only for policies that can use the real Orin), then the A6000 lock; both for this episode only.
    orin: override of the "policy can use the Orin" decision (default: pol in ORIN_POLICIES); out: episode dir for the tegra copy."""
    with contextlib.ExitStack() as st:
        if getattr(a, "orin_lock", False) and (pol in ORIN_POLICIES if orin is None else orin):
            st.enter_context(a6000_lock(True, "/tmp/claspr_orin.lock"))
            if getattr(a, "orin_service", False):
                st.enter_context(orin_service(a.orin_host, port=svc[1], svc=svc[0], fetch_to=out))
        st.enter_context(a6000_lock(a.lock_per_episode, prio=getattr(a, "sched_prio", None)))
        yield


def run_episode(cfg, a, trace, batch, ep, pol, rep, net=None, tag=""):
    """One episode of policy `pol` (a: namespace with live, fake, framing, ...). Returns the metrics dict."""
    tcfg = cfg["timed"]
    net = net or a.net
    run_id = "SD_%s_%s%s_rep%d" % (pol, net, tag, rep)
    out = os.path.join(batch, run_id)
    os.makedirs(out, exist_ok=True)
    from runners.sd import conditions
    bnet = conditions.base_net(net)            # edge_contention / fog run on the wifi profile
    policy = make_policy(pol, cfg, condition=bnet)
    uses_orin_ = uses_orin(pol, cfg, bnet)
    dyn = net == "dynamic"
    emu = obs_ = None
    if dyn:
        import yaml
        from runners.sd.netsched import NetEmulator, NetObserver, NetSchedule, load_traces
        from runners.sd.network import NetworkState
        ncfg_ = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
        segs = cfg["network_conditions"]["dynamic"]
        names = sorted({sg["net"] for sg in segs})
        emu = NetEmulator(load_traces(ncfg_, os.path.join(ROOT, "configs"), names), NetSchedule(segs), seed=ep)
        states = {n: NetworkState.from_config(n, ncfg_, os.path.join(ROOT, "configs")) for n in names}
        obs_ = NetObserver(states[segs[0]["net"]], states, **cfg["network_conditions"].get("observer", {}))
    box = {}
    cond = None
    if conditions.is_condition(net):
        base_ms = None

        def base_ms(rung, pl):                  # nominal server processing time of the rung (profile table), set below
            p_ = box["table"].profiles.get(rung, pl) if "table" in box else None
            return p_.lat_p50_ms if p_ else None
        cond = conditions.make_condition(net, cfg, seed=ep, out_dir=out, live=bool(a.live), baseline_ms=base_ms)
    if a.fake:
        env = KinEnv(cfg)
        env.reset()

        def detect_fn_for(rung):
            def fn(frame, meta):
                g = bumper_gap(env.ego_y, env.obstacle, "obstacle") if env.obstacle is not None else None
                if env.leader is not None and env.ego_y - env.leader[0] < 60.0:     # the followed leader is detected too
                    return [{"cls": "car", "conf": 0.9, "x1": 350.0, "y1": 250.0, "x2": 450.0, "y2": 330.0}]
                if env.target is not None and 0 < env.ego_y - env.target[0] < TARGET_RANGE_M.get(rung, 30.0):
                    return [{"cls": "bicycle", "conf": 0.9, "x1": 350.0, "y1": 250.0, "x2": 380.0, "y2": 300.0}]
                if g is not None and 0 < g < DET_RANGE_M.get(rung, 80.0) * (cond.visibility() if cond else 1.0):
                    return [{"cls": "car", "conf": 0.9, "x1": 350.0, "y1": 250.0, "x2": 450.0, "y2": 330.0}]
                return []
            return fn

        def make_factory(table):
            base = fake_factory(table, tcfg["fake"]["load_scale"], seed=ep)

            def f(key):
                b = base(key)
                b.detect_fn = detect_fn_for(key.split("@")[0])
                from runners.sd.network import NetworkState
                import yaml as _y
                nm = "wifi" if dyn else bnet
                ns = NetworkState.from_config(nm, _y.safe_load(open(os.path.join(ROOT, "configs", "network.yaml"))), os.path.join(ROOT, "configs"))
                pred = table.predict_ms(*key.split("@"), ns)
                if pred is not None:
                    b.base_ms, b.jitter_ms = pred, 0.0        # fake: end-to-end latency of the choice (profile p90 + RTT p90 + overhead)
                return b
            return f
    else:
        from runners.sd.run_sd import CarlaEnv
        env = CarlaEnv(cfg, a.carla_host, a.carla_port)
        live = tcfg["live"]

        def make_factory(table):
            def f(key):
                rung, pl = key.split("@")
                pcfg = live["placements"][pl]
                port = (live.get("orin_services", {}).get(rung, [None, pcfg["port"]])[1] if pcfg.get("host") == "orin"
                        else live["edge_servers"][rung])
                host = a.orin_host if pcfg.get("host") == "orin" else (getattr(a, "edge_host", None) or "127.0.0.1")
                p = table.profiles.get(rung, pl)
                warm = [np.full((cfg["camera"]["height"], cfg["camera"]["width"], 3), 114, np.uint8)] * 3
                return TcpBackend(key, host=host, port=port, warmup_frames=warm, framing=a.framing,
                                  min_load_ms=(p.load_ms if p else 0.0) * live.get("load_scale", 1.0),
                                  delay_trace=_trace_for(pcfg, trace, cfg), seed=ep,
                                  delay_source=emu if (dyn and pcfg.get("emulate_net") is True) else None)
            return f
    tov = dict(tcfg["table"])
    if a.no_device:
        tov["placements"] = {k: dict(v, enabled=False) if k == "device_orin" else v for k, v in tov["placements"].items()}
    arb, table = build_arbiter(cfg, a.summaries, "wifi" if dyn else bnet, factory=lambda k: None, out_dir=out,
                               table_overrides=tov, policy=policy,
                               extra_meta={"timed": bool(a.live and not a.no_timed), "policy": pol, "rep": rep,
                                           "framing": a.framing if a.live else "n/a",
                                           "mode": "live" if a.live else "fake", "trigger": a.trigger or "time_window",
                                           "reveal_gap_m": cfg_reveal(cfg), "scene": cfg.get("scene_name", "classic"),
                                           "net_condition": net})
    arb.mgr.factory = make_factory(table)
    box["table"] = table
    meta = {"policy": pol, "rep": rep, "net": net, "timed": bool(a.live and not a.no_timed),
            "mode": "live" if a.live else "fake", "git": git_info(), "framing": a.framing if a.live else "n/a",
            "perception": "served detections trigger the brake; in-lane gap for the phase detector is ground truth",
            "t_start": time.time(), "trigger": a.trigger or "time_window", "reveal_gap_m": cfg_reveal(cfg),
            "scene": cfg.get("scene_name", "classic")}
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
    svc = ("yolo11m_trt", 10500)
    if uses_orin_ and a.live and pol == "best_single_static":
        sv = cfg["timed"]["live"].get("orin_services", {}).get(policy.rung)
        svc = tuple(sv) if sv else svc
    try:
        with episode_locks(pol, a, orin=uses_orin_, out=out, svc=svc):
            try:
                meta["t_lock"] = time.time()
                env.reset()
                if cond is not None:
                    cond.start_episode()          # edge_contention: load process spawned (idle) inside the A6000 lock
                arb.warm_start(0.0)
                rows_, ev_ = run_loop(cfg, env, arb, out, dt=0.1, realtime=a.live, coupled=True,
                                      trigger=Trigger(a.trigger, 2, 0.5) if a.trigger else None,
                                      net_emu=emu, net_obs=obs_, cond=cond)
                res = collect(arb.mgr, table)
                write_resources(out, res)
            finally:
                if cond is not None:
                    cond.close()                  # load generator dead before the lock is released
    finally:
        arb.mgr.close()
        if a.live:
            env.close()
    m = episode_metrics(out)
    m.update({"policy": pol, "rep": rep, "net": net, "run_id": run_id})
    m.update(extra_metrics(out, res, rows_))
    if cond is not None:
        m.update(_cond_columns(conditions.write_condition(out, cond), rows_))
    return m, run_id


def _cond_columns(s, rows):
    """Scalar summary columns of a condition (full record: <episode>/condition.json and run_meta.json)."""
    keys = ("cond", "load_start_t", "load_stop_t", "edge_n_pre", "edge_n_during", "edge_proc_ms_pre", "edge_proc_ms_during",
            "edge_proc_rise_ms", "fog_start_t", "fog_max_density")
    return {k: s[k] for k in keys if k in s}


def _trace_for(pcfg, trace, cfg):
    """Delay trace of a placement: the episode network for the edge, the public_cloud trace for the cloud placement."""
    e = pcfg.get("emulate_net")
    if not e:
        return None
    if e == "public_cloud":
        import yaml
        from runners.sd.netsched import load_traces
        ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
        return load_traces(ncfg, os.path.join(ROOT, "configs"), ["public_cloud"])["public_cloud"]
    return trace


def extra_metrics(out, res, rows):
    """Additive columns: per-phase scores (when the scene logs them) and resource use (resources.json, Orin energy)."""
    from runners import sd as _  # noqa: F401
    from runners.sd import orin_energy
    from runners.sd.scoring import phase_scores
    m = {}
    try:
        m.update(phase_scores(out))
    except Exception:
        pass
    m.update({"uplink_bytes_remote": res["uplink_bytes_remote"], "edge_gpu_s": res["edge_gpu_s"], "cloud_gpu_s": res["cloud_gpu_s"],
              "orin_busy_s": res["orin_busy_s"], "lan_bytes_orin": res["lan_bytes_orin"]})
    tp = os.path.join(out, "orin_server.tegra")
    if os.path.exists(tp) and rows:
        w = [float(r["wall_time"]) for r in rows if r.get("wall_time") not in (None, "")]
        e = orin_energy.episode_energy(tp, min(w), max(w)) if w else None
        if e:
            m.update(e)
    return m


def add_orin_energy(out, m):
    """The tegra copy arrives after the Orin service stops (after run_episode returned its metrics): add the energy columns afterwards."""
    from runners.sd import orin_energy
    tp, ap_ = os.path.join(out, "orin_server.tegra"), os.path.join(out, "arbiter_ticks.csv")
    if "orin_energy_j" in m or not (os.path.exists(tp) and os.path.exists(ap_)):
        return m
    w = [float(r["wall_time"]) for r in csv.DictReader(open(ap_)) if r.get("wall_time") not in (None, "")]
    e = orin_energy.episode_energy(tp, min(w), max(w)) if w else None
    if e:
        m.update(e)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--net", default="wifi")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=2600)
    ap.add_argument("--orin-host", default=ORIN_HOST)
    ap.add_argument("--edge-host", default=None, help="edge servers already running on this host (deploy/h100): none are started here")
    ap.add_argument("--framing", default="pickle", choices=["pickle", "jpeg"])
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--summaries", default=None)
    ap.add_argument("--label", default="batch")
    ap.add_argument("--no-device", action="store_true", help="disable device_orin (no Orin access): edge-only functional check")
    ap.add_argument("--lock-per-episode", action="store_true", help="take the A6000 lock per episode (and for server start) instead of an external flock")
    ap.add_argument("--reveal-gap", type=float, default=None, help="near-critical scene: obstacle appears at this bumper gap (m)")
    ap.add_argument("--trigger", default=None, choices=["time_window", "time_window_rate", "frames_3"], help="brake trigger rule (default time_window as before)")
    ap.add_argument("--orin-lock", action="store_true", help="also hold /tmp/claspr_orin.lock (taken first) for episodes whose policy can use the Orin")
    ap.add_argument("--orin-service", action="store_true", help="start/stop the Orin yolo11m TRT service per Orin episode (inside the Orin lock)")
    ap.add_argument("--no-timed", action="store_true", help="mark episodes timed=false (functional)")
    a = ap.parse_args(argv)
    assert a.live != a.fake, "choose --live or --fake"
    cfg = load_cfg()
    if a.reveal_gap is not None:
        for p_ in cfg["phases"]:
            if p_["name"] == "obstacle":
                p_["obstacle"]["reveal_gap_m"] = a.reveal_gap
    tcfg = cfg["timed"]
    import yaml
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    trace = load_trace(ncfg, a.net)
    batch = os.path.join(a.out_root, "SD", "%s_%s_%s" % (a.label, a.net, time.strftime("%m%d_%H%M%S")))
    os.makedirs(batch, exist_ok=True)
    procs = []
    if a.live and not a.edge_host:
        with a6000_lock(a.lock_per_episode):
            procs = start_edge_servers(tcfg["live"], batch)
    summary = []
    fields = None
    try:
        for ep, (pol, rep) in enumerate(episode_order(a.policies.split(","), a.reps)):
            m, run_id = run_episode(cfg, a, trace, batch, ep, pol, rep)
            summary.append(m)
            fields = fields or (["policy", "rep", "net", "run_id"] + [k for k in m if k not in ("policy", "rep", "net", "run_id")])
            with open(os.path.join(batch, "summary.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(summary)
            print(run_id, "collided=%s min_gap=%s switches=%s" % (m["collided"], m["min_gap_obstacle_m"], m["n_switches"]), flush=True)
    finally:
        for p in procs:
            p.terminate()
    print(batch)
    return batch


if __name__ == "__main__":
    main()
