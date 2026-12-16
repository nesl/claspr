"""Reveal-gap sweep (night task B): reveal gap x network x policy x reps, rep-major with a randomised order inside each rep,
per-episode Orin lock (Orin policies, taken first) and A6000 lock, >= 60 s yield between episodes, resumable.

    python -m runners.sd.run_sweep --live --label sweep --framing jpeg --stop-at "2026-12-16 06:30"
Reused cells (earlier 50 m near-critical batches, trigger time_window, W=0.5 s; same code as arbiter_v0): see REUSED.
"""
import argparse
import copy
import csv
import os
import random
import subprocess
import sys
import time
from types import SimpleNamespace

from runners.sd import conditions
from runners.sd.build import ROOT, load_cfg
from runners.sd.policies import uses_orin as _uses_orin  # noqa: F401
from runners.sd.run_batch import a6000_lock, load_trace, run_episode, start_edge_servers
from runners.paths import ORIN_HOST

FINAL_POLICIES = ["arbiter", "arbiter_v0", "always_edge", "always_device", "static_phase", "best_single_static", "oracle", "rule_filled"]
POLICIES = ["arbiter", "arbiter_v0", "always_edge", "always_device", "static_phase"]
REUSED_POLICIES = ["arbiter_v0", "always_edge", "always_device", "static_phase"]     # 50 m, reps 1-3, from the near-critical batches
REUSED_REPS = (1, 2, 3)


def plan(policies, gaps, nets, reps, seed=7, reuse=True):
    """Episode list: rep-major; inside a rep a seeded shuffle of all (policy, gap, net) cells."""
    rng = random.Random(seed)
    out = []
    for rep in range(1, reps + 1):
        cells = [(p, g, n) for p in policies for g in gaps for n in nets
                 if not (reuse and g == 50 and p in REUSED_POLICIES and rep in REUSED_REPS)]
        rng.shuffle(cells)
        out += [(p, g, n, rep) for (p, g, n) in cells]
    return out


def carla_up(port):
    """Probe in a subprocess: a failed carla client can abort the whole process (C++ exception)."""
    code = "import carla; c = carla.Client('127.0.0.1', %d); c.set_timeout(8.0); c.get_world()" % port
    try:
        return subprocess.call([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=40) == 0
    except Exception:
        return False


def restart_carla(port):
    subprocess.call(["docker", "rm", "-f", "claspr-carla-%d" % port], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.call([os.path.join(ROOT, "runners", "launch_carla.sh"), str(port), "0"])
    t0 = time.time()
    time.sleep(30)
    while time.time() - t0 < 240 and not carla_up(port):      # wait until the simulator really answers
        time.sleep(5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--resume", default=None, help="existing sweep dir to continue")
    ap.add_argument("--gaps", default="45,50,55,60")
    ap.add_argument("--nets", default="wifi,5g", help="network conditions: wifi, 5g, dynamic, and the runners/sd/conditions.py schedules edge_contention, fog (wifi + GPU load / CARLA fog)")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--prio", type=int, default=1, help="A6000 scheduler priority (tonight's sweep: 1; the smoke test runs at 7)")
    ap.add_argument("--selection-out", default=None, help="screen: selection json path (default SD.yaml screen.json)")
    ap.add_argument("--screen", action="store_true", help="best_single_static screen: every fixed choice x network (SD.yaml screen), then write the selection json")
    ap.add_argument("--with-optional", action="store_true", help="screen: include the optional choices (extra servers/services needed)")
    ap.add_argument("--scene", default="classic", help="scene variant under SD.yaml `scenes` (classic = the tonight sweep scene)")
    ap.add_argument("--extra-infra", action="store_true", help="merge screen.infra: cloud placement, gdino_tiny edge server, Orin yolo11n service")
    ap.add_argument("--port-offset", type=int, default=0, help="add to the edge server ports (10711-13...) so a second sweep can keep its own servers resident")
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=2600)
    ap.add_argument("--orin-host", default=ORIN_HOST)
    ap.add_argument("--framing", default="jpeg")
    ap.add_argument("--trigger", default="time_window_rate")
    ap.add_argument("--yield-s", type=float, default=0.0, help="optional yield between episodes (0: the scheduler orders access)")
    ap.add_argument("--stop-at", default=None, help="no new episode after this local time, 'YYYY-MM-DD HH:MM'")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--max-episodes", type=int, default=10 ** 6)
    ap.add_argument("--screen-reps", type=int, default=None, help="screen: reps per choice x network (default SD.yaml screen.reps)")
    ap.add_argument("--preset", default=None, help="YAML file of option defaults (configs/sd_final_friday.yaml); command-line flags override it")
    a = ap.parse_args(argv)
    if a.preset:
        import yaml
        pre = yaml.safe_load(open(a.preset if os.path.isabs(a.preset) else os.path.join(ROOT, a.preset)))
        known = {d.dest for d in ap._actions}
        bad = [k for k in pre if k not in known]
        if bad:
            raise SystemExit("preset %s: unknown keys %s" % (a.preset, bad))
        ap.set_defaults(**pre)
        a = ap.parse_args(argv)
    assert a.live != a.fake
    if a.screen:
        sc = load_cfg(scene=a.scene, extra_infra=True)["screen"]
        from runners.sd.screen import choice_list
        a.policies = ",".join("fixed:%s@%s" % c for c in choice_list(load_cfg(), a.with_optional))
        a.nets, a.gaps, a.reps, a.no_reuse = ",".join(sc["nets"]), str(sc["reveal_gap_m"]), sc["reps"], True
        a.extra_infra = True
        if a.screen_reps:
            a.reps = a.screen_reps
    if "best_single_static" in a.policies and not a.screen:
        sj = os.path.join(ROOT, load_cfg()["screen"]["json"])
        if not os.path.exists(sj):
            raise SystemExit("best_single_static needs the screen selection %s (run the screen first: python -m runners.sd.screen --live ...)" % sj)
    stop = time.mktime(time.strptime(a.stop_at, "%Y-%m-%d %H:%M")) if a.stop_at else None
    cfg0 = load_cfg(scene=a.scene, extra_infra=a.extra_infra or a.scene != "classic" or "best_single_static" in a.policies)
    if a.scene != "classic":
        a.no_reuse = True
    if a.port_offset:
        es = cfg0["timed"]["live"]["edge_servers"]
        cfg0["timed"]["live"]["edge_servers"] = {k: v + a.port_offset for k, v in es.items()}
    import yaml
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    batch = a.resume or os.path.join(a.out_root, "SD", "%s_%s" % (a.label, time.strftime("%m%d_%H%M%S")))
    os.makedirs(batch, exist_ok=True)
    sp = os.path.join(batch, "summary.csv")
    done, summary, fields = set(), [], None
    if os.path.exists(sp):
        summary = list(csv.DictReader(open(sp)))
        done = {r["run_id"] for r in summary}
        fields = list(summary[0].keys()) if summary else None
    eps = plan(a.policies.split(","), [float(g) for g in a.gaps.split(",")], a.nets.split(","), a.reps, reuse=not a.no_reuse)
    print("plan: %d episodes (%d done)" % (len(eps), len(done)), flush=True)
    args = SimpleNamespace(live=a.live, fake=a.fake, framing=a.framing, summaries=None, no_device=False, no_timed=False,
                           lock_per_episode=a.live, orin_lock=a.live, orin_service=a.live, sched_prio=a.prio if a.live else None, trigger=a.trigger, carla_host=a.carla_host,
                           carla_port=a.carla_port, orin_host=a.orin_host, net=None)
    procs = []

    def servers():
        nonlocal procs
        if a.live and (not procs or any(p.poll() is not None for p in procs)):
            for p in procs:
                p.terminate()
            with a6000_lock(True, prio=a.prio):
                procs = start_edge_servers(cfg0["timed"]["live"], batch)

    n_run, failed = 0, []
    try:
        for idx, (pol, gap, net, rep) in enumerate(eps):
            tag = "_g%d" % int(gap)
            run_id = "SD_%s_%s%s_rep%d" % (pol, net, tag, rep)
            if run_id in done:
                continue
            if (stop and time.time() > stop) or n_run >= a.max_episodes:
                print("stop: no new episodes", flush=True)
                break
            cfg = copy.deepcopy(cfg0)
            for p_ in cfg["phases"]:
                if p_["name"] == "obstacle":
                    p_["obstacle"]["reveal_gap_m"] = gap
            args.net = net
            trace = None if net == "dynamic" else load_trace(ncfg, conditions.base_net(net))
            for attempt in range(2):
                try:
                    if a.live:
                        servers()
                        if not carla_up(a.carla_port):
                            restart_carla(a.carla_port)
                    m, rid = run_episode(cfg, args, trace, batch, idx, pol, rep, net=net, tag=tag)
                    m["reveal_gap_m"] = gap
                    from runners.sd.run_batch import add_orin_energy
                    add_orin_energy(os.path.join(batch, rid), m)
                    summary.append(m)
                    fields = fields or ["policy", "rep", "net", "reveal_gap_m", "run_id"]
                    fields = fields + [k for k in m if k not in fields]          # later episodes may add columns (Orin energy)
                    with open(sp, "w", newline="") as fh:
                        w = csv.DictWriter(fh, fields, extrasaction="ignore")
                        w.writeheader()
                        w.writerows(summary)
                    print(rid, "collided=%s min_gap=%s" % (m["collided"], m["min_gap_obstacle_m"]), flush=True)
                    break
                except Exception as e:      # keep the sweep going; the episode dir stays for inspection
                    print("FAILED %s attempt %d: %r" % (run_id, attempt, e), flush=True)
                    import traceback
                    traceback.print_exc()
                    if a.live:
                        restart_carla(a.carla_port)
            else:
                failed.append(run_id)
            n_run += 1
            if a.live and a.yield_s > 0:
                time.sleep(a.yield_s)         # yield: no lock held here
    finally:
        for p in procs:
            p.terminate()
        print("failed:", failed, flush=True)
    if a.screen and summary:
        from runners.sd.screen import write_selection
        rows = []
        for r in summary:
            rung, pl = r["policy"][6:].split("@")
            rows.append(dict(r, rung=rung, placement=pl))
        sel = write_selection(a.selection_out or os.path.join(ROOT, load_cfg()["screen"]["json"]), rows,
                              {"scene": a.scene, "reveal_gap_m": float(a.gaps), "reps": a.reps, "screen_dir": batch})
        print("selection:", sel["choice"], flush=True)
    print(batch)


if __name__ == "__main__":
    main()
