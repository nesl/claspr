"""One SimLingo end-to-end run (SB or SC_stress): model server (edge / cloud emulation / real Orin), client, logs, postprocess.

  python -m runners.simlingo.run_vla --scenario SB --placement edge --network none --speed-mph 40 --rep 1 --seed 1000 --carla-port 2400
  placement: edge   = server on the A6000 (CUDA_VISIBLE_DEVICES=1), no delay
             cloud  = same server, network delay line from --network (wifi | 5g), RTT/2 per direction
             orin   = server already running on the real Orin (--server-host 172.17.13.100 --server-port 10650 --remote-logs HOST:DIR)
             thor   = same as orin with the Thor host (placeholder tier device_thor_simlingo)
  --text = commentary ablation. A running server can be reused with --no-spawn (host/port given).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def wait_port(host, port, timeout):
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = socket.socket()
        s.settimeout(0.5)
        try:
            s.connect((host, port))
            s.close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="SB", choices=["SB", "SB_long", "SC_stress"])
    ap.add_argument("--placement", default="edge", choices=["edge", "cloud", "orin", "thor"])
    ap.add_argument("--network", default="none")
    ap.add_argument("--speed-mph", type=float, default=40)
    ap.add_argument("--vehicle", default="audi.tt")
    ap.add_argument("--obstacle", default="car")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=2400)
    ap.add_argument("--server-host", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=10650)
    ap.add_argument("--no-spawn", action="store_true", help="server already running at --server-host/--server-port")
    ap.add_argument("--remote-logs", default="", help="HOST:DIR (or a local DIR) of a persistent server state dir (current_run file) to fetch the server logs of this run")
    ap.add_argument("--model-gpu", type=int, default=1)
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--compile", default="vit+layers", choices=["vit+layers", "none"])
    ap.add_argument("--framing", default="jpeg", choices=["pickle", "jpeg"])
    ap.add_argument("--target-dist", type=float, nargs=2, default=[30.0, 40.0])
    ap.add_argument("--no-plan-compensate", action="store_true", help="use the stale plan as computed (default: it is re-expressed in the current ego frame with the ego odometry)")
    ap.add_argument("--own-drive", action="store_true", help="SB/SB_long: SimLingo drives from rest at its own speed (no PID launch, no speed force)")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--timeout-s", type=float, default=90)
    ap.add_argument("--timeout-ready", type=float, default=300)
    ap.add_argument("--label", default="")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results", "VLA"))
    ap.add_argument("--send-policy", default="latest_only")
    ap.add_argument("--camera-fps", type=float, default=20)
    a = ap.parse_args(argv)

    scn_name = a.scenario
    is_sb = a.scenario.startswith("SB")
    scn = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/%s.yaml" % scn_name)))
    net_cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/network.yaml")))
    tiers = yaml.safe_load(open(os.path.join(ROOT, "configs/tiers.yaml")))
    model = "simlingo_text" if a.text else "simlingo_action"
    spd = ("own_" if a.own_drive else "%dmph_" % a.speed_mph) if is_sb else ""
    net = a.network if a.placement == "cloud" else "none"
    run_id = "VLA_%s_%s_%s_%s%s_rep%d_%s" % (a.scenario, a.placement, model, spd, net, a.rep, a.label or "run")
    out = os.path.join(a.out_root, a.scenario, run_id)
    os.makedirs(out, exist_ok=True)

    trace_path = None
    prof = net_cfg["profiles"].get(net, {})
    if prof.get("trace"):
        trace_path = os.path.join(ROOT, "configs", prof["trace"])
    from runners.netdelay import DelayTrace
    trace = DelayTrace(trace_path, seed=a.seed, random_start=net_cfg.get("random_start_index", True))

    ready = os.path.join(out, "server.ready")
    if os.path.exists(ready):
        os.remove(ready)
    srv = None
    remote_run_dir = None
    if a.no_spawn or a.placement in ("orin", "thor"):
        if a.remote_logs:
            host, sep, path = a.remote_logs.partition(":")
            if sep:
                remote_run_dir = subprocess.check_output(["ssh", host, "cat", path + "/current_run"], text=True).strip()
            else:                               # local persistent server: state dir on this host
                remote_run_dir = open(os.path.join(a.remote_logs, "current_run")).read().strip()
        # no connect probe here: a persistent server counts every connection as a run (the probe would consume the run directory)
    else:
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.model_gpu), PYTHONPATH=ROOT)
        py = os.environ.get("SL_PY", os.path.expanduser("~/miniconda3/envs/claspr-simlingo/bin/python"))
        cmd = [py, "-m", "runners.simlingo.server", "--port", str(a.server_port), "--out-dir", out, "--ready-file", ready,
               "--compile", a.compile]
        if a.text:
            cmd.append("--text")
        srv = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=open(os.path.join(out, "server.log"), "w"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while not os.path.exists(ready) and time.time() - t0 < a.timeout_ready and srv.poll() is None:
            time.sleep(0.5)
        if not os.path.exists(ready):
            srv.kill()
            raise SystemExit("server not ready; see %s/server.log" % out)

    from runners.simlingo import client_vla
    cargs = argparse.Namespace(speed_mph=a.speed_mph, vehicle=a.vehicle, obstacle=a.obstacle, carla_host=a.carla_host, carla_port=a.carla_port,
                               server_host=a.server_host, server_port=a.server_port, framing=a.framing, send_policy=a.send_policy,
                               camera_fps=a.camera_fps, timeout_s=a.timeout_s, plan_compensate=not a.no_plan_compensate, own_drive=a.own_drive)
    frames_dir = os.path.join(a.out_root, "frames", run_id) if a.save_frames else None
    CL = client_vla.VLASBClient if is_sb else client_vla.VLASCClient
    cl = CL(scn, cargs, out, delay_trace=trace, frames_dir=frames_dir, d1=a.target_dist[0], d2=a.target_dist[1])
    reason = "error"
    try:
        cl.setup_scene()
        time.sleep(1.0)
        cl.connect()
        reason = cl.run()
    finally:
        cl.finish()
        if srv is not None:
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        elif remote_run_dir:
            time.sleep(2.0)
            host, sep, _ = a.remote_logs.partition(":")
            subprocess.call(["rsync", "-a", ("%s:%s/" % (host, remote_run_dir)) if sep else (remote_run_dir + "/"), out + "/"])

    srv_meta = {}
    try:
        srv_meta = json.load(open(os.path.join(out, "server_meta.json")))
    except Exception:
        pass
    ev = json.load(open(os.path.join(out, "client_events.json")))
    meta = {"run_id": run_id, "scenario": a.scenario, "track": "vla", "placement": a.placement, "network": net, "model": model,
            "rep": a.rep, "seed": a.seed, "speed_mph": ("own" if a.own_drive else a.speed_mph) if is_sb else None, "vehicle": a.vehicle,
            "text": a.text, "build": srv_meta.get("build"), "server": "runners.simlingo.server", "server_host": a.server_host,
            "server_port": a.server_port, "framing": a.framing, "send_policy": "latest_only", "camera_fps": 20,
            "camera": "simlingo 1024x512 fov110 at (-1.5,0,2.0)", "target_dist_m": a.target_dist, "plan_compensate": not a.no_plan_compensate, "own_drive": a.own_drive, "trace": trace_path,
            "trace_start_index": trace.start, "trigger": "none (SimLingo brakes by itself)", "end_reason": reason,
            "tier_config": tiers["tiers"].get({"edge": "edge_a6000", "cloud": "edge_a6000", "orin": "device_orin_simlingo",
                                                "thor": "device_thor_simlingo"}[a.placement]),
            "scenario_config": scn, "host": platform.node(), "python": platform.python_version(),
            "carla": {"port": a.carla_port, "image": os.environ.get("CARLA_IMAGE", "carlasim/carla:0.9.15")},
            "server_meta": srv_meta, "plan_age_summary": ev.get("vla")}
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1, default=str)
    if is_sb:
        from analysis.postprocess import postprocess
        summ = postprocess(out, scn, video_every=5)
        summ.update(ev.get("vla") or {})
        summ["braked_by_itself"] = "brake_received" in ev
        summ["first_brake_distance_m"] = summ.get("brake_received_distance_m")       # alias: along-route distance to the obstacle at the first sustained brake
        gap_b = summ.get("bumper_gap_at_brake_m")
        summ["first_brake_gap_m"] = gap_b
        summ["stop_far_from_obstacle"] = (summ.get("stop_bumper_gap_m") or 0) > 50.0      # stopped, but nowhere near the obstacle: not an obstacle response
        summ["brake_far_from_obstacle"] = (gap_b or 0) > 50.0
        import csv as _csv
        from runners.simlingo import vla_core
        summ.update(vla_core.takeover_flags(ev, list(_csv.DictReader(open(os.path.join(out, "ticks_raw.csv"))))))
        json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    else:
        sp = os.path.join(out, "summary.json")
        summ = json.load(open(sp))
        summ.update(ev.get("vla") or {})
        summ.update({"run_id": run_id, "placement": a.placement, "network": net, "rep": a.rep, "end_reason": reason})
        json.dump(summ, open(sp, "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
