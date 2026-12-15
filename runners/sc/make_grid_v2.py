"""Write configs/sc_grids/v2.json: placements x networks x reps for PID first, then MPC (then optional DeepSORT)."""
import json
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
v2 = yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/SC.yaml")))["v2"]
W = os.path.expanduser("~/claspr_models/")
PAD = os.path.join(REPO, "configs/latency/orin_yolo11m_server_time_ms.txt")
PL = {"dd": ("device", "device"), "cc": ("cloud", "cloud"), "dc": ("device", "cloud"), "cd": ("cloud", "device")}
base = {"carla_port": 2300, "server_port": 10200, "cloud_port": 10201, "gpu": "1", "timeout_s": 600, "stop_for_vehicles": True,
        "leader_mode": v2["leader_mode"], "leader_profile": v2["leader_profile"], "scenario_end": "fixed", "max_sim_s": v2["max_sim_s"],
        "gap_d0": v2["gap_d0"], "gap_h": v2["gap_h"], "gap_kg": v2["gap_kg"], "speed_cap": v2["speed_cap"],
        "tracker": "sort", "detector_weights": W + "yolov8x.pt"}


def run(ctl, pl, net, rep, trk="sort"):
    p, c = PL[pl]
    r = {"run_id": "v2_%s_%s_%s_%s_r%d" % (ctl, pl, net, trk, rep), "seed": 1000 + rep, "controller": ctl, "perception": p,
         "control": c, "network": net, "tracker": {"sort": "sort", "deepsort": "deep_sort"}[trk]}
    if p == "device":
        r["pad_file"] = PAD
    return r


runs = []
for ctl in ("pid", "mpc"):
    for rep in range(3):
        for net in ("none", "wifi", "5g"):
            for pl in ("cc", "dc", "cd", "dd"):
                if pl == "dd" and net != "none":
                    continue     # no device<->cloud hop: identical to net=none (added at the end if time permits)
                runs.append(run(ctl, pl, net, rep))
# parity reference (Ch3 path, zlib), one rep, none network
for ctl in ("ch3_parity_pid", "ch3_parity_mpc"):
    for pl in ("cc", "dd"):
        runs.append(run(ctl, pl, "none", 0))
for ctl in ("pid", "mpc"):          # no-hop duplicates, last priority (user asked for the full 4x3 grid)
    for rep in range(3):
        for net in ("wifi", "5g"):
            runs.append(run(ctl, "dd", net, rep))
# v2.1 variant (separate grid file, lowest priority)
v21 = [run("pid21", pl, "none", rep) for rep in range(3) for pl in ("cc", "dd")]
json.dump({"base": base, "runs": v21}, open(os.path.join(REPO, "configs/sc_grids/v21.json"), "w"), indent=1)
json.dump({"base": base, "runs": runs}, open(os.path.join(REPO, "configs/sc_grids/v2.json"), "w"), indent=1)
print(len(runs))
