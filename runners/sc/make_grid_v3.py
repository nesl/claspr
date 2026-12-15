"""Write configs/sc_grids/v3.json (Orin device tier, fixed camera path): placements x networks x reps for PID first, then MPC (then optional DeepSORT)."""
import json
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
v2 = yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/SC.yaml")))["v2"]
W = os.path.expanduser("~/claspr_models/")
ORIN = "172.17.13.100"
PL = {"dd": ("device", "device"), "cc": ("cloud", "cloud"), "dc": ("device", "cloud"), "cd": ("cloud", "device")}
base = {"carla_port": 2300, "server_port": 10200, "cloud_port": 10201, "gpu": "1", "timeout_s": 600, "stop_for_vehicles": True,
        "leader_mode": v2["leader_mode"], "leader_profile": v2["leader_profile"], "scenario_end": "fixed", "max_sim_s": v2["max_sim_s"],
        "gap_d0": v2["gap_d0"], "gap_h": v2["gap_h"], "gap_kg": v2["gap_kg"], "speed_cap": v2["speed_cap"],
        "tracker": "sort", "detector_weights": W + "yolov8x.pt"}


def run(ctl, pl, net, rep, trk="sort"):
    p, c = PL[pl]
    r = {"run_id": "v3_%s_%s_%s_%s_r%d" % (ctl, pl, net, trk, rep), "seed": 1000 + rep, "controller": ctl, "perception": p,
         "control": c, "network": net, "tracker": {"sort": "sort", "deepsort": "deep_sort"}[trk]}
    if p == "device":
        r["orin_host"], r["orin_port"] = ORIN, 10510     # real Orin detector service; no padding
    return r


runs = []
for ctl in ("pid", "mpc"):
    for rep in range(3):                  # rep-major: partial results cover every cell
        for net in ("none", "wifi", "5g"):
            for pl in ("dd", "dc", "cd", "cc"):
                runs.append(run(ctl, pl, net, rep))
for rep in range(3):                      # v2.1 variant (cc, dd; none), after the main grid
    for pl in ("cc", "dd"):
        runs.append(run("pid21", pl, "none", rep))
for ctl in ("ch3_parity_pid", "ch3_parity_mpc"):
    runs.append(run(ctl, "cc", "none", 0))
json.dump({"base": base, "runs": runs}, open(os.path.join(REPO, "configs/sc_grids/v3.json"), "w"), indent=1)
print(len(runs))
