"""Write configs/sc_grids/stress.json: SC_stress, PID with the default (coast) controller, rungs x networks x reps (rep-major)."""
import json
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sc = yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/SC.yaml")))["v2"]
st = yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/SC_stress.yaml")))["stress"]
W = os.path.expanduser("~/claspr_models/")
base = {"carla_port": 2300, "server_port": 10200, "cloud_port": 10201, "gpu": "1", "timeout_s": 600, "stop_for_vehicles": True,
        "leader_mode": st["leader_mode"], "leader_profile": st["leader_profile"], "scenario_end": "fixed", "max_sim_s": st["max_sim_s"],
        "gap_d0": sc["gap_d0"], "gap_h": sc["gap_h"], "gap_kg": sc["gap_kg"], "speed_cap": sc["speed_cap"],
        "tracker": "sort", "detector_weights": W + "yolov8x.pt", "controller": "pid", "scenario": "SC_stress",
        "recall_window_s": st["recall_window_s"]}
runs = []
for rep in range(st["reps"]):
    for net in st["networks"]:
        for rung, rc in st["rungs"].items():
            r = {"run_id": "st_%s_%s_r%d" % (rung, net, rep), "seed": 1000 + rep, "network": net, "rung": rung,
                 "locks": rc["locks"]}
            if "host" in rc:
                r.update(perception="device", control="device", orin_host=rc["host"], orin_port=rc["port"])
            else:
                r.update(perception=rc["perception"], control="device")
            runs.append(r)
json.dump({"base": base, "runs": runs}, open(os.path.join(REPO, "configs/sc_grids/stress.json"), "w"), indent=1)
print(len(runs))
