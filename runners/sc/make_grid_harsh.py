"""Write configs/sc_grids/stress_harsh.json: SC_harsh (closer leader, harder brake). Same rungs/networks/reps as stress; ids sh_<rung>_<net>_r<rep>.
Order: rep-major, A6000 and Orin cells interleaved (net x rung, rungs alternate Orin / A6000 so the A6000 stays busy)."""
import json
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sc = yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/SC.yaml")))["v2"]
st = yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/SC_harsh.yaml")))["harsh"]
W = os.path.expanduser("~/claspr_models/")
base = {"carla_port": 2300, "server_port": 10200, "cloud_port": 10201, "gpu": "1", "timeout_s": 600, "stop_for_vehicles": True,
        "leader_mode": st["leader_mode"], "leader_profile": st["leader_profile"], "scenario_end": "fixed", "max_sim_s": st["max_sim_s"],
        "gap_d0": st["gap_d0"], "gap_h": st["gap_h"], "gap_kg": sc["gap_kg"], "speed_cap": sc["speed_cap"],
        "tracker": "sort", "detector_weights": W + "yolov8x.pt", "controller": "pid", "scenario": "SC_harsh",
        "recall_window_s": st["recall_window_s"], "param_overrides": st.get("param_overrides", {})}
ORDER = ["yolo11m_trt_orin", "yoloworld_edge", "yoloworld_orin", "gdino_tiny_edge", "yolov8x_cloud"]
runs = []
for rep in range(st["reps"]):
    for net in st["networks"]:
        for rung in ORDER:
            rc = st["rungs"][rung]
            r = {"run_id": "sh_%s_%s_r%d" % (rung, net, rep), "seed": 1000 + rep, "network": net, "rung": rung, "locks": rc["locks"]}
            if "host" in rc:
                r.update(perception="device", control="device", orin_host=rc["host"], orin_port=rc["port"])
            else:
                r.update(perception=rc["perception"], control="device")
            runs.append(r)
json.dump({"base": base, "runs": runs}, open(os.path.join(REPO, "configs/sc_grids/stress_harsh.json"), "w"), indent=1)
print(len(runs))
