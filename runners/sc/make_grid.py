"""Write a grid of configs/sc_grids/: ``python runners/sc/make_grid.py v2|v3|stress|harsh`` (v2 also writes v21.json).

v2      placements x networks x reps, PID first then MPC, device perception padded with the recorded Orin server times (v2.json, v21.json).
v3      the same on the real Orin detector service, fixed camera path (v3.json).
stress  SC_stress: PID with the default (coast) controller, rungs x networks x reps, rep-major (stress.json).
harsh   SC_harsh: closer leader, harder brake; the stress rungs, ids sh_<rung>_<net>_r<rep>, rungs interleaved Orin / A6000 (stress_harsh.json).
"""
import json
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.expanduser("~/claspr_models/")
PAD = os.path.join(REPO, "configs/latency/orin_yolo11m_server_time_ms.txt")
ORIN = "$ORIN_HOST"
PL = {"dd": ("device", "device"), "cc": ("cloud", "cloud"), "dc": ("device", "cloud"), "cd": ("cloud", "device")}
ORDER = ["yolo11m_trt_orin", "yoloworld_edge", "yoloworld_orin", "gdino_tiny_edge", "yolov8x_cloud"]


def load(name, key):
    return yaml.safe_load(open(os.path.join(REPO, "configs/scenarios/%s.yaml" % name)))[key]


def base_of(lead, gap, **extra):
    """The ``base`` block: ``lead`` supplies the leader and the time limit, ``gap`` the gap-controller numbers."""
    return dict({"carla_port": 2300, "server_port": 10200, "cloud_port": 10201, "gpu": "1", "timeout_s": 600, "stop_for_vehicles": True,
                 "leader_mode": lead["leader_mode"], "leader_profile": lead["leader_profile"], "scenario_end": "fixed",
                 "max_sim_s": lead["max_sim_s"], "gap_d0": gap["gap_d0"], "gap_h": gap["gap_h"], "gap_kg": gap["gap_kg"], "speed_cap": gap["speed_cap"],
                 "tracker": "sort", "detector_weights": W + "yolov8x.pt"}, **extra)


def write(name, base, runs):
    json.dump({"base": base, "runs": runs}, open(os.path.join(REPO, "configs/sc_grids/%s.json" % name), "w"), indent=1)
    print(len(runs))


def placement_run(prefix, device_fields, ctl, pl, net, rep, trk="sort"):
    p, c = PL[pl]
    r = {"run_id": "%s_%s_%s_%s_%s_r%d" % (prefix, ctl, pl, net, trk, rep), "seed": 1000 + rep, "controller": ctl, "perception": p,
         "control": c, "network": net, "tracker": {"sort": "sort", "deepsort": "deep_sort"}[trk]}
    if p == "device":
        r.update(device_fields)
    return r


def v2():
    sc = load("SC", "v2")
    base = base_of(sc, sc)
    run = lambda *a: placement_run("v2", {"pad_file": PAD}, *a)
    runs = []
    for ctl in ("pid", "mpc"):
        for rep in range(3):
            for net in ("none", "wifi", "5g"):
                for pl in ("cc", "dc", "cd", "dd"):
                    if pl == "dd" and net != "none":
                        continue     # no device<->cloud hop: identical to net=none (added at the end if time permits)
                    runs.append(run(ctl, pl, net, rep))
    for ctl in ("ch3_parity_pid", "ch3_parity_mpc"):          # parity reference (Ch3 path, zlib), one rep, none network
        for pl in ("cc", "dd"):
            runs.append(run(ctl, pl, "none", 0))
    for ctl in ("pid", "mpc"):          # no-hop duplicates, last priority (user asked for the full 4x3 grid)
        for rep in range(3):
            for net in ("wifi", "5g"):
                runs.append(run(ctl, "dd", net, rep))
    write("v21", base, [run("pid21", pl, "none", rep) for rep in range(3) for pl in ("cc", "dd")])      # v2.1 variant, lowest priority
    write("v2", base, runs)


def v3():
    sc = load("SC", "v2")
    run = lambda *a: placement_run("v3", {"orin_host": ORIN, "orin_port": 10510}, *a)      # real Orin detector service; no padding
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
    write("v3", base_of(sc, sc), runs)


def rung_grid(st, prefix, rungs):
    runs = []
    for rep in range(st["reps"]):
        for net in st["networks"]:
            for rung in rungs:
                rc = st["rungs"][rung]
                r = {"run_id": "%s_%s_%s_r%d" % (prefix, rung, net, rep), "seed": 1000 + rep, "network": net, "rung": rung, "locks": rc["locks"]}
                if "host" in rc:
                    r.update(perception="device", control="device", orin_host=rc["host"], orin_port=rc["port"])
                else:
                    r.update(perception=rc["perception"], control="device")
                runs.append(r)
    return runs


def stress():
    sc, st = load("SC", "v2"), load("SC_stress", "stress")
    base = base_of(st, sc, controller="pid", scenario="SC_stress", recall_window_s=st["recall_window_s"])
    write("stress", base, rung_grid(st, "st", list(st["rungs"])))


def harsh():
    sc, st = load("SC", "v2"), load("SC_harsh", "harsh")
    base = base_of(st, dict(sc, **{k: st[k] for k in ("gap_d0", "gap_h")}), controller="pid", scenario="SC_harsh",
                   recall_window_s=st["recall_window_s"], param_overrides=st.get("param_overrides", {}))
    write("stress_harsh", base, rung_grid(st, "sh", ORDER))


GRIDS = {"v2": v2, "v3": v3, "stress": stress, "harsh": harsh}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in GRIDS:
        sys.exit("usage: make_grid.py " + "|".join(GRIDS))
    GRIDS[sys.argv[1]]()
