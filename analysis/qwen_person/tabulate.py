"""Per-frame yes/no of the live Qwen7B decision runs vs true gap and projected pixel height.
Writes results/qwen7b_person_frames.csv (and, if the offline probe csv exists, merges it)."""
import os
import numpy as np
import pandas as pd
from runners.paths import WT

SB = WT + "/sb/results/SB"
F = 800 / (2 * np.tan(np.radians(30)))      # fx = fy, 800 px wide, fov 60
H = {"person": 1.8, "car": 1.45}            # nominal heights (m): walker.pedestrian.0001, tesla model3
CAM_AHEAD = 0.5                              # camera 2.5 m ahead of ego origin, approx 2.0 m to bumper


def load(cell):
    d = "%s/SB_edge_a6000_qwen7b_decision_%s_none_rep1_qwen7b_dec" % (SB, cell)
    sf = pd.read_csv(d + "/server_frames.csv")
    fr = pd.read_csv(d + "/frames.csv")
    t = pd.read_csv(d + "/ticks.csv")
    t = t[t.frame_id.isna()]
    ego_speed = np.interp(fr.capture_sim, t.sim_time, t.ego_speed)
    brake = np.interp(fr.capture_sim, t.sim_time, t.brake)
    gap = np.interp(fr.capture_sim, t.sim_time, t.bumper_gap)
    df = pd.DataFrame({"cell": cell, "frame_id": fr.frame_id, "gap_m": gap, "speed_mps": ego_speed, "brake": brake})
    df = df.merge(sf[["frame_id", "hit", "out_tokens"]], on="frame_id")
    depth = np.maximum(df.gap_m - CAM_AHEAD, 0.5)
    df["px_h"] = F * H[cell.split("_")[1]] / depth
    df["live_yes"] = df.hit.astype(int)
    return df


if __name__ == "__main__":
    out = pd.concat([load(c) for c in ["20mph_person", "30mph_person", "40mph_car"]])
    p = "results/qwen7b_person_probe.csv"
    if os.path.exists(p):
        pr = pd.read_csv(p)
        for k in ["live", "ped"]:
            q = pr[pr.prompt == k].rename(columns={"text": "text_" + k, "p_yes": "pyes_" + k, "p_no": "pno_" + k})
            out = out.merge(q[["cell", "frame_id", "text_" + k, "pyes_" + k, "pno_" + k]], on=["cell", "frame_id"], how="left")
    out.to_csv("results/qwen7b_person_frames.csv", index=False)
    print(out.groupby("cell").agg(n=("frame_id", "size"), yes=("live_yes", "sum")))
