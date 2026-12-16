"""Run the live decision prompt and the pedestrian variant on the saved rep-1 frames of the Qwen7B SB runs.

  python3 -m runners.a6000_sched --prio 6 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     HF_HOME=/mnt/ssd/claspr/claspr_hf HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 \
     ~/miniconda3/envs/claspr-vlm/bin/python -m analysis.qwen_person.run_probe --out results/qwen7b_person_probe.csv
"""
import argparse
import glob
import os
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from runners.fm.qwen_probe import Probe
from runners.paths import WT

SB = WT + "/sb/results/SB"
CELLS = ["20mph_person", "30mph_person", "40mph_car"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="live,ped")
    a = ap.parse_args()
    pr = Probe()
    rows = []
    for c in CELLS:
        d = "%s/SB_edge_a6000_qwen7b_decision_%s_none_rep1_qwen7b_dec" % (SB, c)
        sf = pd.read_csv(d + "/server_frames.csv")
        for fid in sf.frame_id:
            img = Image.open("%s/server_detections/frame_%05d.jpg" % (d, fid)).convert("RGB")
            for k in a.prompts.split(","):
                t, py, pn = pr.ask(img, k)
                rows.append(dict(cell=c, frame_id=fid, prompt=k, text=t, p_yes=py, p_no=pn))
        print(c, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
