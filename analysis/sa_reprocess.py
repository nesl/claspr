"""Re-run the SA post-processing on saved run directories (offline, CPU only).

    python -m analysis.sa_reprocess results/SA [--label run]
"""
import argparse
import glob
import os

import yaml

from analysis.sa_postprocess import postprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--label", default="run")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    scn = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/SA.yaml")))
    for d in sorted(glob.glob(os.path.join(a.root, "SA_*_%s" % a.label))):
        if os.path.exists(os.path.join(d, "frames.csv")):
            s = postprocess(d, scn, video_every=10 ** 9 if a.no_video else 5)
            print(os.path.basename(d), s["speed"]["mae"], s["speed_gc"]["mae"])
