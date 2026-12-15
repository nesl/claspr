"""Decompose frame age at actuation (brake applied minus capture) of the trigger frame, per send policy.

    python -m analysis.frame_age_breakdown results/SB --labels tw_latest,tw_fifo,f3_latest --out file.md

age = hold at client (send - capture) + uplink delay + queue wait at server (recv - send - uplink)
      + service (reply - recv) + downlink and client pickup (brake picked up in the client loop - reply).
Also reports the median age at send over all sent frames (frames.csv age_at_send_ms).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np


def rows(p):
    return list(csv.DictReader(open(p)))


def breakdown(d):
    ev = json.load(open(os.path.join(d, "client_events.json")))
    br = ev.get("brake_received")
    if not br:
        return None
    fid = int(br["frame_id"])
    fr = {int(r["frame_id"]): r for r in rows(os.path.join(d, "frames.csv"))}
    sv = {int(r["frame_id"]): r for r in rows(os.path.join(d, "server_frames.csv"))}
    f, s = fr[fid], sv[fid]
    cap, snd = float(f["capture_wall"]), float(f["send_wall"])
    up = float(f.get("net_delay_up_ms") or 0.0)
    rec, rep = float(s["t_recv"]), float(s["t_reply"])
    out = {"hold": (snd - cap) * 1e3, "uplink": up, "queue": (rec - snd) * 1e3 - up, "service": (rep - rec) * 1e3,
           "down_pickup": (br["wall_time"] - rep) * 1e3, "age": (br["wall_time"] - cap) * 1e3,
           "age_at_send_p50": float(np.median([float(r["age_at_send_ms"]) for r in fr.values()])),
           "n_sent": len(fr)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--labels", default="tw_latest,tw_fifo,f3_latest")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L = ["| run label | n | age at send, median over frames (ms) | hold at client (ms) | uplink (ms) | queue wait (ms) | "
         "service (ms) | downlink + pickup (ms) | sum = age at actuation (ms) |", "|---|---|---|---|---|---|---|---|---|"]
    for lab in a.labels.split(","):
        bs = []
        for d in sorted(glob.glob(os.path.join(a.root, "*_%s" % lab))):
            if re.search(r"_rep\d+_%s$" % lab, d) and os.path.exists(os.path.join(d, "client_events.json")):
                b = breakdown(d)
                if b:
                    bs.append(b)
        if not bs:
            continue
        m = lambda k: np.mean([b[k] for b in bs])
        L.append("| %s | %d | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f |" % (
            lab, len(bs), m("age_at_send_p50"), m("hold"), m("uplink"), m("queue"), m("service"), m("down_pickup"),
            m("age")))
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
