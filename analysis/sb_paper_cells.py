"""Paper cells for SB: YOLO-World, Grounding DINO tiny and Qwen2.5-VL-7B decision, edge / cloud (wifi, 5g) on the A6000, per scenario and trigger
condition (dnn_era = fixed W=0.5 s, k=2; rate = time_window_rate), with phantom columns (analysis/phantom.py), plus the real-Orin rows
from the orin agent's orin_fm_sb.csv / orin_fm_rate.csv side by side.
    python -m analysis.sb_paper_cells  -> results/summaries/sb_paper_cells.{md,csv}"""
import csv
import glob
import json
import os

import numpy as np

from analysis import phantom
from runners.paths import RESULTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNGS = ["yoloworld", "gdino_tiny", "qwen7b_decision"]
SUM = RESULTS + "/summaries"


def cond(meta):
    n = meta.get("trigger_name") or ("dnn_era" if meta.get("trigger") == "time_window" else meta.get("trigger"))
    return "dnn_era" if n in ("dnn_era", "time_window") else ("rate" if n == "time_window_rate" else n)


def f(v, d=1):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else "%.*f" % (d, v)


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def main():
    G = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "SB", "SB_*"))):
        sp, mp = os.path.join(d, "summary.json"), os.path.join(d, "run_meta.json")
        if not (os.path.exists(sp) and os.path.exists(mp)):
            continue
        s, m = json.load(open(sp)), json.load(open(mp))
        if m["model"] not in RUNGS or m.get("trigger_k", 2) != 2:
            continue
        pl = "edge" if m["tier"].startswith("edge") else "cloud-" + m["network"]
        try:
            ph = phantom.run_phantom(d)[2]
        except Exception:
            ph = None
        G.setdefault((m["model"], m["obstacle"], int(m["speed_mph"]), pl, cond(m)), []).append(
            {"braked": s.get("brake_received_distance_m") is not None, "rx": s.get("brake_received_distance_m"),
             "stop": s.get("stop_distance_m"), "col": float(bool(s.get("collided"))), "e2e": s.get("e2e_ms_p50"),
             "ph": None if ph is None else bool(ph["phantom_nomatch"]), "fr": m.get("framing") or "pickle"})
    rows = []
    for k in sorted(G, key=lambda k: (RUNGS.index(k[0]), k[1] != "car", k[2], k[3], k[4])):
        g = G[k]
        br = [x for x in g if x["braked"]]
        rows.append({"rung": k[0], "obstacle": k[1], "mph": k[2], "placement": k[3], "condition": k[4], "n": len(g),
                     "braked": "%d/%d" % (len(br), len(g)), "brake_rx_m": mean([x["rx"] for x in br]),
                     "stop_m": mean([x["stop"] for x in br]), "collision": mean([x["col"] for x in g]),
                     "e2e_p50_ms": mean([x["e2e"] for x in g]),
                     "phantom_A": "%d/%d" % (sum(1 for x in br if x["ph"]), len(br)) if br else "-",
                     "framing": "/".join(sorted({x["fr"] for x in g}))})
    with open(os.path.join(SUM_OUT := os.path.join(ROOT, "results", "summaries"), "sb_paper_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())) if rows else None
        if w:
            w.writeheader()
            w.writerows(rows)
    L = ["# SB paper cells: edge / cloud (wifi, 5g) on the A6000 vs real Orin", "",
         "Conditions: dnn_era = fixed W=0.5 s, k=2 (earlier 3-rep runs; framing pickle unless stated); rate = time_window_rate (new default), JPEG q90. "
         "Means over reps; brake rx / stop over runs that braked; phantom A = braked runs whose firing set has a frame with no IoU>=0.3 GT match "
         "(analysis/phantom.py; '-' = nothing braked; Qwen decision mode returns one synthetic full-frame box, so phantom is n/a for it and shown as 0/N only if matched). cloud = the same A6000 server behind the delay line. "
         "e2e p50 is the logged per-frame end-to-end (ms) for A6000 cells.", "",
         "| rung | obstacle | mph | placement | condition | n | braked | brake rx (m) | stop (m) | collision | e2e p50 (ms) | phantom A | framing |", "|" + "---|" * 13]
    for r in rows:
        L.append("| %s | %s | %d | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            r["rung"], r["obstacle"], r["mph"], r["placement"], r["condition"], r["n"], r["braked"], f(r["brake_rx_m"]), f(r["stop_m"]),
            f(r["collision"], 2), f(r["e2e_p50_ms"], 0), r["phantom_A"], r["framing"]))
    L += ["", "## Real Orin (device tier), from the orin agent (read-only copies of orin_fm_sb.csv / orin_fm_rate.csv)", "",
          "Per-frame e2e for Orin runs is MODEL-BASED (clocks not synchronised; runners/orin/clockfix.py): delay line + server total + transfer. "
          "These files aggregate over scenarios; see them for their cell definitions.", ""]
    for name in ("orin_fm_sb", "orin_fm_rate"):
        p = os.path.join(SUM, name + ".csv")
        if os.path.exists(p):
            rr = list(csv.DictReader(open(p)))
            if rr:
                L += ["### " + name, "", "| " + " | ".join(rr[0].keys()) + " |", "|" + "---|" * len(rr[0])]
                L += ["| " + " | ".join(r.values()) + " |" for r in rr] + [""]
    open(os.path.join(SUM_OUT, "sb_paper_cells.md"), "w").write("\n".join(L) + "\n")
    print(len(rows), "cells")


if __name__ == "__main__":
    main()
