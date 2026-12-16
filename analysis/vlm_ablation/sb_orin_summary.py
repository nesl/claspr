"""Summary table of the SB-on-Orin VLM runs -> results/summaries/orin_vlm_variants.md (python -m analysis.vlm_ablation.sb_orin_summary)."""
import glob, json, os
import numpy as np
R = "results/vlm_sb_orin/SB"
K = ["first_detection_distance_m", "e2e_ms_p50", "server_processing_ms_trigger", "stop_bumper_gap_m"]
rows = {}
for f in sorted(glob.glob(R + "/*/summary.json")):
    s = json.load(open(f)); m = json.load(open(os.path.dirname(f) + "/run_meta.json"))
    rows.setdefault((m["model"], int(m["speed_mph"]), m["obstacle"]), []).append(s)
L = ["# SB on the real Orin: VLM variants (auto-generated)", "", "| rung | cell | n | collisions | first det. m (mean) | e2e p50 ms | server ms | stop gap m |", "|---|---|---|---|---|---|---|---|"]
for (mo, sp, ob), ss in sorted(rows.items()):
    mean = lambda k: ("%.1f" % np.mean([x[k] for x in ss if x.get(k) is not None])) if any(x.get(k) is not None for x in ss) else "-"
    L.append("| %s | %d mph %s | %d | %d | %s | %s | %s | %s |" % (mo, sp, ob, len(ss), sum(bool(x.get("collided")) for x in ss), *[mean(k) for k in K]))
L += ["", "Note: the orin agent also ran one florence2_base_roi 40 mph car rep1 (08:30, OK; /home/pragya/claspr-wt/orin/results/orin_vlm). It is NOT included here: all 20 rows come from sb_orin_vlm.py (same settings, rep1 with frames)."]
L += ["", "SUSPECT (Orin runs started at/after 09:44 on 12-16, to be redone after the Orin cleanup): none. All 20 runs started 08:29-09:15 and the driver finished at 09:16."]
open("results/summaries/orin_vlm_variants.md", "w").write("\n".join(L) + "\n")
