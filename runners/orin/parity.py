"""Detection parity of an Orin rung vs the flash profiling run of the same frames.
  python -m runners.orin.parity FLASH_all_X.csv ORIN_all_Y.csv [conf]"""
import json, sys
import pandas as pd

def load(p):
    d = pd.read_csv(p, keep_default_na=False); d = d[d.phase == "acc"]
    return {(r.tag, r.cap_idx): json.loads(r.detections) for r in d.itertuples()}

def iou(a, b):
    ix = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])); iy = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    i = ix * iy; u = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i
    return i / u if u > 0 else 0

fl, orn = load(sys.argv[1]), load(sys.argv[2]); thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
keys = sorted(set(fl) & set(orn)); nd = nm = same = 0; cd = []
for k in keys:
    A = [d for d in fl[k] if d["conf"] > thr]; B = [d for d in orn[k] if d["conf"] > thr]
    nd += len(A); used = set(); m = 0
    for a in A:
        best = max(((iou(a, b), j) for j, b in enumerate(B) if j not in used and b["cls"] == a["cls"]), default=(0, -1))
        if best[0] >= 0.5:
            used.add(best[1]); m += 1; cd.append(abs(a["conf"] - B[best[1]]["conf"]))
    nm += m; same += int(m == len(A) == len(B))
print(json.dumps({"frames": len(keys), "flash_dets": nd, "matched_iou0.5_same_cls": nm, "match_rate": round(nm / max(nd, 1), 4),
                  "frames_identical_set": round(same / max(len(keys), 1), 4), "mean_abs_conf_diff": round(sum(cd) / max(len(cd), 1), 4), "conf_thr": thr}))
