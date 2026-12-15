"""Phantom-brake check for one SB run (offline, from server_frames.csv + frames.csv + gt_frames.csv).
A run is a phantom brake if the brake fired and NO frame of the firing set (server trigger_hit_frames) has a detection that matches the
projected GT box (IoU >= 0.3 and GT visible). For decision-mode VLM rungs (synthetic full-frame box) the match is just gt_visible.
  python -m runners.orin.phantom_offline RUN_DIR [GT_CSV]  -> prints json; also used by orin_fm_summary"""
import csv, json, os, sys
TARGET = {"car", "truck", "motorcycle", "bicycle", "person", "vehicle"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def check(run, gt_csv, decision=False, roi=(300, 500), conf=0.3):
    srv = {int(r["frame_id"]): r for r in csv.DictReader(open(os.path.join(run, "server_frames.csv")))}
    fr = {int(r["frame_id"]): r for r in csv.DictReader(open(os.path.join(run, "frames.csv")))}
    gt = {int(r["cap_idx"]): r for r in csv.DictReader(open(gt_csv))}
    fired = [r for r in srv.values() if r["trigger_hit_frames"]]
    if not fired:
        return {"braked": False, "phantom": None}
    ids = json.loads(fired[0]["trigger_hit_frames"])
    matches = []
    for i in ids:
        g = gt.get(int(fr[i]["cap_idx"])) if i in fr else None
        if g is None or int(float(g["gt_visible"])) != 1:
            matches.append(False); continue
        if decision:
            matches.append(True); continue
        gb = [float(g[k]) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")]
        ok = False
        for d in json.loads(srv[i]["detections"]):
            if d["cls"].lower() in TARGET and d["conf"] > conf and iou((d["x1"], d["y1"], d["x2"], d["y2"]), gb) >= 0.3:
                ok = True
        matches.append(ok)
    return {"braked": True, "firing_frames": ids, "firing_matches": matches, "phantom": not any(matches)}


if __name__ == "__main__":
    run = sys.argv[1]
    gt = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(run))), "frames", os.path.basename(run), "gt_frames.csv")
    print(json.dumps(check(run, gt, decision="decision" in run)))
