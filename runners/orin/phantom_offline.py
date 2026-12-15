"""Phantom-brake check for one SB run (offline). Thin wrapper over analysis/phantom.py (the single implementation; the GT box is
projected from the logged ego pose, the gt_frames.csv argument is kept for compatibility and ignored).
Legacy semantics preserved: key "phantom" = NO frame of the firing set matches the GT (the stricter reading used in the Orin FM
report); the shared rule A (ANY firing frame unmatched) is "phantom_nomatch". For decision-mode VLM rungs (synthetic full-frame
box) a frame matches when the GT box is visible.
  python -m runners.orin.phantom_offline RUN_DIR  -> prints json; also used by orin_fm_summary"""
import json
import sys

from analysis import phantom as P


def check(run, gt_csv=None, decision=False, roi=(300, 500), conf=0.3):
    meta, fr = P.run_frames(run)
    fire = P.firing_set(fr)
    if not fire:
        return {"braked": False, "phantom": None}
    byid = {f["frame_id"]: f for f in fr}
    if decision or "decision" in meta["model"]:
        matches = [byid[i]["gt"] is not None if i in byid else False for i in fire]
    else:
        matches = [bool(byid[i]["true_hit"]) if i in byid else False for i in fire]
    return {"braked": True, "firing_frames": fire, "firing_matches": matches, "phantom": not any(matches),
            "phantom_nomatch": not all(matches)}


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1], decision="decision" in sys.argv[1])))
