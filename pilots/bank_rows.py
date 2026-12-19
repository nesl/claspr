"""The bank files: the per-pilot manifest.json, DET boxes added to it, and bank.jsonl with the lane files rewritten from all manifests. No CARLA; pilots/dump_bank.py re-exports every name."""
import json
import os


from pilots.bank_geometry import iou


BEFORE_S, AFTER_S, EVERY_S, MAX_OFFSET_S = 3.0, 2.0, 0.25, 0.06
DET_IOU = 0.3


def objects_of(keys):
    """Every object in view of a frame, for the per-object cue gate: ``[{key, box, distance_m}]``, a group (the cones) as one entry per member."""
    out = []
    for name, key in keys.items():
        for m in key.get("members") or [key]:
            out.append({"key": name, "box": m.get("box"), "distance_m": m.get("distance_m")})
    return out


def flat_fields(keys):
    """The visibility fields of every key actor for a frame entry or a bank row, as ``<name>_px_h, <name>_visible_px, _visible_frac, _occl_frac, _visible,
    _dist_m, _ttc_s``; the B3 child (``fm_offline``'s) keeps ``child_px_h`` and ``child_dist_m`` but the rest unprefixed: ``visible_px, visible_frac, occl_frac, visible, ttc_s``."""
    out = {}
    for name, key in keys.items():
        for field, src in (("px_h", "px_h"), ("visible_px", "visible_px"), ("visible_frac", "visible_frac"), ("occl_frac", "occl_frac"),
                           ("visible", "visible"), ("dist_m", "distance_m"), ("ttc_s", "ttc_s")):
            bare = name == "child" and field not in ("px_h", "dist_m")
            out[field if bare else "{}_{}".format(name, field)] = key.get(src)
        for extra in ("arm_px", "wrist_dz_m", "gap_m"):
            if extra in key:
                out["{}_{}".format(name, extra)] = key[extra]
    return out


def merge_manifest(path, pilot, entry, entries):
    """Replace this (variant, seed) in the pilot's manifest (an atomic write)."""
    data = {"pilot": pilot, "frame_every_s": EVERY_S, "window_s": [-BEFORE_S, AFTER_S], "runs": [], "frames": []}
    if os.path.exists(path):
        data = json.load(open(path))
    same = lambda r: (r.get("level"), r["variant"], r["seed"]) == (entry["level"], entry["variant"], entry["seed"])
    data["runs"] = sorted([r for r in data["runs"] if not same(r)] + [entry], key=lambda r: (r["level"], r["seed"], r["variant"]))
    data["frames"] = sorted([f for f in data["frames"] if not same(f)] + entries, key=lambda f: (f["level"], f["seed"], f["variant"], f["k"]))
    json.dump(data, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    return data


# ---- DET boxes (no CARLA: the detector is the arm server's)
def attach_det(manifest_path, detect, bank_dir=None, min_iou=DET_IOU):
    """Run ``detect(bgr) -> [{cls, conf, box}]`` on every frame; ``det`` of a frame: per key actor the detection with the best IoU >= ``min_iou``
    with its GT box, else None (the detector has no box for it: a cone, a ball)."""
    import cv2

    data = json.load(open(manifest_path))
    bank_dir = bank_dir or os.path.dirname(manifest_path)
    for frame in data["frames"]:
        bgr = cv2.imread(os.path.join(bank_dir, frame["file"]))
        dets = detect(bgr)
        det = {}
        for name, key in frame["keys"].items():
            best = max(((iou(key["box"], d["box"]), d) for d in dets), key=lambda x: x[0], default=(0.0, None)) if key["box"] else (0.0, None)
            det[name] = {"box": list(best[1]["box"]), "cls": best[1]["cls"], "conf": best[1]["conf"], "iou": best[0]} if best[0] >= min_iou else None
        frame["det"], frame["n_detections"] = det, len(dets)
    json.dump(data, open(manifest_path + ".tmp", "w"), indent=1)
    os.replace(manifest_path + ".tmp", manifest_path)
    return data


# ---- the bank file for pilots.fm_offline
PRIMARY = {"b3": ("child", "prop"), "a1": ("ambulance", "walker")}      # the key actor whose box and distance a frame carries (default: the first of KEYS)


def frame_id(pilot, frame):
    base = "{}_{}_{}_s{}_{:+d}".format(pilot, frame["level"], frame["variant"], frame["seed"], frame["k"])
    return base + "_h%d" % frame["history_j"] if frame.get("history_j") else base      # a history frame: the scored frame k, j steps earlier


def write_lanes_px(manifest_path, pilot):
    """``lanes_px.json`` next to a pilot's manifest: ``{bank frame id: {lane, lane_full, ego_width_m}}`` (offline DET: ``fm_loop.scene_from_bank``)."""
    frames = json.load(open(manifest_path))["frames"]
    path = os.path.join(os.path.dirname(manifest_path), "lanes_px.json")
    json.dump({frame_id(pilot, f): f["lanes_px"] for f in frames if f.get("lanes_px")}, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


def bank_rows(manifest_path, pilot, hazard_variants, by_time=False):
    """``bank.jsonl`` rows of one pilot manifest: id, pilot, variant, seed, t (s since the run start), image (relative to the bank root), label, gt_box,
    dist_m, det_box, group (hazard | control), instruction (C1 only; else None), and t_from_onset_s (negative before the onset; tools/cue_gate.py skips those). ``by_time``: a pilot with no control variant (C1, C2): its frames
    before the onset (``t_from_onset_s`` < 0) are the control group, the others the hazard group."""
    data = json.load(open(manifest_path))
    runs = {(r["level"], r["variant"], r["seed"]): r for r in data["runs"]}
    rows = []
    for f in data["frames"]:
        run = runs[(f["level"], f["variant"], f["seed"])]
        name = next((n for n in PRIMARY.get(pilot, ()) + tuple(f["keys"]) if n in f["keys"]), None)
        key = f["keys"].get(name) or {}
        det = (f.get("det") or {}).get(name)
        rows.append({"id": frame_id(pilot, f), "pilot": pilot, "variant": f["variant"],
                     "seed": f["seed"], "t": (run["onset_t_rel"] or 0.0) + f["t_from_onset_s"], "image": "{}/{}".format(pilot, f["file"]),
                     "label": f["label"], "gt_box": key.get("box"), "dist_m": key.get("distance_m"), "det_box": det["box"] if det else None,
                     "group": ("hazard" if f["t_from_onset_s"] >= 0 else "control") if by_time else ("hazard" if f["variant"] in hazard_variants else "control"),
                     "instruction": run["params"].get("instruction"), "t_from_onset_s": f["t_from_onset_s"], "render_version": run.get("provenance", {}).get("sheet"),
                     "objects": objects_of(f["keys"]), **({"roi_xyxy": run["params"]["roi_xyxy"]} if run["params"].get("roi_xyxy") else {}), "ego_yaw_deg": ((f.get("pose") or {}).get("ego") or [None] * 5)[4], **flat_fields(f["keys"]), **{k: v for k, v in f.items() if k in ("history_only", "history_j", "before_window", "early", "shared_by_variants", "target_bg_dE", "target_occluded", "occluder", "occlusion_method") or k.startswith(("label_", "region_text_", "instruction_"))}})
    return rows


def write_bank(root):
    """``<root>/bank.jsonl`` from the manifest of every pilot directory under ``root`` (an atomic write)."""
    from pilots.fm_offline import CONTROL_VARIANT, HAZARD

    rows = []
    for pilot in sorted(os.listdir(root)):
        path = os.path.join(root, pilot, "manifest.json")
        if os.path.exists(path):
            rows += bank_rows(path, pilot, HAZARD[pilot], by_time=pilot not in CONTROL_VARIANT)
            write_lanes_px(path, pilot)
    with open(os.path.join(root, "bank.jsonl.tmp"), "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(os.path.join(root, "bank.jsonl.tmp"), os.path.join(root, "bank.jsonl"))
    return rows
