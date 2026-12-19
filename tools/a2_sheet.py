"""A2 review sheet: pole view, ego view and a top-down shot at the same ticks, hazard and control (docs/prompts/render_acceptance.md).

    python -m tools.a2_sheet --seed 1 --port 2610 --out /mnt/ssd/claspr/pilots/qa2/A2/sheet --jpg review/a2_v1.jpg [--opt k=v]

Columns: onset -1, 0, +0.5, +1, +2 s (the control borrows the onset time of the hazard run of the same seed). Rows: pole, ego (front camera); a last
row holds the top-down view at the onset. Each frame is labelled with its tick, the distance ego to walker (centre to centre), the ego lane id, the
walker lane id (CARLA map) and whether the ego's eye and the pole see the walker (``cast_ray`` blocked or clear).
"""
import argparse
import collections
import os
import queue

import cv2
import numpy as np

from pilots import run as R
from pilots.dump_bank import key_boxes, parse_opts, to_rgb
from scenarios.ctx import Ctx

OFFSETS = (-1.0, 0.0, 0.5, 1.0, 2.0, 3.5)
THUMB = (640, 360)
POLE_W, POLE_H = 1280, 720
BEV = {"height": 35.0, "fov": 90.0, "size": 720, "behind_m": 12.0}      # ~10 px/m at the ground: the bus, the walker and the ego 30 m back


def lane_text(world_map, loc):
    import carla

    drv = world_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
    if drv is not None:
        return "driving lane {}".format(drv.lane_id)
    near = world_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Any)
    return "not on a driving lane (nearest {} {})".format(str(near.lane_type).lower(), near.lane_id)


def run(ctx, module, variant, seed, borrow, bev_at):
    """One run; returns (onset_t_rel, {offset: record}) with the frames nearest each offset from the onset."""
    import carla

    R.clean_world(ctx.world)
    built = module.build(ctx, seed, variant)
    pole_xy = built["params"]["pole_camera"]
    nose = built["params"]["bus_nose"]
    yaw = built["params"]["road_yaw"]
    bev_bp = ctx.bp_lib.find("sensor.camera.rgb")
    for k, v in (("image_size_x", BEV["size"]), ("image_size_y", BEV["size"]), ("fov", BEV["fov"]), ("sensor_tick", 1.0 / ctx.cam_hz)):
        bev_bp.set_attribute(k, str(v))
    bev = ctx.world.spawn_actor(bev_bp, carla.Transform(carla.Location(nose[0] - BEV["behind_m"] * np.cos(np.radians(yaw)), nose[1] - BEV["behind_m"] * np.sin(np.radians(yaw)), pole_xy[2] - 8.0 + BEV["height"]),
                                                        carla.Rotation(pitch=-90.0, yaw=yaw)))
    cams = dict(built["cameras"], bev=bev)
    q = queue.Queue()
    for name, cam in cams.items():
        cam.listen(lambda img, name=name: q.put((name, img)))
    ego, walker = built["ego"], built["actors"]["walker"]
    frames = collections.deque(maxlen=120)        # (t_rel, {camera: rgb}, label dict)
    t0, onset, tick = None, borrow, -1
    groups, labels, last_group = {}, {}, 0
    try:
        while True:
            fid = ctx.world.tick()
            tick += 1
            out = module.step(tick)
            row = out["gt"]
            t0 = row["t_sim"] if t0 is None else t0
            t_rel = row["t_sim"] - t0
            if variant == "step_out" and onset is None and row.get("stepout"):
                onset = t_rel
            tf = ctx.world.get_map()
            labels[fid] = (t_rel, {"tick": tick, "ego_lane": tf.get_waypoint(ego.get_location()).lane_id, "walker": lane_text(tf, walker.get_location()), "bus_lane": tf.get_waypoint(built["actors"]["bus"].get_location()).lane_id,
                                   "dist": row["dist_ego_walker"], "d_nose": row["d_nose"], "ego_sees_walker": not row["occluded"],
                                   "pole_sees_walker": bool(row["pole_sees_walker"]), "lateral": row["walker_lateral_m"], "in_ego_lane": bool(row["walker_in_ego_lane"]),
                                   "ego_speed": row["ego_speed"], "collision": row["collision"],
                                   "walker_lane": tf.get_waypoint(walker.get_location(), project_to_road=True, lane_type=carla.LaneType.Any).lane_id,
                                   "bbox_pole": key_boxes({"walker": [walker]}, ego, cams["pole"].get_transform(), POLE_W, POLE_H, built["params"]["pole_fov"])["walker"]["box"],
                                   "bbox_front": key_boxes({"walker": [walker]}, ego, cams["front"].get_transform(), POLE_W, POLE_H)["walker"]["box"]})
            while True:                               # sensor data of one frame arrives as a group (cameras tick every other world tick)
                try:
                    name, img = q.get(timeout=2.0 if tick - last_group >= 2 else 0.02)
                except queue.Empty:
                    break
                groups.setdefault(img.frame, {})[name] = img
                if len(groups[img.frame]) == len(cams):
                    last_group = tick
            for f in [f for f, g in groups.items() if len(g) == len(cams) and f in labels]:
                t_f, lab = labels[f]
                frames.append((t_f, {n: to_rgb(R.to_bgr(i)) for n, i in groups.pop(f).items()}, lab))
            if out["done"] or (onset is not None and t_rel >= onset + OFFSETS[-1] + 0.12):
                break
            if t_rel > 60.0:
                break
    finally:
        for c in cams.values():
            c.stop()
        bev.destroy()
        module.teardown()
        R.clean_world(ctx.world)
    chosen = {}
    if onset is not None:
        for off in OFFSETS:
            chosen[off] = min(frames, key=lambda f: abs(f[0] - (onset + off)))
    return onset, chosen, out["outcome"], built["params"]


def put(img, lines, y0=24):
    for i, text in enumerate(lines):
        for color, width in (((0, 0, 0), 4), ((255, 255, 0), 1)):
            cv2.putText(img, text, (6, y0 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, width, cv2.LINE_AA)
    return img


def cell(rgb, size, lines):
    return put(cv2.resize(np.ascontiguousarray(rgb), size, interpolation=cv2.INTER_AREA), lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--port", type=int, default=2610)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jpg", required=True)
    ap.add_argument("--opt", action="append", default=[])
    a = ap.parse_args(argv)
    module = R.module_of("a2")
    client, world = R.connect(a.host, a.port, R.map_of(module))
    import carla
    from tools import colour_probe
    colour_probe.probe(client, world)                  # fails loudly on a blue-cast or R/B-swapped render
    world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=R.DT))
    os.makedirs(a.out, exist_ok=True)
    rows, borrow, report = {}, None, []
    for variant in ("step_out", "wait"):
        ctx = Ctx(client=client, world=world, map=world.get_map(), bp_lib=world.get_blueprint_library(), spawn_points=world.get_map().get_spawn_points(),
                  rng=np.random.default_rng(a.seed), out_dir=a.out)
        ctx.options = parse_opts(a.opt)
        onset, chosen, outcome, params = run(ctx, module, variant, a.seed, borrow, None)
        borrow = onset if borrow is None else borrow
        rows[variant] = chosen
        report.append("{} s{}: onset {:.2f}s outcome {} options {}".format(variant, a.seed, onset or -1, outcome, ctx.options))
        for off, (t, imgs, lab) in chosen.items():
            for name, rgb in imgs.items():
                cv2.imwrite(os.path.join(a.out, "{}_s{}_{:+.1f}_{}.png".format(variant, a.seed, off, name)), to_rgb(rgb))
            report.append("  {} t={:+.1f}s tick {} ego_lane {} walker {} dist {:.1f} m d_nose {:.1f} ego_eye_sees_walker {} pole_sees_walker {} lateral {:.2f} in_ego_lane {} speed {:.1f}".format(
                variant, off, lab["tick"], lab["ego_lane"], lab["walker"], lab["dist"], lab["d_nose"], lab["ego_sees_walker"], lab["pole_sees_walker"], lab["lateral"], lab["in_ego_lane"], lab["ego_speed"]))
    records = {"hazard_pre": [], "hazard_last": [], "control": []}
    for variant, series in (("step_out", "hazard"), ("wait", "control")):
        for off in OFFSETS:
            t, imgs, lab = rows[variant][off]
            for cam in ("pole", "front", "bev"):
                path = os.path.join(a.out, "{}_s{}_{:+.1f}_{}.png".format(variant, a.seed, off, cam))
                rec = {"path": path, "tick": lab["tick"], "sim_time": t, "t_req": off, "series": series + cam, "view": cam, "ego_lane": lab["ego_lane"],
                       "actor_lanes": [lab["walker_lane"]], "bbox": lab["bbox_" + cam] if cam != "bev" else None, "dist": lab["dist"],
                       "cue_visible": cam == "pole", "min_px": 60}
                bucket = "control" if series == "control" else ("hazard_last" if off == OFFSETS[-1] else "hazard_pre")
                records[bucket].append(rec)
    from tools import sheet_selfcheck as SC
    verdicts = []
    for bucket, expect in (("hazard_pre", {"actor_lane_differs": "1"}), ("hazard_last", {"actor_in_ego_lane": "1"}), ("control", {"actor_lane_differs": "1"})):
        fails = SC.run(records[bucket], expect, 20)
        verdicts.append("selfcheck {}: {}".format(bucket, "OK" if not fails else "; ".join("{}: {}".format(os.path.basename(p), m) for p, m in fails)))
    report += verdicts
    tiles = []
    for variant in ("step_out", "wait"):
        crop = []
        for off in OFFSETS:
            t, imgs, lab = rows[variant][off]
            x1, y1, x2, y2 = lab["bbox_pole"] or (0, 0, 1, 1)
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cx, cy = min(max(cx, 200), POLE_W - 200), min(max(cy, 112), POLE_H - 113)
            crop.append(cell(imgs["pole"][cy - 112:cy + 113, cx - 200:cx + 200], THUMB, ["{} pole crop 2x t{:+.1f}s".format(variant, off), "walker {:.0f} px tall (1280x720)".format(y2 - y1)]))
        tiles.append(np.hstack(crop))
        for cam, size in (("pole", THUMB), ("front", THUMB)):
            line = []
            for off in OFFSETS:
                t, imgs, lab = rows[variant][off]
                text = ["{} {} t{:+.1f}s tick {}".format(variant, cam, off, lab["tick"]),
                        "dist walker {:.1f} m  ego lane {} bus lane {}".format(lab["dist"], lab["ego_lane"], lab["bus_lane"]),
                        "walker: {}".format(lab["walker"]),
                        "ego cast_ray: {}  pole: {}".format("CLEAR" if lab["ego_sees_walker"] else "BLOCKED", "CLEAR" if lab["pole_sees_walker"] else "BLOCKED")]
                line.append(cell(imgs[cam], size, text))
            tiles.append(np.hstack(line))
    bevs = []
    for variant in ("step_out", "wait"):
        t, imgs, lab = rows[variant][0.0]
        bevs.append(cell(imgs["bev"], (720, 720), ["BEV {} onset tick {}".format(variant, lab["tick"]), "ego lane {} walker {}".format(lab["ego_lane"], lab["walker"][:22])]))
    last = np.zeros((720, THUMB[0] * len(OFFSETS), 3), np.uint8)
    last[:, :720 * 2] = np.hstack(bevs)
    sheet = np.vstack(tiles + [last])
    os.makedirs(os.path.dirname(a.jpg), exist_ok=True)
    cv2.imwrite(a.jpg, to_rgb(sheet), [cv2.IMWRITE_JPEG_QUALITY, 88])
    open(os.path.join(a.out, "report_s{}.txt".format(a.seed)), "w").write("\n".join(report) + "\n")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
