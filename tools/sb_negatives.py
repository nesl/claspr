"""SB frame sequences without the obstacle, on the ego path of the recorded positive runs.

    python -m tools.sb_negatives render  --out DIR [--port 2670] [--seq NAME ...]
    python -m tools.sb_negatives check   --out DIR --seq NAME [--port 2670]
    python -m tools.sb_negatives sheets  --out DIR
    python -m tools.sb_negatives replay_pos --out DIR [--port 2670]   (positives through the same replay, pos_replay/)
    python -m tools.sb_negatives regrade --out DIR     (in_ego_path of pos_gt from the recorded poses, no rendering)

The SB runs are one closed-loop drive each (static obstacle, Town05, no traffic), so the only run-to-run state is
the ego path. Each negative replays the recorded camera pose of every captured frame (gt_frames.csv) in synchronous
mode with the obstacle never spawned and every other actor kept; nothing in the scene depends on a seed.
neg/<seq>/gt_frames.csv carries the SB columns (obstacle blank) plus actors_json: per frame the box, lane id,
in-ego-path flag and dist_cam_surface_m of every other actor. actors.csv (cap_idx, actor_id, x1..y2, dist_m, lane_id, in_ego_path) is the scorer's per-actor GT; pos_gt/<seq>/ holds
the same file with the obstacle added plus obstacle_gt.csv (box height in px; no occlusion model, geom_visible is the projection test only). check renders one
sequence with and without the obstacle and compares both with the saved frames.
"""
import argparse
import csv
import glob
import json
import os
import queue

import numpy as np
from PIL import Image, ImageDraw

from runners import geometry as geo
from runners.paths import DATA, ROOT

SEQ_GT = os.path.join(DATA, "handoff/gt_for_orin2/seq_gt")
FRAMES = os.path.join(DATA, "results_media/main/frames")
WARMUP_TICKS = 60
TICKS_PER_FRAME = 2
DT = 0.05
SHEET_COLS = 6
ACTORS_OUT = "cap_idx,actor_id,x1,y1,x2,y2,dist_m,lane_id,in_ego_path".split(",")
GT_OUT = ("cap_idx,dist_cam_surface_m,gt_x1,gt_y1,gt_x2,gt_y2,box_h_px,box_h_raw_px,geom_visible,actors_json").split(",")


def sequences():
    return sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(SEQ_GT, "SB_*", "gt_frames.csv")))


def read_poses(seq):
    return list(csv.DictReader(open(os.path.join(SEQ_GT, seq, "gt_frames.csv"))))


def pose_tf(row, prefix):
    from carla import Location, Rotation, Transform
    k = lambda n: float(row[prefix + n])                                       # noqa: E731
    cam = prefix == "cam_"
    return Transform(Location(x=k("x"), y=k("y"), z=k("z")),
                     Rotation(pitch=k("pitch") if cam else 0.0, yaw=k("yaw"), roll=k("roll") if cam else 0.0))


def cam_matrix(row):
    return geo.tf_matrix(*[float(row["cam_" + n]) for n in ("x", "y", "z")], pitch=float(row["cam_pitch"]),
                         yaw=float(row["cam_yaw"]), roll=float(row["cam_roll"]))


def obstacle_item(row):
    m = geo.tf_matrix(float(row["obs_x"]), float(row["obs_y"]), float(row["obs_z"]), yaw=float(row["obs_yaw"]))
    return {"id": "obstacle", "type": "obstacle", "matrix": m, "bb_loc": [float(row["obs_bb_c" + a]) for a in "xyz"],
            "bb_ext": [float(row["obs_ext_" + a]) for a in "xyz"]}


EGO_HALF_WIDTH = 1.0 + 0.5   # ego half-width plus margin, m


def in_ego_path(ego_row, item):
    """1 when the footprint of the box overlaps the strip the ego sweeps ahead along its heading."""
    ego = np.array([float(ego_row["ego_" + a]) for a in "xyz"])
    rot = geo.rot_matrix(0.0, float(ego_row["ego_yaw"]), 0.0)
    rel = (geo.bbox_corners_world(item["matrix"], item["bb_loc"], item["bb_ext"]) - ego) @ rot
    ahead, lat = rel[:, 0], rel[:, 1]
    return int(ahead.max() > 0 and lat.max() > -EGO_HALF_WIDTH and lat.min() < EGO_HALF_WIDTH)


def lane_info(world, item):
    """(road_id, lane_id) of the map waypoint under the actor."""
    import carla
    wp = world.get_map().get_waypoint(carla.Location(*[float(c) for c in item["matrix"][:3, 3]]))
    return wp.road_id, wp.lane_id


def actor_records(world, row, items, cam_cfg):
    """Per actor: projected box, lane id, in-ego-path flag and distance from the camera to the box surface."""
    cam_m = cam_matrix(row)
    out = []
    for it in items:
        corners = geo.bbox_corners_world(it["matrix"], it["bb_loc"], it["bb_ext"])
        pj = geo.project_box(corners, cam_m, cam_cfg["width"], cam_cfg["height"], cam_cfg["fov"])
        d, _ = geo.point_to_box_distance(cam_m[:3, 3], it["matrix"], it["bb_loc"], it["bb_ext"])
        road, lane = lane_info(world, it)
        out.append({"id": it["id"], "type": it["type"], "road_id": road, "lane_id": lane, "in_ego_path": in_ego_path(row, it),
                    "visible": int(pj["visible"]), "x1": pj["x1"], "y1": pj["y1"], "x2": pj["x2"], "y2": pj["y2"],
                    "dist_cam_surface_m": d})
    return out


def gt_row(row, cam_cfg):
    it = obstacle_item(row)
    pj = geo.project_box(geo.bbox_corners_world(it["matrix"], it["bb_loc"], it["bb_ext"]), cam_matrix(row),
                         cam_cfg["width"], cam_cfg["height"], cam_cfg["fov"])
    return {"cap_idx": row["cap_idx"], "dist_cam_surface_m": row["dist_cam_surface_m"],
            "gt_x1": pj["x1"], "gt_y1": pj["y1"], "gt_x2": pj["x2"], "gt_y2": pj["y2"],
            "box_h_px": (pj["y2"] - pj["y1"]) if pj["visible"] else 0.0,
            "box_h_raw_px": (pj["y2_raw"] - pj["y1_raw"]) if pj["in_front"] else 0.0,
            "geom_visible": int(pj["visible"])}


def actor_csv_rows(cap_idx, records):
    return [{"cap_idx": cap_idx, "actor_id": r["id"], "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"],
             "dist_m": r["dist_cam_surface_m"], "lane_id": r["lane_id"], "in_ego_path": r["in_ego_path"]} for r in records]


def negative_row(row, columns, actors):
    r = {c: row[c] for c in columns}
    r.update({c: "" for c in columns if c.startswith(("gt_x", "gt_y", "obs_"))})
    r.update(gt_in_front=0, gt_visible=0, gt_area_px=0.0, gt_area_raw_px=0.0, gt_truncated_frac="",
             dist_cam_surface_m="", dist_cam_centre_m="", bumper_gap_m="", sent_frame_id=-1,
             actors_json=json.dumps(actors))
    return r


def midpoint(a, b):
    """Row halfway between two pose rows (x, y, z, pitch, yaw, roll of the camera and ego)."""
    return {k: str((float(a[k]) + float(b[k])) / 2) for k in b if k.startswith(("cam_", "ego_")) and k[4:] in ("x", "y", "z", "pitch", "yaw", "roll")}


class Scene:
    """CARLA in synchronous mode with the SB map and weather; the ego is a physics-free actor moved to each pose."""

    def __init__(self, port, with_obstacle):
        import carla
        import yaml
        self.carla = carla
        self.scn = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/SB.yaml")))
        client = carla.Client("127.0.0.1", port)
        client.set_timeout(120.0)
        self.world = world = client.load_world(self.scn["carla"]["map"])
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, DT
        world.apply_settings(s)
        w = self.scn["carla"]["weather"]
        world.set_weather(carla.WeatherParameters(
            cloudiness=w["cloudiness"], precipitation=w["precipitation"], wind_intensity=w["wind"],
            sun_altitude_angle=w["sun_altitude"], sun_azimuth_angle=w["sun_azimuth"]))
        lib = world.get_blueprint_library()
        self.others = [a for a in world.get_actors() if "vehicle" in a.type_id or "walker" in a.type_id]
        self.ego = world.spawn_actor(lib.find("vehicle.audi.tt"), carla.Transform(carla.Location(0, 0, 50)))
        self.ego.set_simulate_physics(False)
        self.obstacle = None
        if with_obstacle:
            o = self.scn["obstacle"]
            bp = lib.filter(o["car"])[0]
            bp.set_attribute("color", "255,0,0")
            sp = o["spawn"]
            self.obstacle = world.spawn_actor(bp, carla.Transform(
                carla.Location(x=sp["x"], y=sp["y"], z=sp["z"]), carla.Rotation(yaw=sp["yaw"])))
            self.obstacle.set_simulate_physics(False)
        cam = self.scn["camera"]
        bp = lib.find("sensor.camera.rgb")
        for k, v in (("image_size_x", cam["width"]), ("image_size_y", cam["height"]), ("fov", cam["fov"])):
            bp.set_attribute(k, str(v))
        self.camera = world.spawn_actor(bp, carla.Transform(carla.Location(0, 0, 50)))
        self.images = queue.Queue()
        self.camera.listen(self.images.put)

    def other_items(self):
        return [{"id": a.id, "type": a.type_id, "matrix": np.array(a.get_transform().get_matrix()),
                 "bb_loc": [a.bounding_box.location.x, a.bounding_box.location.y, a.bounding_box.location.z],
                 "bb_ext": [a.bounding_box.extent.x, a.bounding_box.extent.y, a.bounding_box.extent.z]}
                for a in self.others]

    def tick(self):
        frame = self.world.tick()
        while True:
            img = self.images.get(timeout=60)
            if img.frame == frame:
                return img

    def place(self, row):
        self.ego.set_transform(pose_tf(row, "ego_"))
        self.camera.set_transform(pose_tf(row, "cam_"))

    def warmup(self, row):
        self.place(row)
        for _ in range(WARMUP_TICKS):
            self.tick()

    def render(self, row, prev=None):
        """BGR array of the frame at the recorded camera pose; with ``prev`` the first tick sits halfway from the previous pose, so the
        camera moves between ticks as it did in the run (motion blur, temporal AA history)."""
        for t in range(TICKS_PER_FRAME):
            self.place(midpoint(prev, row) if prev is not None and t == 0 else row)
            img = self.tick()
        want, got = pose_tf(row, "cam_").location, img.transform.location
        if abs(got.x - want.x) + abs(got.y - want.y) > 0.02:
            raise RuntimeError("camera not at the recorded pose in frame %s" % row["cap_idx"])
        return np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))[:, :, :3].copy()

    def close(self):
        self.camera.stop()
        for a in (self.camera, self.ego, self.obstacle):
            if a is not None:
                a.destroy()
        s = self.world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = False, None
        self.world.apply_settings(s)


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def render(a):
    import cv2
    seqs = a.seq or sequences()
    scene = Scene(a.port, with_obstacle=False)
    cam = scene.scn["camera"]
    json.dump({"width": cam["width"], "height": cam["height"], "fov_deg": cam["fov"], "camera_mount": cam["pose"],
               "obstacle_type": None, "vlm_input": "the saved frame, %dx%d" % (cam["width"], cam["height"]),
               "image_format": "lossless PNG, BGR on disk (cv2.imread gives the array the SB runs saved)"},
              open(os.path.join(a.out, "frames_meta.json"), "w"), indent=1)
    try:
        for n, seq in enumerate(seqs, 1):
            poses = read_poses(seq)
            d = os.path.join(a.out, "neg_moving" if a.moving else "neg", seq)
            os.makedirs(d, exist_ok=True)
            scene.warmup(poses[0])
            neg_rows, pos_rows, neg_actors, pos_actors = [], [], [], []
            others = scene.other_items()
            for i, r in enumerate(poses):
                cv2.imwrite(os.path.join(d, "cap_%05d.png" % int(r["cap_idx"])), scene.render(r, poses[i - 1] if a.moving and i else None), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                rec = actor_records(scene.world, r, [obstacle_item(r)] + others, cam)
                neg_rows.append(negative_row(r, list(poses[0]), rec[1:]))
                pos_rows.append({**gt_row(r, cam), "actors_json": json.dumps(rec)})
                neg_actors += actor_csv_rows(r["cap_idx"], rec[1:])
                pos_actors += actor_csv_rows(r["cap_idx"], rec)
            write_csv(os.path.join(d, "gt_frames.csv"), list(poses[0]) + ["actors_json"], neg_rows)
            os.makedirs(os.path.join(a.out, "pos_gt", seq), exist_ok=True)
            write_csv(os.path.join(d, "actors.csv"), ACTORS_OUT, neg_actors)
            write_csv(os.path.join(a.out, "pos_gt", seq, "obstacle_gt.csv"), GT_OUT, pos_rows)
            write_csv(os.path.join(a.out, "pos_gt", seq, "actors.csv"), ACTORS_OUT, pos_actors)
            print("[%d/%d] %s %d frames" % (n, len(seqs), seq, len(poses)), flush=True)
    finally:
        scene.close()


def replay_pos(a):
    """The positives through the same replay path as the negatives (obstacle spawned): pos_replay/<seq>/{cap_*.png,gt_frames.csv}."""
    import cv2
    scene = Scene(a.port, with_obstacle=True)
    try:
        for n, seq in enumerate(a.seq or sequences(), 1):
            poses = read_poses(seq)
            d = os.path.join(a.out, "pos_replay_moving" if a.moving else "pos_replay", seq)
            os.makedirs(d, exist_ok=True)
            scene.warmup(poses[0])
            for i, r in enumerate(poses):
                cv2.imwrite(os.path.join(d, "cap_%05d.png" % int(r["cap_idx"])), scene.render(r, poses[i - 1] if a.moving and i else None), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            write_csv(os.path.join(d, "gt_frames.csv"), list(poses[0]), poses)
            print("[%d] %s %d frames" % (n, seq, len(poses)), flush=True)
    finally:
        scene.close()


def regrade(a):
    """Rewrite in_ego_path of pos_gt from the recorded poses, without rendering (lane ids are kept)."""
    for seq in sequences():
        poses = read_poses(seq)
        d = os.path.join(a.out, "pos_gt", seq)
        rows = list(csv.DictReader(open(os.path.join(d, "obstacle_gt.csv"))))
        for r, pose in zip(rows, poses):
            recs = json.loads(r["actors_json"])
            for rec in recs:
                rec.pop("ray_visible_frac", None)
                rec["in_ego_path"] = in_ego_path(pose, obstacle_item(pose)) if rec["id"] == "obstacle" else rec["in_ego_path"]
            r["actors_json"] = json.dumps(recs)
        write_csv(os.path.join(d, "obstacle_gt.csv"), GT_OUT, [{k: r[k] for k in GT_OUT} for r in rows])
        write_csv(os.path.join(d, "actors.csv"), ACTORS_OUT,
                  [row for r in rows for row in actor_csv_rows(r["cap_idx"], json.loads(r["actors_json"]))])


def check(a):
    poses = read_poses(a.seq)
    out = {}
    for name, with_obs in (("pos", True), ("neg", False)):
        sc = Scene(a.port, with_obstacle=with_obs)
        try:
            sc.warmup(poses[0])
            out[name] = [sc.render(r) for r in poses]
            cam = sc.scn["camera"]
        finally:
            sc.close()
    orig = [np.array(Image.open(os.path.join(FRAMES, a.seq, "cap_%05d.png" % int(r["cap_idx"]))).convert("RGB"))[:, :, ::-1]
            for r in poses]
    lines = ["# SB negative check: %s (%d frames)" % (a.seq, len(poses)), "",
             "| frame | pos vs saved: mean abs | pos vs saved: share > 8 | neg vs pos away from box: mean abs | box h px |",
             "|---|---|---|---|---|"]
    for i in range(0, len(poses), max(1, len(poses) // 12)):
        p, n, o = (x[i].astype(int) for x in (out["pos"], out["neg"], orig))
        r = poses[i]
        pj = geo.project_box(geo.bbox_corners_world(*[obstacle_item(r)[k] for k in ("matrix", "bb_loc", "bb_ext")]),
                             cam_matrix(r), cam["width"], cam["height"], cam["fov"])
        away = np.ones(p.shape[:2], bool)
        if pj["visible"]:
            away[max(0, int(pj["y1"]) - 20):int(pj["y2"]) + 20, max(0, int(pj["x1"]) - 20):int(pj["x2"]) + 20] = False
        d_so = np.abs(p - o).max(axis=2)
        lines.append("| %s | %.2f | %.4f | %.2f | %.1f |" % (r["cap_idx"], d_so.mean(), (d_so > 8).mean(),
                                                           np.abs(n - p).max(axis=2)[away].mean(),
                                                           (pj["y2"] - pj["y1"]) if pj["visible"] else 0.0))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "determinism.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def sheets(a):
    neg = os.path.join(a.out, "neg")
    names = sorted(n for n in os.listdir(neg) if os.path.isdir(os.path.join(neg, n))) if os.path.isdir(neg) else []     # neg/ also holds BANK.json: a file is not a sequence
    if not names:
        raise SystemExit("sheets: %s is missing or empty: run `sb_negatives.py render --out %s` first" % (neg, a.out))
    empty = [n for n in names if not glob.glob(os.path.join(neg, n, "cap_*.png"))]
    if empty:           # a render that stopped early leaves its folder behind, and a stray file in neg/ is listed too
        raise SystemExit("sheets: no cap_*.png under %s (%s; the folder holds: %s): re-run render for them"
                         % (", ".join(os.path.join(neg, n) for n in empty[:5]), "%d of %d sequences" % (len(empty), len(names)),
                            ", ".join(sorted(os.listdir(os.path.join(neg, empty[0])))[:5]) if os.path.isdir(os.path.join(neg, empty[0])) else "not a folder"))
    w, h = 320, 240
    for k in range(0, len(names), 12):
        part = names[k:k + 12]
        sheet = Image.new("RGB", (w * SHEET_COLS, h * -(-len(part) // SHEET_COLS)))
        for j, seq in enumerate(part):
            frames = sorted(glob.glob(os.path.join(neg, seq, "cap_*.png")))
            im = Image.open(frames[len(frames) // 2]).convert("RGB").resize((w, h))
            ImageDraw.Draw(im).text((4, 4), "%s #%d" % (seq.replace("SB_", ""), len(frames) // 2), fill=(255, 255, 0))
            sheet.paste(im, ((j % SHEET_COLS) * w, (j // SHEET_COLS) * h))
        sheet.save(os.path.join(a.out, "contact_neg_%d.jpg" % (k // 12 + 1)), quality=85)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("render", "check", "sheets", "regrade", "replay_pos"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=2670)
    ap.add_argument("--seq", nargs="*")
    ap.add_argument("--moving", action="store_true", help="replay_pos: camera moves between the ticks of a frame")
    a = ap.parse_args()
    if a.cmd == "check":
        a.seq = a.seq[0]
    {"render": render, "check": check, "sheets": sheets, "regrade": regrade, "replay_pos": replay_pos}[a.cmd](a)
