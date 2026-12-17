"""Obstacle-free frames for false-alarm rates: the SB camera and route with nothing on the road.

    python -m runners.capture_clean --out DIR [--carla-port 2300]

The ego drives the SB approach (Town05, same spawn, camera mount, PID throttle and speed kick at y < 90)
at each of the SB speeds, with no obstacle. Frames are chosen evenly by index over each pass and written as
PNGs with a gt_frames.csv of the SB columns (gt_visible 0, nothing to project) and a sha256 manifest.
"""
import argparse
import csv
import hashlib
import json
import os
import time

import carla
import cv2
import numpy as np
import yaml

from runners import geometry as geo
from runners.paths import ROOT

MPH = 0.44704
END_Y = -110.0          # the SB obstacle is at y = -122.4; the pass ends well short of it
KICK_Y = 90.0
GT_COLUMNS = (
    "cap_idx,capture_wall,capture_sim,image_frame,cam_x,cam_y,cam_z,cam_pitch,cam_yaw,cam_roll,ego_x,ego_y,"
    "ego_z,ego_yaw,obs_x,obs_y,obs_z,obs_yaw,obs_bb_cx,obs_bb_cy,obs_bb_cz,obs_ext_x,obs_ext_y,obs_ext_z,"
    "gt_in_front,gt_visible,gt_x1,gt_y1,gt_x2,gt_y2,gt_area_px,gt_x1_raw,gt_y1_raw,gt_x2_raw,gt_y2_raw,"
    "gt_area_raw_px,gt_truncated_frac,dist_cam_surface_m,dist_cam_centre_m,bumper_gap_m,sent_frame_id"
).split(",")


def drive_pass(client, scn, speed_mph, vehicle):
    """One approach; returns [(image_frame, sim_time, wall, bgr, camera matrix, ego matrix)]."""
    world = client.load_world(scn["carla"]["map"])
    w = scn["carla"]["weather"]
    world.set_weather(carla.WeatherParameters(
        cloudiness=w["cloudiness"], precipitation=w["precipitation"], wind_intensity=w["wind"],
        sun_altitude_angle=w["sun_altitude"], sun_azimuth_angle=w["sun_azimuth"]))
    lib = world.get_blueprint_library()
    bp = lib.find("vehicle." + vehicle)
    dummy = world.spawn_actor(bp, carla.Transform(carla.Location(0, 0, 2), carla.Rotation()))
    bbox_x = dummy.bounding_box.extent.x
    dummy.destroy()
    e = scn["ego"]["spawn"]
    ego = world.spawn_actor(bp, carla.Transform(
        carla.Location(x=e["x"], y=100.0 + bbox_x, z=e["z"]), carla.Rotation(yaw=e["yaw"])))
    ego.set_autopilot(False)
    cam = scn["camera"]
    cbp = lib.find("sensor.camera.rgb")
    cbp.set_attribute("image_size_x", str(cam["width"]))
    cbp.set_attribute("image_size_y", str(cam["height"]))
    cbp.set_attribute("fov", str(cam["fov"]))
    cbp.set_attribute("sensor_tick", "%.6f" % (1.0 / cam["fps"]))
    p = cam["pose"]
    camera = world.spawn_actor(cbp, carla.Transform(
        carla.Location(x=p["x"], y=p["y"], z=p["z"]), carla.Rotation(pitch=p["pitch"])), attach_to=ego)
    frames = []
    mount = geo.tf_matrix(p["x"], p["y"], p["z"], pitch=p["pitch"])

    def on_image(image):
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        cam_m = np.array(image.transform.get_matrix())
        frames.append((image.frame, image.timestamp, time.time(), bgra[:, :, :3].copy(), cam_m,
                       cam_m @ np.linalg.inv(mount)))

    camera.listen(on_image)
    speed_mps, forced = speed_mph * MPH, False
    try:
        while ego.get_location().y > END_Y:
            v = ego.get_velocity()
            speed = float(np.linalg.norm([v.x, v.y, v.z]))
            if not forced and ego.get_location().y < KICK_Y:
                fwd = carla.Rotation(yaw=ego.get_transform().rotation.yaw).get_forward_vector()
                ego.set_target_velocity(carla.Vector3D(fwd.x * speed_mps, fwd.y * speed_mps, fwd.z * speed_mps))
                forced = True
            if not forced:
                err = speed_mps - speed
                throttle = 0.4 if abs(err) < 1 else max(0.0, min(0.6 * err, 1.0))
                ego.apply_control(carla.VehicleControl(throttle=throttle))
            time.sleep(0.005)
    finally:
        camera.stop()
        camera.destroy()
        ego.destroy()
    return frames


def row(idx, frame):
    image_frame, sim, wall, _, cam_m, ego_m = frame
    cx, cy, cz, cp, cyaw, cr = geo.matrix_to_pose(cam_m)
    ex, ey, ez, _, eyaw, _ = geo.matrix_to_pose(ego_m)
    r = dict.fromkeys(GT_COLUMNS, "")
    r.update(cap_idx=idx, capture_wall="%.6f" % wall, capture_sim="%.6f" % sim, image_frame=image_frame,
             cam_x=cx, cam_y=cy, cam_z=cz, cam_pitch=cp, cam_yaw=cyaw, cam_roll=cr,
             ego_x=ex, ego_y=ey, ego_z=ez, ego_yaw=eyaw, gt_in_front=0, gt_visible=0, sent_frame_id=-1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=2300)
    ap.add_argument("--speeds-mph", type=float, nargs="+", default=[20, 40, 60])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--vehicle", default="audi.tt")
    a = ap.parse_args()
    scn = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/SB.yaml")))
    client = carla.Client(a.carla_host, a.carla_port)
    client.set_timeout(60.0)
    os.makedirs(a.out, exist_ok=True)
    per_pass = -(-a.n // len(a.speeds_mph))
    rows, passes = [], []
    for speed in a.speeds_mph:
        frames = drive_pass(client, scn, speed, a.vehicle)
        pick = np.unique(np.linspace(0, len(frames) - 1, per_pass).round().astype(int))
        passes.append({"speed_mph": speed, "frames_in_pass": len(frames), "cap_idx": [len(rows), len(rows) + len(pick) - 1]})
        for i in pick:
            idx = len(rows)
            cv2.imwrite(os.path.join(a.out, "cap_%05d.png" % idx), frames[i][3], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            rows.append(row(idx, frames[i]))
    with open(os.path.join(a.out, "gt_frames.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GT_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    cam = scn["camera"]
    json.dump({"width": cam["width"], "height": cam["height"], "fov_deg": cam["fov"], "camera_mount": cam["pose"],
               "obstacle_type": None, "vehicle": a.vehicle, "passes": passes, "frames_saved": len(rows),
               "image_format": "lossless PNG, BGR on disk (cv2.imread gives the array the SB runs saved)"},
              open(os.path.join(a.out, "frames_meta.json"), "w"), indent=1)
    names = sorted(f for f in os.listdir(a.out) if f != "SHA256SUMS")
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as fh:
        for n in names:
            fh.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(a.out, n), "rb").read()).hexdigest(), n))
    print(a.out, len(rows))


if __name__ == "__main__":
    main()
