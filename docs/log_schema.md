# Per-run log schema

Each run writes `results/<scenario>/<run_id>/`.

## ticks.csv
One row per client loop iteration (one camera frame handled).

| column | unit | meaning |
|---|---|---|
| sim_time | s | CARLA simulation time (world snapshot timestamp) |
| wall_time | s | `time.time()` at the row |
| frame_id | | camera frame counter |
| ego_x, ego_y, ego_z, ego_yaw | m, deg | ego pose |
| ego_speed | m/s | ego speed |
| ego_accel | m/s^2 | longitudinal acceleration from `Actor.get_acceleration()` |
| ego_jerk | m/s^3 | d(ego_accel)/dt, finite difference on sim_time |
| tgt_x, tgt_y, tgt_z, tgt_speed | m, m/s | target (obstacle or leader) |
| bumper_gap | m | gap between bounding-box surfaces along the ego heading |
| detections | json | list of {cls, conf, x1, y1, x2, y2} for this frame |
| perceived_dist | m | distance to the target from perception (depth) |
| perception_err | m | perceived_dist minus ground-truth distance |
| throttle, steer, brake | | control applied this iteration |
| ctrl_rate_legacy | 1/s | Ch3 "jerk": abs(change in control output)/dt |
| infer_latency_ms | ms | server compute time for the frame answered |
| e2e_latency_ms | ms | frame send to reply received, including applied delay |
| net_delay_up_ms, net_delay_down_ms | ms | delay applied to the frame and its reply |
| tier, model | | tier and model that served the frame |

Mean and max of `abs(ego_jerk)` are reported in the run summary. Jerk is
d(acceleration)/dt in m/s^3 and is not compared to the Ch3 0.08 figure.

## events.json
`{"trigger_frame": {...}, "first_detection": {...}, "brake_received": {...},
"stopped": {...}, "phases": [...]}`. Each event carries `frame_id`, `sim_time`,
`wall_time`, ego and target pose, and distances. Class A adds the first-detection
distance and speed estimates.

## delays.csv
`msg_id, direction, t_wall, delay_ms, trace_idx` for every delayed message.

## run_meta.json
git hash and dirty flag, resolved scenario/tier/network config, seed, trace start
index and trace md5, CARLA version and launch flags, TensorRT and ultralytics
versions, GPU assignment, host name, realtime ratio (sim_time/wall_time).

## video.mp4
Every 5th camera frame with detection overlays.

## Safety fields (summary.json, events.json `collisions`)
The obstacle is never destroyed in the stage-1 screen (a deviation from Ch3, which destroyed it when the brake
command arrived) and its physics stay off, so it never moves. CARLA raises no collision event for an actor with
physics disabled, so a collision is recorded either from the ego's collision sensor or from the ego bounding-box
footprint overlapping the obstacle footprint (2D, separating-axis test, checked every client loop iteration).

| field | meaning |
|---|---|
| collided | true if the ego touched the obstacle (sensor event or footprint overlap) |
| collided_other | collision with anything else (sensor) |
| impact_speed_mps | ego speed (last loop sample, at most about 20 ms stale) at the first collision, else null |
| min_bumper_gap_m | minimum over all loop iterations of the bumper gap (negative means overlap) |
| stop_bumper_gap_m | bumper gap when the ego came to rest (null if it never stopped) |
| stop_in_unsafe_zone | collided, or stop bumper gap < 5 m, or never stopped |

The bumper gap is the distance along the ego heading from the ego front face to the obstacle bounding-box face
nearest to the ego (obstacle half extent projected on the ego heading).

## Network delay fields
`delays.csv`: `msg_id` is the frame id for uplink frames and the brake reply, and `ack<frame_id>` for acks.
`run_meta.json` records `trace`, `trace_md5`, `trace_start_index`, `trace_len`, `seed`. Each message direction has
its own cursor into the trace (the downlink cursor starts half a trace away); delay = RTT/2 of the entry.
summary.json: `delay_{up,down}_{n,ms_mean,ms_p90}`, `e2e_ms_p50/p90` (frame send, before the uplink delay, to the reply
reaching the client: server reply time plus downlink delay), `server_queue_wait_ms_*` (uplink delay subtracted).

## frames/<run_id>/ (saved with `--save-frames`, not committed)
Every captured camera frame (not only the ones sent), written by the client as lossless PNG
`cap_<cap_idx:05d>.png` (800x600). Colours are ordinary: PIL gives the RGB array the detector receives,
`cv2.imread` gives BGR. `frames_meta.json` holds the intrinsics (fx = fy = W / (2 tan(fov/2)), cx = W/2,
cy = H/2), mount pose and counts. `gt_frames.csv` has one row per captured frame:

| column | meaning |
|---|---|
| cap_idx | capture index (0-based, matches the PNG name) |
| capture_wall, capture_sim | wall clock (client callback time) and CARLA sim time of the image |
| image_frame | CARLA frame number of the image |
| cam_x..cam_roll | camera world transform from `image.transform` (m, deg; CARLA left-handed, x fwd, y right, z up) |
| ego_x..ego_yaw | ego pose at capture, derived exactly from the camera transform and the fixed mount |
| obs_x..obs_yaw | obstacle actor pose (static) |
| obs_bb_c{x,y,z}, obs_ext_{x,y,z} | obstacle bounding-box centre (actor frame) and half extents |
| gt_in_front | any part of the box is in front of the camera plane |
| gt_visible | clipped box has positive area (occlusion by other objects is NOT modelled) |
| gt_x1,gt_y1,gt_x2,gt_y2 | 2D box (px) from the 8 projected 3D corners, clipped to the image; empty if not visible |
| gt_area_px | clipped box area (px^2) |
| gt_*_raw, gt_area_raw_px | same, unclipped (can lie outside the image) |
| gt_truncated_frac | 1 - clipped area / unclipped area |
| dist_cam_surface_m | 3D distance from the camera to the nearest point of the oriented bounding box (0 if inside) |
| dist_cam_centre_m | 3D distance from the camera to the bounding-box centre |
| bumper_gap_m | bumper gap (see above) at capture |
| sent_frame_id | id of the frame as sent to the model server, -1 if this captured frame was dropped |

Projection: pc = inverse(camera matrix) * corner, u = fx * pc.y / pc.x + cx, v = cy - fy * pc.z / pc.x; box edges are clipped
to x >= 0.1 m before projecting. Implemented in `runners/geometry.py` (`project_box`).
