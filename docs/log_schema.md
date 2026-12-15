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

## Class A (SA) logs
`results/SA/<run_id>/`. Written by `runners/sa/` and `analysis/sa_postprocess.py`.

| file | content |
|---|---|
| ticks.csv | One row per client loop iteration: `sim_time, wall_time, snap_frame, target_speed_gt` (m/s, from the world snapshot), `target_x, dist_centre` (3D camera-to-target-centre), `speed_cmd_mps, applied` (set_target_velocity applied this iteration), `frame_in_flight, queue_has_frame, iter_dt_ms`. |
| frames.csv | One row per sensor frame (`frame` = CARLA frame = `image.frame`): capture times, ground truth (`tgt_x,y,z,yaw`, `tgt_vx,vy,vz`, `tgt_speed`, `dist_centre`, `dist_surface` = 3D distance to the nearest bbox surface along the line of sight, `gt_x1..gt_y2` projected GT box clipped to the image), and for frames that were sent: `sent_id, send_wall, ack_wall, e2e_ms, server_ms, serialise_ms, bytes, age_at_send_ms, depth_missing, est_speed_reply, dist_centre_at_reply, dist_surface_at_reply`. |
| gt_actors.csv | Every actor in every world snapshot (`snap_frame, sim_time, wall, actor_id, type, x,y,z,yaw, vx,vy,vz`), from `world.on_tick`. |
| server_frames.csv | Per processed frame: server timing (`decode_ms, infer_ms, depth_ms, total_ms`) and `detections` (json: conf, box, `depth_m` median of the central 20% of the box, back-projected world position `wx,wy,wz`), `est_speed_online`. |
| events.json | `first_detection` (first processed frame with a car detection, conf >= 0.3, IoU >= 0.3 with the GT box), `confirmed_detection` (the frame completing 3 consecutive matched processed frames), each with `dist_centre`, `dist_surface` at capture and at reply, `sim_time`, `frame_id`. |
| speed_est.csv | Per processed frame after the first detection: `est_speed` (|slope| of per-axis least-squares lines over 10 matched detections), `true_speed`, `error`, `t_since_first_s`, `dist_centre`, estimated and true positions. |
| summary.json | Detection distances, speed MAE/bias, speed-enforcement deviation, latency stats, send fps, sim/wall ratio. |
| delays.csv | Header only (network none). |
| run_meta.json | As above, plus engine build record (TensorRT, CUDA, torch, ultralytics versions). |
| video.mp4 | Every 5th processed frame: detections (green), GT box (yellow), true and estimated speed. |
