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
