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

## Class A (SA) logs
`results/SA/<run_id>/`. Written by `runners/sa/` and `analysis/sa_postprocess.py`.

| file | content |
|---|---|
| ticks.csv | One row per client loop iteration: `sim_time, wall_time, snap_frame, target_speed_gt` (m/s, from the world snapshot), `target_x, dist_centre` (3D camera-to-target-centre), `speed_cmd_mps, applied` (set_target_velocity applied this iteration), `frame_in_flight, queue_has_frame, iter_dt_ms`. |
| frames.csv | One row per sensor frame (`frame` = CARLA frame = `image.frame`): capture times, ground truth (`tgt_x,y,z,yaw`, `tgt_vx,vy,vz`, `tgt_speed`, `dist_centre`, `dist_surface` = 3D distance to the nearest bbox surface along the line of sight, `gt_x1..gt_y2` projected GT box clipped to the image), and for frames that were sent: `sent_id, send_wall, ack_wall, e2e_ms, server_ms, serialise_ms, bytes, age_at_send_ms, rgb_frame, depth_frame, rgb_ts, depth_ts, same_pose, pair_identical (RGB and depth share image.frame, image.timestamp and transform), est_speed_reply, dist_centre_at_reply, dist_surface_at_reply`. |
| gt_actors.csv | Every actor in every world snapshot (`snap_frame, sim_time, wall, actor_id, type, x,y,z,yaw, vx,vy,vz`), from `world.on_tick`. |
| server_frames.csv | Per processed frame: server timing (`decode_ms, infer_ms, depth_ms, total_ms`) and `detections` (json: conf, box, `depth_m` median of the central 20% of the box, back-projected world position `wx,wy,wz`), `est_speed_online`. |
| events.json | `first_detection` (first processed frame with a car detection, conf >= 0.3, IoU >= 0.3 with the GT box), `confirmed_detection` (the frame completing 3 consecutive matched processed frames), each with `dist_centre`, `dist_surface` at capture and at reply, `sim_time`, `frame_id`. |
| speed_est.csv | Per processed frame after the first detection: `est_speed_gc, error_gc, gc_x,gc_y,gc_z` (bottom-centre ground-plane estimator, plane z = 0), `est_speed` (|slope| of per-axis least-squares lines over 10 matched detections), `true_speed`, `error`, `t_since_first_s`, `dist_centre`, estimated and true positions. |
| summary.json | Detection distances, speed MAE/bias, speed-enforcement deviation, latency stats, send fps, sim/wall ratio. |
| delays.csv | Header only (network none). |
| run_meta.json | As above, plus engine build record (TensorRT, CUDA, torch, ultralytics versions). |
| video.mp4 | Every 5th processed frame: detections (green), GT box (yellow), true and estimated speed. |

## Brake trigger (server_meta.json, run_meta.json, server_frames.csv)
`runners/trigger.py`. `detector.trigger` in SB.yaml (CLI `--trigger --k --window-s`): `time_window` (default) fires
when at least k positive detections (class, ROI, confidence) fall within a sliding window of W seconds of frame
CAPTURE wall time (defaults k=2, W=0.5 s; frames_3 uses k=3; the client stamps each frame in the camera callback, the server reads it
from the message); `frames_3` fires after k consecutive positive frames (Ch3 parity). Logged: `trigger`,
`trigger_k`, `trigger_window_s`, `trigger_frame_time` in run_meta.json (and server_meta.json). `server_frames.csv`
column `trigger_hit_frames` lists the frame ids of the firing set on the trigger frame; the earliest of them is
the first detection used for first_detection_distance_m and time_first_detection_to_brake. `consecutive` is the
number of counted hits currently held by the trigger.

## Class C (leader-follower), `results/SC/<run_id>/`
Written by `runners/sc/run_sc.py`. Files: `ticks.csv`, `frames.csv`, `events.json`, `run_meta.json`, `summary.json`
(from `analysis/sc_postprocess.py`), `video.mp4`, `server_device.log`, `server_cloud.log`, `run_cfg.json`.

### ticks.csv (one row per simulation tick, 10 Hz sim time)
`phase` is `kick` for the 15 kick-off ticks (throttle 0.5, as in Ch3) and `run` afterwards. Summaries use `run` rows only.

| column | unit | meaning |
|---|---|---|
| tick, frame_id | | tick counter, CARLA frame number |
| sim_time, t_rel | s | CARLA elapsed time; time since the first kick tick |
| wall_time | s | `time.time()` at the row |
| tick_dur_ms | ms | duration of `world.tick()` |
| tick_late_ms, deadline_miss | ms, 0/1 | how late the tick started versus its 100 ms wall-clock deadline; miss if > 5 ms |
| ego_x..ego_yaw, ego_speed | m, deg, m/s | ego pose and speed |
| ego_accel | m/s^2 | longitudinal part of `Actor.get_acceleration()` |
| ego_jerk | m/s^3 | d(ego_accel)/dt on sim time (reported as mean and max of abs) |
| ego_accel_fd, ego_jerk_fd | | same from finite differences of speed (cross-check) |
| tgt_x, tgt_y, tgt_z, tgt_speed | m, m/s | leader pose; speed from finite differences |
| bumper_gap | m | bounding-box surface to surface along the ego heading |
| actual_distance | m | centre to centre (3D), the Ch3 `actual_distance` |
| throttle, steer, brake | | control in force on this tick |
| ctrl_applied_frame, ctrl_age_ms, ctrl_lag_ticks | | set only on ticks where a new control was applied: source frame, capture-to-actuation age, ticks since capture |
| perceived_dist, perception_err | m | of the frame whose control was just applied: perceived minus true (centre-to-centre) at capture time |
| infer_latency_ms, e2e_latency_ms | ms | detector time (padded on device) and client round trip of that frame |
| ctrl_rate_legacy, ctrl_rate_legacy_ma15 | 1/s | Ch3 "jerk": abs(change in unclipped PID output)/dt (controller units), and its 15-sample moving mean. Not m/s^3 |
| n_dets, tier, model | | detections, placement `perception/control`, detector weights |

### frames.csv (one row per frame processed by the pipeline)
Capture and send/receive wall times, `pipeline_age_ms` (capture to actuation), `rtt_ms`, `compress_ms`, per-stage
server times (`infer_latency_ms` = detector incl. padding, `infer_raw_ms` = unpadded, `pad_target_ms`, `tracker_ms`,
`planner_ms`, `control_ms`, `dev_server_ms`, `cloud_server_ms`), detections and tracks (JSON),
`actual_distance_at_capture`, `perceived_distance`, `perception_error` (perceived minus true), `pid_output`, controls.

### events.json
`phases` (leader behaviour phases with sim and wall time), `first_detection`, `first_control`, `run_start`, `end`
(reason: which scenario end condition fired, or `max_sim_time`), `sim_stats` (ticks, deadline misses, sim/wall ratio), `error`.

## Class D (SD composite), `results/SD/<run_id>/`
Written by `runners/sd/` (arbiter) next to the usual run files (`ticks.csv`, `events.json`, `run_meta.json`).
Join the arbiter logs to `ticks.csv` on `sim_time` (and `frame_id` when a frame was handled).

### arbiter_ticks.csv (one row per arbiter step)
| column | unit | meaning |
|---|---|---|
| tick, sim_time, wall_time, frame_id | | step counter, sim time, wall clock, frame handled (-1 if none) |
| phase, phase_changed | | FOLLOW / EMERGENCY / SURVEIL from the phase detector; 1 on the step the label changed |
| ego_speed, gap_m, ttc_s | m/s, m, s | detector inputs (gap and ttc empty/inf when no target) |
| deadline_ms | ms | control-loop deadline from `runners/sd/deadline.py` (formula in docs/sd_design.md) |
| net, net_rtt_p90_ms | | network profile name and its RTT p90 used for the decision |
| rung, placement, choice_source, choice_feasible | | decision table choice (`row:<i>`, `computed`, `computed_fallback`); feasible = predicted latency fits the deadline |
| action | | `infer` (frame served), `hold` (no model serving, caller holds last command), `drop` (frame discarded during a switch), `stale` (reply from a slot dropped by a switch), `error`, `none` (no frame this step) |
| pred_p90_ms | ms | predicted latency of the serving model: profile p90 + RTT p90 (remote) + client overhead |
| actual_ms | ms | measured round trip of the served frame at the backend (model + transport; excludes emulated network delay unless the backend added it) |
| deadline_met | 0/1 | actual_ms + overhead + RTT p90 (remote) <= deadline_ms |
| switch_pending, switch_to | | a switch was requested and is not yet active |
| frames_dropped_cum, frames_held_cum | | cumulative frames lost to switches |

### arbiter_switches.csv (one row per completed or superseded switch)
`t_request, from_key, to_key` (`rung@placement`), `was_warm` (target resident at request time), `t_ready`
(target warm), `t_active`, `duration_ms` (t_active - t_request), `load_ms` (cold load measured from the backend,
0 if warm), `handoff_ms`, `service_gap_ms` (time with no model serving, 0 under `continue_old`), `frames_held`,
`frames_dropped`, `inflight_dropped`, `reason` (`phase:<P>`, `deadline`, `|superseded`).

### arbiter_meta.json
Resolved arbiter config: switching policy, deadline parameters, phase detector parameters, decision table
(rows, defaults), profile files read (with `emulated` placements), network state.

## Remote model servers
`python -m runners.run_experiment ... --remote-server --server-host HOST --server-port PORT [--remote-logs USER@HOST:DIR]`
talks to a server that is already running elsewhere (H100 cloud tier, real Orin; see deploy/h100). Nothing is spawned
locally; with `--remote-logs` the server's per-run log directory is fetched with rsync after the run so post-processing sees
`server_frames.csv`. Without the flag the behaviour is unchanged (local server on the A6000).

## Phantom-brake fields (summary.json)
`phantom_brake` (rule A: some frame of the firing set has no qualifying detection with IoU >= 0.3 against the projected GT box),
`phantom_n_fire_matched`, `phantom_n_fire_unmatched`. Definitions and the far-range rule B: analysis/phantom.py and
results/summaries/phantom_brake.md.

## Trigger time_window_rate, framing
`--trigger time_window_rate`: the time_window rule with W = max(0.5 s, 1.2 * (k-1) * p90 of the inter-result interval), p90 over the last
20 results (W = 0.5 s until 5 results exist); the interval is the spacing of consecutive server results (a server-side proxy for what
the client sees). `server_frames.csv` column `trigger_W_s` logs the W used for each frame. Fixed-W time_window remains the default.
`--framing pickle|jpeg` (SB.yaml `client.framing`, default jpeg for new runs): the camera frame is sent as JPEG (quality 90) instead of the raw
RGB array; `unpack()` in runners/framing.py restores `msg["rgb_frame"]`, so every server works unchanged. run_meta records `framing`.
JPEG decoding is part of the server time (it happens inside the measured frame time) and the detector sees the decoded (slightly lossy) frame.
The module default of `framing.pack` stays pickle (older servers cannot decode JPEG); set CLASPR_FRAMING=jpeg or pass framing="jpeg".

## Phantom metric: single implementation
analysis/phantom.py (SB, SB_long via runners.route.along_dist, Orin, FM). analysis/sb_long_summary.py and runners/orin/phantom_offline.py call into it;
on the 15 SB_long runs the unified rule-A flags are identical to the previous sb_long_summary values. The Orin wrapper keeps its legacy key `phantom`
(no frame of the firing set matches) next to the shared rule A `phantom_nomatch` (some frame unmatched).

## Default trigger (night 2)
New runs default to `time_window_rate` (SB.yaml / SB_long.yaml detector.trigger, servers, run_experiment). The fixed-window condition is named
`dnn_era` (`--trigger dnn_era` = time_window, k=2, W=0.5 s); the old name `time_window` still works. run_meta records `trigger` (the rule kind)
and `trigger_name` (as requested: dnn_era / time_window / time_window_rate / frames_3). Runs made before this change have no `trigger_name`:
they are dnn_era (fixed W=0.5 s) when `trigger` is time_window.
