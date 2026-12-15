# sb report: trigger k/W re-summary and FM rungs in SB

Worktree /home/pragya/claspr-wt/sb (branch w-sb). Status refreshed 12:10; the FM driver stops starting runs at 14:45.

## 1. Trigger default and offline re-summary (done)
- Default is now time_window k=2, W=0.5 s on frame capture wall time (SB.yaml, run_experiment, model_server, fm/server, runners/trigger.py, docs/log_schema.md, tests); frames_3 remains (k=3).
- analysis/trigger_resummary.py replays the 120 screen2 runs' per-frame hit flags and capture times under (k,W) in (3,0.3) [logged rule], (3,0.5), (2,0.3), (2,0.5), (1,0.5). Exact: firing frame, first detection, brake-received distance, det-to-brake time (logged uplink/downlink ack delays + logged client pickup). Estimated, not re-simulated: stop distance and collision/unsafe flags (logged braking distance applied from the earlier brake point). All looser rules fire no later than the logged frame, so nothing is censored. One run (60 mph person, 5g, rep3) never stopped and is excluded (595 of 600 rule rows).
- Full tables: results/summaries/trigger_k_resummary.md / .csv. Excerpt, car, means over 5 reps:

| mph | tier/net | (k,W) | brake rx (m) | det to brake (s) | stop est (m) |
|---|---|---|---|---|---|
| 40 | device/none | (3, 0.3) | 83.9 | 0.46 | 65.8 |
| 40 | device/none | (2, 0.5) | 87.0 | 0.35 | 68.9 |
| 40 | device/none | (1, 0.5) | 90.0 | 0.18 | 71.8 |
| 40 | cloud/none | (3, 0.3) | 92.9 | 0.36 | 75.1 |
| 40 | cloud/none | (2, 0.5) | 95.4 | 0.37 | 77.5 |
| 40 | cloud/none | (1, 0.5) | 103.1 | 0.14 | 85.3 |
| 40 | cloud/5g | (3, 0.3) | 95.5 | 0.48 | 77.8 |
| 40 | cloud/5g | (2, 0.5) | 99.6 | 0.37 | 81.9 |
| 40 | cloud/5g | (1, 0.5) | 102.3 | 0.21 | 84.7 |
| 60 | device/none | (3, 0.3) | 76.5 | 0.45 | 34.2 |
| 60 | device/none | (2, 0.5) | 81.6 | 0.33 | 39.3 |
| 60 | device/none | (1, 0.5) | 85.2 | 0.19 | 42.9 |
| 60 | cloud/none | (3, 0.3) | 88.3 | 0.30 | 45.9 |
| 60 | cloud/none | (2, 0.5) | 92.3 | 0.22 | 50.0 |
| 60 | cloud/none | (1, 0.5) | 95.5 | 0.10 | 53.1 |
| 60 | cloud/5g | (3, 0.3) | 74.2 | 0.47 | 33.0 |
| 60 | cloud/5g | (2, 0.5) | 86.2 | 0.44 | 45.0 |
| 60 | cloud/5g | (1, 0.5) | 92.3 | 0.20 | 51.1 |

- Live validation (40 mph car, k=2 W=0.5, device and cloud/none, 5 reps each, label k2w05): brake rx device 84.4 (sd 2.4) vs offline 87.0, cloud 97.8 (5.2) vs 95.4; stop 66.6 vs 68.9 (device est.), 79.6 vs 77.5 (cloud est.); det-to-brake 0.33 s vs 0.35 / 0.37 s. Differences are within one sd; the offline estimate is consistent but 5 runs cannot resolve below about 3 m.
- Effect of the rule: going from (3, 0.3) to (2, 0.5) moves brake-received distance earlier by 2.5-4 m at 40 mph and 4-5 m at 60 mph (device, cloud/none), and by 12 m for 60 mph cloud/5g (that cell is dominated by one late-detected run under the old rule). k=1 adds 3-8 m more but fires on a single, possibly false, detection.

## 2. FM rungs live in SB (in progress)
- run_experiment launches runners.fm.server with the rung's env python (claspr-det for yoloworld, gdino_tiny; claspr-vlm for qwen3b_grounding; PYTHONNOUSERSITE=1, HF_HOME). `--pad-file` accepts Orin latency samples. Device placement is NOT run (pending real Orin profiles); edge = rung on the A6000 with no network; cloud_shared = the same A6000 server behind the wifi / 5g delay line (edge vs cloud differ by network only).
- Matrix: python -m analysis.run_screen --matrix fm --reps 3 (108 runs: 3 rungs x {car 40, car 60, person 20, person 30} x {edge, wifi, 5g} x 3 reps; rep-major so a partial matrix covers every cell; fast detectors before the VLM in each rep), latest_only, 10 fps, warm-up 10, per-run cap 150 s, 75 s yield after each run so Class C v2 gets the A6000 lock first. Starts no new runs after 16:30.
- Summary: python -m analysis.fm_summary writes results/summaries/fm_rungs_sb.md / .csv (re-run it after 16:30; the committed copy is a partial snapshot).
- Observations so far: YOLO-World brakes on a 40 mph car at 130-138 m (stops at 113-120 m, no collision) and on a 20 mph pedestrian at 39-41 m; Grounding DINO tiny serves at about 180-220 ms and brakes at 162-178 m on the car; one 20 mph pedestrian run with Grounding DINO braked at 157 m, which is a false positive far from the obstacle (the stop gap is still positive). Qwen2.5-VL-3B grounding takes about 2-3 s per frame, so two positives within W=0.5 s cannot occur: no brake fires, the ego passes through the obstacle (collision) and the 150 s cap fires (bring-up run: 86 frames sent, 1511 captured, collided, min gap -23.6 m).
- Wall-clock throughput is limited by the shared A6000 lock (about one run every 5-25 minutes), so the 108-run matrix will probably be incomplete at 16:30; n per cell is in the summary.

## 3. Phantom-brake metric (done; numbers refreshed at the end)
- analysis/phantom.py (+ tests/test_phantom.py, postprocess adds phantom_brake, phantom_n_fire_matched/unmatched to every new summary.json), analysis/phantom_report.py -> results/summaries/phantom_brake.md / phantom_brake_runs.csv; GT box per frame projected from the logged ego location, fixed heading and camera mount, static obstacle pose and bounding box (configs/obstacle_bbox.json from analysis/dump_obstacle_bbox.py; walker box centre raised by its half height because CARLA reports z=0, validated: projected GT vs YOLO person boxes IoU about 0.5, car IoU 0.8).
- Rule A: any frame of the firing set has no qualifying detection (class, ROI, conf as the server) with IoU >= 0.3 to the GT box. Rule B: A, or the earliest firing frame is beyond the rung's r50 (largest 10 m bin where at least half of pooled frames of that model and obstacle are true hits). Rule B flags many YOLO11 car brakes by construction (the trigger fires near the range edge); rule A is the one to read.
- Result: YOLO11m/x have 0 rule-A phantom brakes in all 120 screen2 runs and 10 k2w05 runs, and 0 under every replayed (k, W) including k=1 (trigger_k_resummary.md has the phantom column), so lowering k did not add phantom brakes for YOLO11 in these scenes. Phantom brakes so far are FM rungs on pedestrians: Grounding DINO tiny fires on stray 'person', 'bicycle' or 'motorcycle' boxes that do not overlap the pedestrian (IoU 0; 4 of 6 brakes in the pedestrian 20/30 mph cells at rep 1), YOLO-World once on a person box that is mislocalised (0 < IoU < 0.3). Counts per rung x scenario x placement are in phantom_brake.md and fm_rungs_sb.md (phantom A rate column).

- Real-Orin device runs (35 runs, tier device_orin_real, TensorRT FP16 YOLO11m, label screen2; raw logs from the orin worktree): 0 rule-A phantom brakes in all cells (car 40 none/wifi/5g, car 60 none, person 20 none; 5 reps each). The real-Orin vs padded-72 ms vs cloud YOLO11x comparison table (same cells) is the orin agent's results/summaries/orin_sb_device.md; per-frame e2e for Orin runs is model-based because the flash and Orin clocks are not synchronised (runners/orin/clockfix.py). The FM-rung device cells are covered by the orin agent, not here.

## 4. Other
- deploy/h100/remote_server.patch applied: run_experiment --remote-server / --remote-logs (default behaviour unchanged; tests/test_remote_server.py; README and docs/log_schema.md updated).
- Qwen cells were cut per the lead: car 40 mph, edge only, one rep with the default trigger and one with k=1, at the end of the matrix (cells and reps actually completed: see the n column of fm_rungs_sb.md).

## Decisions and anomalies
- DECISION: FM runs keep the 13 ms server parity sleep, like the YOLO11 runs (server_extra_delay_ms).
- DECISION: the FM server now logs trigger_hit_frames so the first detection is the earliest frame of the firing set (consecutive-hit logic would be wrong for time_window).
- DECISION: the FM driver yields 75 s after each run for the cc track.
- Offline stop estimate assumes the same brake response from the shifted brake point.

## Unfinished / how to close out
1. After 16:30: `python -m analysis.fm_summary`, commit results/summaries/fm_rungs_sb.* (git add -f), rebase main.
2. Optional (not run): Qwen with k=1 as a contrast, since k=2 cannot fire at 3 s spacing.
3. Stop the CARLA container: `docker rm -f claspr-carla-2100` once the driver prints "finished" in /tmp/claude-1001/s/515624935633/scratchpad/sb/fm.log.
