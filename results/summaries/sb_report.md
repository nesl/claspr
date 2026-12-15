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

## 2. FM rungs live in SB (final; all cells have 3 reps unless stated)
- run_experiment launches runners.fm.server with the rung's env python (claspr-det for yoloworld, gdino_tiny; claspr-vlm for qwen3b_grounding). Device placement is NOT run here (the orin agent covers it). edge = rung on the A6000, no network; cloud_shared = the same server behind the wifi / 5g delay line.
- Matrix actually run (41 + 33 runs, 0 failures): yoloworld and gdino_tiny x {car 40, car 60, person 20, person 30} x {edge, wifi, 5g} x 3 reps = 24 cells with n=3 each. Qwen2.5-VL-3B grounding: car 40 mph edge (k=2: n=1; k=1: n=1), car 40 mph wifi (k=2: n=1), person 20 mph edge and wifi (k=2: n=1 each). No Qwen cell has more than 1 rep.
- Qwen at k=2, W=0.5 s never brakes (frames about 2.1 s apart) and collides in all 4 runs; with k=1 it braked at 143 m (stop 69 m, no collision) but that brake was a phantom (rule A).
- The first 71 runs sent pickle framing; the last runs (Qwen k=1 and the phantom check) used JPEG q90 (new default). Framing is in run_meta from the commit onward; older runs have no `framing` key (= pickle).
- Compact table (e2e p50 ms; phantom A = share of runs): see results/summaries/fm_rungs_sb.md / .csv. Highlights: YOLO-World phantom 0 on cars, 1/3 on person 20 mph; Grounding DINO tiny phantom 1/3 on the 40 mph car edge and wifi cells and 0.33 to 1.0 on pedestrians; e2e about 32-70 ms (YOLO-World) vs 180-260 ms (Grounding DINO tiny).
- Throughput was limited by the A6000 lock, not by the matrix.

## 3. Phantom-brake metric (done; refreshed 14:05)
- analysis/phantom.py (+ tests/test_phantom.py, postprocess adds phantom_brake, phantom_n_fire_matched/unmatched to every new summary.json), analysis/phantom_report.py -> results/summaries/phantom_brake.md / phantom_brake_runs.csv; GT box per frame projected from the logged ego location, fixed heading and camera mount, static obstacle pose and bounding box (configs/obstacle_bbox.json from analysis/dump_obstacle_bbox.py; walker box centre raised by its half height because CARLA reports z=0, validated: projected GT vs YOLO person boxes IoU about 0.5, car IoU 0.8).
- Rule A: any frame of the firing set has no qualifying detection (class, ROI, conf as the server) with IoU >= 0.3 to the GT box. Rule B: A, or the earliest firing frame is beyond the rung's r50 (largest 10 m bin where at least half of pooled frames of that model and obstacle are true hits). Rule B flags many YOLO11 car brakes by construction (the trigger fires near the range edge); rule A is the one to read.
- Result: YOLO11m/x have 0 rule-A phantom brakes in all 120 screen2 runs and 10 k2w05 runs, and 0 under every replayed (k, W) including k=1 (trigger_k_resummary.md has the phantom column), so lowering k did not add phantom brakes for YOLO11 in these scenes. Phantom brakes so far are FM rungs on pedestrians: Grounding DINO tiny fires on stray 'person', 'bicycle' or 'motorcycle' boxes that do not overlap the pedestrian (IoU 0; 4 of 6 brakes in the pedestrian 20/30 mph cells at rep 1), YOLO-World once on a person box that is mislocalised (0 < IoU < 0.3). Counts per rung x scenario x placement are in phantom_brake.md and fm_rungs_sb.md (phantom A rate column).

- Real-Orin device runs (35 runs, tier device_orin_real, TensorRT FP16 YOLO11m, label screen2; raw logs from the orin worktree): 0 rule-A phantom brakes in all cells (car 40 none/wifi/5g, car 60 none, person 20 none; 5 reps each). The real-Orin vs padded-72 ms vs cloud YOLO11x comparison table (same cells) is the orin agent's results/summaries/orin_sb_device.md; per-frame e2e for Orin runs is model-based because the flash and Orin clocks are not synchronised (runners/orin/clockfix.py). The FM-rung device cells are covered by the orin agent, not here.

### Phantom totals (rule A, all roots, 238 runs, 233 brakes, 24 phantom brakes)
braked / phantom A per model x obstacle: gdino_tiny car 18/2, person 24/18; yoloworld car 18/0, person 18/3; qwen3b_grounding car 1/1 (2 runs never braked), person 0 (2 never braked); yolo11m car 20/0, person 15/0; yolo11x car 50/0, person 44/0; real Orin TRT yolo11m car 20/0, person 5/0.

### Phantom check: Grounding DINO tiny, 30 mph person, edge, 3 reps, fixed W vs rate-aware (results/summaries/phantom_check_gdino.md)
- Fixed W=0.5 s: 3 of 3 runs are rule-A phantoms (0/2 firing frames matched the GT in each); rate-aware: 3 of 3 phantoms. All 6 stopped without collision, but with a stop distance far from the pedestrian in 4 of 6 (brake at 160-208 m or 43-45 m with the pedestrian 222 m ahead at spawn).
- Median W stayed at 0.50 s in the rate-aware runs: Grounding DINO tiny on the A6000 answers about every 0.18 s, so 1.2*(k-1)*p90 is below the 0.5 s floor and the rate-aware window equals the fixed one. The rate-aware trigger therefore does not change the phantom outcome for this rung (it only matters for rungs slower than about 0.4 s/result, such as Qwen). Reps differ only by run-to-run detector noise (3 reps; no statistical claim).

## 4. Other
- deploy/h100/remote_server.patch applied: run_experiment --remote-server / --remote-logs (default behaviour unchanged; tests/test_remote_server.py; README and docs/log_schema.md updated).
- Qwen cells were cut per the lead: car 40 mph, edge only, one rep with the default trigger and one with k=1, at the end of the matrix (cells and reps actually completed: see the n column of fm_rungs_sb.md).

## Decisions and anomalies
- DECISION: FM runs keep the 13 ms server parity sleep, like the YOLO11 runs (server_extra_delay_ms).
- DECISION: the FM server now logs trigger_hit_frames so the first detection is the earliest frame of the firing set (consecutive-hit logic would be wrong for time_window).
- DECISION: the FM driver yields 75 s after each run for the cc track.
- Offline stop estimate assumes the same brake response from the shifted brake point.

## Code changes this session (on w-sb)
- time_window_rate trigger (runners/trigger.py; `--trigger time_window_rate`; server_frames.csv column trigger_W_s; tests). time_window fixed W remains default.
- Single phantom implementation analysis/phantom.py using runners.route.along_dist; analysis/sb_long_summary.py and runners/orin/phantom_offline.py call into it (15 SB_long rule-A flags identical to before).
- JPEG q90 framing (`--framing pickle|jpeg`, SB/SB_long yaml default jpeg, recorded in run_meta; unpack() decodes transparently; tests/test_framing.py).
- Orin comparison caveat: per-frame e2e for real-Orin runs is model-based (clocks not synced, runners/orin/clockfix.py); see orin_sb_device.md.

## Unfinished / how to close out (done unless noted)
1. After 16:30: `python -m analysis.fm_summary`, commit results/summaries/fm_rungs_sb.* (git add -f), rebase main.
2. Optional (not run): Qwen with k=1 as a contrast, since k=2 cannot fire at 3 s spacing.
3. Stop the CARLA container: `docker rm -f claspr-carla-2100` once the driver prints "finished" in /tmp/claude-1001/s/515624935633/scratchpad/sb/fm.log.

## Night 2 (2026-12-15 to 12-16)
- Default trigger is now time_window_rate for all new runs (SB, SB_long, run_experiment, servers); the fixed-window condition is named dnn_era (`--trigger dnn_era` = time_window k=2 W=0.5 s; `time_window` still works). run_meta records `trigger_name`; runs without it are dnn_era. Tests and docs/log_schema.md updated.
- Qwen2.5-VL-7B decision mode, edge A6000 + cloud (wifi, 5g), car 40/60 and person 20/30 mph, 5 reps, rate-aware trigger, JPEG q90, label qwen7b_dec (`--matrix qwen7b`, rep-major; 60 runs). The 7B vLLM gpu_memory_utilization was raised 0.55 -> 0.70 (override CLASPR_QWEN_GPU_MEM) because 0.55 failed with "No available memory for the cache blocks" when another process held 8 GB on the A6000; one run (20 mph person edge rep 1) failed 3 times before the change and is retried by the second pass of the chain. Qwen decision phantom is n/a (synthetic full-frame box). Qwen 3B decision on the real Orin is the orin agent's.
- YOLO-World and Grounding DINO tiny edge/wifi/5g, 5 reps under the rate-aware default, label `rate` (`--matrix rate5`, 120 runs), run after the Qwen cells; the earlier 3-rep dnn_era runs (label fm1) are kept.
- Paper table: results/summaries/sb_paper_cells.md/.csv (analysis/sb_paper_cells.py), dnn_era and rate conditions both listed, phantom column, real-Orin rows copied from the orin agent's orin_fm_sb / orin_fm_rate (model-based e2e, clocks not synced). It is regenerated automatically when the drivers finish (a background job also reruns phantom_report and fm_summary, commits and rebases); check n per cell: which reps completed before 06:30 is what the table shows.
- Drivers: the A6000 lock is taken per run (flock), 75 s yield after each run; no new runs start after 2026-12-16 06:30.
