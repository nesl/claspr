# T3 report: Class C (leader-follower) port

## Status
The Ch3 Class C pipeline runs end to end on CARLA 0.9.15 / Python 3.8, with SORT and DeepSORT, PID and MPC, YOLOv8x and YOLOv8s,
device/cloud placement of perception and control, per-tick logging, overlay video and a results summary. 48 runs completed
(3 reps each; seeds 1000+rep; each under `flock -x /tmp/claspr_a6000.lock` including CARLA setup; port 2300).

Where the port stands:
- Done: vendored Ch3 modules (`runners/sc/ch3`, `third_party`), device/cloud servers (TCP, length-prefixed pickle, zlib frames),
  two-thread simulation/pipeline runner, Ch3 leader behaviour tree (original srunner atomics), orchestrator with retries and CARLA
  restart, post-processing and report (`analysis/sc_postprocess.py`, `sc_report.py`, `sc_ch3_stored.py`).
- DeepSORT is NOT blocked: the Ch3 feature extractor is a PyTorch SiameseNetwork state dict and loads under torch 2.2.
- Mixed placements (device/cloud, cloud/device) work (bring-up runs in `results/SC/_dev`) but were not run as a grid.
- Not done: wifi/5G network traces (no network delay, localhost); real Orin timing (padding placeholder, YOLO11m samples vs
  YOLOv8x/s); the 0.9.10.1 check of whether a physics-off leader moves (see questions); `docs/scenarios.md` not created (T5 owns docs/);
  my notes are in `docs/scenarios_class_c.md` and the Class C section of `docs/log_schema.md`.

## Key numbers (full tables: `results/summaries/class_c_results.md`, CSVs `class_c_all_runs.csv`, `class_c_groups.csv`)
SORT + PID + YOLOv8x, mean over 3 reps:

| leader mode | placement | bumper gap settled (m) | c2c gap settled (m) | mean / max abs jerk (m/s^3) | perc err (perceived-true c2c, m) | capture-to-actuation p50 (ms) | sim/wall |
|---|---|---|---|---|---|---|---|
| static | device/device (emulated) | 3.25 | 8.03 | 2.97 / 161 | -2.29 | 357 | 0.999 |
| static | cloud/cloud | 2.88 | 7.66 | 3.59 / 218 | -2.30 | 347 | 0.999 |
| moving 15 m/s | device/device (emulated) | 115.9 | 136.2 | 14.0 / 228 | -3.45 | 338 | 0.998 |
| moving 15 m/s | cloud/cloud | 118.9 | 138.7 | 12.7 / 210 | -2.41 | 246 | 0.998 |

Ch3 stored for comparison: centre-to-centre gap settles 16-22 m (about 16 m bumper to bumper), perception error (actual minus
perceived) 2.26-2.44 m for DeepSORT. Our -2.3 m matches Ch3 and is the centre-vs-rear-face geometry (error to the rear face: 0.0-0.1 m).

## Decisions
- stop_for_vehicles=True for all runs (Ch3 `params.py` ships False; with False the ego drives into a static leader).
- Two leader modes, because 0.9.15 moves the physics-off leader at 15 m/s while the Ch3 gap data imply it did not drive away.
- Deadline pacing at 100 ms; camera accessor waits for the tick's image; local_server decompression fix; MPC IndexError caught (all in `docs/scenarios_class_c.md`).
- Reordered the remaining grid rep-major when the lock queue slowed runs to 20-30 min each.

## Anomalies
- Neither mode reproduces Ch3's 20-22 m steady gap. Moving: ego loses the leader, brakes, stands still, ends at about 20 s. Static: ego stops at about 8 m (c2c); MPC makes contact (bumper gap about -0.2 to -0.4 m).
- Pipeline age 245-360 ms is dominated by client-side zlib of raw frames (about 95 ms), kept for parity.
- DeepSORT device/device moving: perception error -7.7 +/- 6.7 m (wrong/lost tracks at range).
- 0.3-1.6% of ticks start more than 5 ms late. One DeepSORT unit test ran briefly outside the lock (logged).
- 5 failed run attempts (server exit-code check bug, MPC IndexError), all retried successfully.

## Questions (ranked)
1. Which leader behaviour should be the reference: 15 m/s moving (as specified, diverging gap) or the apparent Ch3 behaviour (leader effectively slow or static)? Confirming needs a CARLA 0.9.10.1 test.
2. Should stop_for_vehicles=True be the Class C default (the Ch3 file has it False)?
3. Is a gap controller wanted later (none added, as instructed)?
4. Should the zlib frame compression stay (parity) or move off the critical path?
