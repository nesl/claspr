# SA report (same-frame RGB/depth rerun)

## Done
- Fix at source: both sensors are spawned in a single `apply_batch_sync` with the same `sensor_tick` (option iii), callbacks are paired by `image.frame` and only complete pairs are emitted (option i logic kept: unpaired count logged). Tested alternatives: separate spawns gave 0 common frames (depth always +1 tick); `sensor_tick 0` gave identical frames but the server dropped to about 5 ticks/s and physics fell out of real time, rejected. Synchronous world not needed.
- Verified in logs: all 1334 sent pairs share image.frame and transform; image.timestamp identical in 1333 (one edge rep4 pair: same frame, timestamps 0.055 s apart). Unpaired 0-1 per run, no frames dropped. Depth-timestamp workaround and depth_missing removed.
- Reran 5 reps x {cloud YOLO11x pt, edge YOLO11l TRT FP16 (existing engine, compatible)}: 10/10 ok first attempt, CARLA 2200, server 10100, each under the A6000 lock (lock queue waits dominated wall time). Device tier still TODO.
- Files: runners/sa/client.py (pairing), server/postprocess (depth_sim removed), docs/scenarios.md, docs/log_schema.md, results/summaries/class_a_results.{md,csv} (with a comparison to the earlier run), class_a_runs/ (per-run small files). Raw data in worktree results/SA (ignored).

## Key numbers (5 reps, mean +- sd)
| | cloud | edge |
|---|---|---|
| first detection (m) | 57.2 +- 1.2 | 55.9 +- 3.2 |
| confirmed detection (m) | 54.7 +- 0.5 | 46.7 +- 7.0 |
| speed MAE (m/s) | 0.38 +- 0.20 | 0.23 +- 0.13 |
| MAE 10-20 m / 20-50 m | 1.00 / 0.16-0.24 | 0.51 / 0.10-0.13 |
| e2e latency mean (ms) | 25.8 | 18.6 |
| send fps / sim-wall | 10.0 / 1.002 | 10.0 / 1.002 |
| target speed mean abs dev (m/s) | 0.11 | 0.09 |

Earlier (offset) results: first 56.2/51.8, confirmed 53.3/45.2, MAE 0.33/0.21.

## Findings
- The near-range (<20 m) speed error did not disappear with matched frames (cloud 1.0, edge 0.5 m/s; before 1.1 / 0.5). Only the sign of the earlier outliers changed (bias at 10-20 m for cloud +0.9 -> +0.3). It looks method-inherent (central-box ray hits a moving part of the car as it nears and looks down on it). No outlier rejection added, as instructed.
- Thesis comparison unchanged in substance: cloud >50 m yes; edge about 38 m not reproduced (56 m first, 47 m confirmed); edge speed error not 2x cloud.
- Speed enforcement slightly worse than the first run (0.09-0.11 vs 0.05 m/s mean, max about 1.2): shared 3090 Ti lengthens ticks.

## Decisions
- DECISION: batch-spawn sensors rather than sensor_tick 0 or sync world (above).

## Unfinished / questions
- Nothing open. Q1: add a timestamp-equality condition to pairing (1 of 1334 pairs differs)? Q2: should near-range speed use a different pixel (e.g. box bottom-centre) or is the central-20% definition fixed?

## Update 2 (user answers)
- Offline second speed estimator (bottom-centre pixel back-projected onto the ground plane z = 0, same 10-detection window) computed on the 10 saved runs (`analysis/sa_reprocess.py`, `analysis/sa_postprocess.py`); both methods reported side by side in class_a_results.md/.csv. Result: ground-plane MAE 0.78 (cloud) / 0.74 (edge) m/s with a +0.6 to +0.7 m/s bias (about +7%, scale error from the box bottom not being at the road plane); better than the depth method only at 10-20 m for cloud (0.59 vs 1.00), worse at 20-50 m (0.7-0.9 vs 0.1-0.25). Plane height not tuned.
- Pairing now requires equal image.frame, image.timestamp and transform; every rejected pair is counted by reason (run_meta.json, events.json, summary.json: `pairing`, `pair_rejects`). A batch of 5 reps x 2 tiers (label `eq`) is queued at lowest priority on the A6000 lock; see the status line at the bottom if results exist.

## Update 2 results (strict pairing, label eq; 10/10 runs ok, A6000 lock waits up to 40 min per run)
- 1,325 selected pairs, 0 rejected (frame/timestamp/pose), 0-1 unpaired per run, sim/wall 1.001.
- First detection 57.1 +- 2.1 (cloud) / 53.9 +- 4.4 (edge) m; confirmed 53.2 +- 2.6 / 49.0 +- 4.8 m.
- Depth method MAE 0.21 +- 0.11 / 0.31 +- 0.13 m/s (about 0.1 for 20-50 m, 0.6-0.8 at 10-20 m); ground-plane method MAE 0.78 / 0.76 with bias +0.7 (about +7%, z = 0 untuned).
- Compared with the previous pairing: differences within rep spread; edge speed error is 1.5x cloud here (opposite of before), not significant with n = 5. Previous tables kept in class_a_results_prev_pairing.md/.csv.
- Q: does the ground-plane estimator need a calibrated plane height (e.g. wheel-contact z), or is the bias itself the finding?

## Update 3: ground-plane calibration (offline, no runs)
- Physical road plane under lane -1 is z = 0.22 (rendered mesh, `world.ground_projection`); the OpenDRIVE waypoint height 0.0 is not the rendered surface. GT bbox bottom per frame equals 0.22 too.
- Ground-plane estimator, MAE / bias m/s (cloud, edge): z = 0: 0.78/+0.69, 0.76/+0.75; z = 0.22: 0.35/+0.22, 0.32/+0.28; GT bbox bottom: 0.34/+0.22, 0.32/+0.27. The +7% bias was the 0.22 m plane error.
- Remaining +0.2-0.3 m/s bias (growing with range) is the YOLO box bottom sitting 1.2-2.4 px above the projected bbox bottom at 20-60 m; the ground-plane method is better than depth at 10-20 m (0.17-0.24 vs 0.58-0.81) and worse at 20-50 m. Reported in class_a_results.md/.csv (columns ground z0 / mesh / gt).
