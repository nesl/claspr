# SB_long report (agent sbl)

SB_long = Class B with the static car 400 m ahead instead of about 222 m, so range-limited rungs are not censored. 15 runs (5 rungs x 3 reps, seeds 1001-1003), edge placement (model on the A6000, no network), 40 mph, latest_only, 10 fps, warm-up 10, k=2 W=0.5 s, SB brake parameters. All 15 completed, none capped (cap 80 s; a run takes about 30 s sim), no collisions. Main table: results/summaries/sb_long.md / sb_long.csv; per run: sb_long_runs.csv; phantom fields are also in each run's summary.json (results/SB_long/<run>/, git-ignored). Frames and ground truth (gt_frames.csv) saved for rep 1 of each rung only (378 MB in results/frames/).

## Map / road decision
- Town06 is not in the CARLA 0.9.15 image (AdditionalMaps absent: only Town01-05, 10HD + _Opt). Surveyed all maps with the waypoint API (straight = lateral deviation <= 0.5 m from the start heading, driving lane, passing through junctions): Town05 175-295 m, Town01 375 m, Town03 275 m, Town02 180 m, Town10HD 185 m, Town04 up to 500 m.
- Chosen: Town04 road 49, lane 4 (N-S highway, middle of 3 lanes, flat z=0), straight for 450 m (max lateral drift 0.44 m, one flat highway junction around 300 m). The ego holds steer 0; it drives straight at heading 89.7497 deg. Ego spawns at (-9.918, -218.131); obstacle origin 400.0 m ahead along that heading. SB's relative pose is kept (0.72 m right of the ego line, yaw +90 deg to the ego, i.e. side-on, as SB's yaw 0 vs ego -90), so the scene differs from SB only in map and range.
- Pixel size at 400 m (measured GT box, gt_frames.csv): 8.5 x 2.7 px (side-on, 22 px^2); a rear view would be about 3.3 x 2.5 px. The car is visible (red) under a highway overpass at the horizon; weather identical to SB, CARLA Epic headless, camera 800x600 FOV 60 pose as SB. GT projected box and distance logging verified (gt_frames.csv same schema; distance at spawn 400.00 m, camera-surface distance 396.4 m).
- Speed forcing (Ch3 rule scaled): SB forces the target speed once the ego has driven 12.09 m (spawn y=100+2.09, force at y<90). Same rule here as distance travelled along the route: 12.09 m (config ego.speed_force.when_travelled_m), then PID hold. The rule is distance-based so it transfers unchanged.
- Distances in all SB_long outputs are along the route, origin to origin, same definition as SB (y difference for SB).

## Code
configs/scenarios/SB_long.yaml; runners/route.py (along_dist, speed_force_due); additive edits to runners/client.py (explicit ego y, route-based passed-obstacle test and speed force, own traffic-manager port carla_port+6000 for route scenarios because port 8000 is shared with other runs, obstacle pose/bbox in client_events.json), analysis/postprocess.py (distances via along_dist; SB unchanged), runners/run_experiment.py (qwen7b_decision rung registered), analysis/run_sb_long.py (driver), analysis/sb_long_summary.py (phantom, FP, tables), tests/test_route.py. SB behaviour unchanged (75 tests pass).

## Results (means over 3 reps; distances m before the obstacle)
| rung | first det | first trigger | brake rx | stop | collisions | phantom A | phantom B | e2e p50/p90 ms | dropped/sent | FP/frame |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo11x | 135.7 (129-148) | 133.1 | 130.4 | 112.9 | 0/3 | 0/3 | 1/3 | 34/37 | 37/166 | 0.01 |
| yoloworld | 146.7 (144-150) | 145.1 | 142.7 | 124.8 | 0/3 | 0/3 | 1/3 | 35/37 | 37/159 | 0.15 |
| gdino_tiny | 400.0 | 400.0 | 399.9 | 399.9 | 0/3 | 0/3 | 0/3 | 225/229 | 14/2 | 0.83 |
| gdino_base | 400.0 | 400.0 | 399.8 | 399.7 | 0/3 | 0/3 | 0/3 | 295/297 | 17/2 | 2.00 |
| qwen7b_decision | 117.4 (76-165) | 111.0 | 103.2 | 85.7 | 0/3 | n/a | n/a | 304/348 | 167/52 | n/a |

## Findings
- gdino_tiny and gdino_base detect the car on the very first frames even at 400 m (frame 0 box 397-405 x 177-181 px matches the GT box, conf 0.30 tiny / 0.44 base), trigger on frame 2 and brake at about 400 m: the approach is censored here too. A longer straight is not available (Town04 max 500 m), so their true detection range is >= 400 m. They are real, GT-matched detections (phantom A 0/3), but the runs degenerate to "stop at the start"; the high FP/frame (0.83, 2.00) shows the same models also box other things on the road at range.
- Censoring in the original SB (obstacle 222 m): gdino_base was censored (first detection 220.9 m = first frames in offline profiling); gdino_tiny SB first detection 182-185 m was not at the very start but is censored from the perspective of range (here 400 m). yolo11x (97-114 m), yoloworld (136-139 m) and qwen7b_decision (95 m offline) were not censored in SB: SB_long gives yolo11x 129-148 m and yoloworld 144-150 m, i.e. +30 to +40 m / +8 to +12 m (the larger obstacle distance lets the first-detection point move outward because the ego has more frames in range; the rung range itself is the same order).
- qwen7b_decision: decision mode answers yes/no for the whole frame, so its trigger is not localised; first "yes" ranges 76-165 m across reps (high variance; cannot be tied to the obstacle, phantom n/a). Possible phantom-like behaviour is therefore not measurable offline for it.
- Phantom B for yolo11x and yoloworld (1/3 each) is the leave-one-out beyond-range flag on the rep that detected farthest (not an unmatched detection): with only 3 reps per rung the "range seen by the other reps" is noisy; treat A (no GT match) as the firm metric, 0 phantoms for every localising rung.
- sim/wall ratio and run caps: no cap hit; all runs end "stopped".

## Anomalies / notes
- First driver attempts failed with "traffic manager bind error" (port 8000 held by concurrent runs of other agents); fixed with a dedicated TM port; gdino_base rep 1 needed 3 attempts for that reason, nothing else failed.
- Phantom rule is a local re-implementation (analysis/sb_long_summary.py) of the SB track's rule (qualifying detection, IoU>=0.3 with projected GT of firing-set frames) with along-route distance; analysis/phantom.py of the SB agent assumes y-axis distances and can be unified by swapping its distance for runners.route.along_dist.

## Open
Nothing unfinished; CARLA container claspr-carla-2700 stopped. Not committed to results/: raw run dirs (git-ignored).
