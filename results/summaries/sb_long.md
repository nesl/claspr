# SB_long: Class B with the obstacle at 400 m

Town04 road 49 lane 4 (straight highway lane, 450 m, no steering needed), ego audi.tt 40 mph, static tesla model3 400 m ahead (origin to origin at spawn; SB relative pose: 0.72 m right of the ego line, yaw +90 deg to the ego), camera 800x600 FOV 60, latest_only, 10 fps, warm-up 10, trigger k=2 W=0.5 s, SB brake parameters, weather as SB, CARLA Epic headless. Edge placement (model on the A6000, no network). 3 reps (seeds 1001-1003). Distances are along the route in m before the obstacle (origin to origin, as SB); brake rx / stop / first detection are means over runs where the brake arrived (min-max of first detection in the second column group). e2e = per-frame send-to-reply (ms), mean of the per-run p50/p90. Source: results/SB_long (run dirs), per-run table sb_long_runs.csv.

| rung | runs (braked) | first det (m) mean [min-max] | first true-hit (m) | first trigger (m) | brake rx (m) | stop (m) | collision | phantom A (no GT match) | phantom B (A or beyond range) | max true range (m) / r50 (m) | e2e p50/p90 (ms) | dropped / sent | FP/frame | capped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11x | 3 (3) | 135.7 [129.3-147.9] | 135.7 | 133.1 | 130.4 | 112.9 | 0.00 | 0/3 | 1/3 | 147.9 / 120.0 | 34 / 37 | 37 / 166 | 0.01 | 0 |
| yoloworld | 3 (3) | 146.7 [144.0-150.4] | 146.7 | 145.1 | 142.7 | 124.8 | 0.00 | 0/3 | 1/3 | 150.4 / 140.0 | 35 / 37 | 37 / 159 | 0.15 | 0 |
| gdino_tiny | 3 (3) | 400.0 [400.0-400.0] | 400.0 | 400.0 | 399.9 | 399.9 | 0.00 | 0/3 | 0/3 | 400.0 / 390.0 | 225 / 229 | 14 / 2 | 0.83 | 0 |
| gdino_base | 3 (3) | 400.0 [400.0-400.0] | 400.0 | 400.0 | 399.8 | 399.7 | 0.00 | 0/3 | 0/3 | 400.0 / 390.0 | 295 / 297 | 17 / 2 | 2.00 | 0 |
| qwen7b_decision | 3 (3) | 117.4 [75.6-165.2] | - | 111.0 | 103.2 | 85.7 | 0.00 | n/a | n/a | - / - | 304 / 348 | 167 / 52 | - | 0 |

first true-hit = farthest frame with a GT-matched detection (IoU >= 0.3) in the run, whether or not it triggered. Phantom rules, GT box and the beyond-range definition are in the docstring of analysis/sb_long_summary.py (max true range is the largest distance with a GT-matched detection over the rung's SB_long frames; beyond-range uses leave-one-run-out). Qwen decision mode has no localisation (one full-frame box per 'yes'), so phantom and FP/frame are n/a. Pixel size of the obstacle at 400 m: GT box about 8.5 x 2.7 px (side-on car, gt_frames.csv; a rear view would be about 3.3 x 2.5 px).

## Censoring in the original SB (obstacle at about 222 m)

- yolo11x: SB first detection (m) 98.6, 113.9, 99.8, 97.5, 108.2, 100.7, 111.5, 98.3, 101.5, 109.2, 96.7, 111.2, 107.9, 107.3, 97.6; SB_long first detection (m) 147.9, 129.3, 129.9.
- yoloworld: SB first detection (m) 138.9, 136.2; SB_long first detection (m) 150.4, 144.0, 145.8.
- gdino_tiny: SB first detection (m) 184.8, 181.6; SB_long first detection (m) 400.0, 400.0, 400.0.
- gdino_base: SB first detection (m) no SB run; offline profiling (profiling_rungs.md) first detection 220.9 m = the first frames (CENSORED: detected on the first frames, true range unknown); SB_long first detection (m) 400.0, 400.0, 400.0.
- qwen7b_decision: SB first detection (m) no SB run; offline profiling first detection 94.7 m; SB_long first detection (m) 75.6, 111.3, 165.2.
