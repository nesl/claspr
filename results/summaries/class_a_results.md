# Class A (surveillance) results

Runs: cloud x5, edge x5. Geometry is provisional (docs/scenarios.md). Distances are 3D from the camera.

## Per tier (mean +- sd over reps)

| metric | cloud | edge |
|---|---|---|
| first detection, distance to centre at capture (m) | 56.22 +- 3.92 (n=5) | 51.77 +- 5.02 (n=5) |
| first detection, distance to bbox surface at capture (m) | 54.35 +- 3.92 (n=5) | 49.90 +- 5.02 (n=5) |
| first detection, distance to centre at reply (m) | 54.84 +- 3.84 (n=5) | 50.79 +- 5.02 (n=5) |
| confirmed detection, distance to centre at capture (m) | 53.26 +- 3.45 (n=5) | 45.22 +- 2.25 (n=5) |
| confirmed detection, distance to bbox surface at capture (m) | 51.40 +- 3.45 (n=5) | 43.36 +- 2.25 (n=5) |
| confirmed detection, distance to centre at reply (m) | 52.15 +- 3.37 (n=5) | 44.20 +- 2.37 (n=5) |
| speed MAE (m/s) | 0.327 +- 0.206 (n=5) | 0.212 +- 0.114 (n=5) |
| speed bias (est - true, m/s) | 0.120 +- 0.151 (n=5) | -0.001 +- 0.147 (n=5) |
| speed estimates per run | 32.4 +- 4.2 (n=5) | 27.4 +- 4.2 (n=5) |
| processed frames matched to GT | 43.8 +- 4.0 (n=5) | 37.2 +- 3.2 (n=5) |
| e2e latency mean (ms) | 24.7 +- 0.2 (n=5) | 18.1 +- 0.2 (n=5) |
| e2e latency p90 (ms) | 26.9 +- 0.9 (n=5) | 20.1 +- 0.4 (n=5) |
| e2e latency p99 (ms) | 32.2 +- 3.1 (n=5) | 26.1 +- 2.2 (n=5) |
| server total mean (ms) | 13.2 +- 0.1 (n=5) | 5.6 +- 0.1 (n=5) |
| server inference mean (ms) | 12.6 +- 0.1 (n=5) | 5.0 +- 0.1 (n=5) |
| serialise+compress mean (ms) | 41.0 +- 0.8 (n=5) | 42.3 +- 0.9 (n=5) |
| send fps | 9.85 +- 0.14 (n=5) | 9.97 +- 0.04 (n=5) |
| frames sent | 129.4 +- 1.8 (n=5) | 131.0 +- 0.7 (n=5) |
| frames dropped | 2.0 +- 1.6 (n=5) | 0.4 +- 0.5 (n=5) |
| sim/wall ratio | 1.000 +- 0.000 (n=5) | 1.000 +- 0.000 (n=5) |
| target speed mean abs deviation from 10 m/s (m/s) | 0.052 +- 0.001 (n=5) | 0.051 +- 0.000 (n=5) |
| target speed max abs deviation (m/s) | 0.598 +- 0.114 (n=5) | 0.556 +- 0.085 (n=5) |
| client iteration dt p99 (ms) | 1.6 +- 0.2 (n=5) | 1.5 +- 0.1 (n=5) |

## Speed error vs distance (centre, m)

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps.

| bin | cloud | edge |
|---|---|---|
| 10-20 m | 1.14 [35; +0.91] | 0.48 [41; +0.19] |
| 20-30 m | 0.13 [50; -0.13] | 0.10 [49; -0.06] |
| 30-40 m | 0.10 [46; -0.08] | 0.11 [45; -0.11] |
| 40-50 m | 0.07 [31; -0.07] | 0.02 [2; -0.01] |
| 50-60 m | n/a | n/a |
| 60-80 m | n/a | n/a |
| 80-100 m | n/a | n/a |
| 100-150 m | n/a | n/a |

## Speed error vs time since first detection (s)

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps.

| bin | cloud | edge |
|---|---|---|
| 0-1 s | 0.12 [5; -0.12] | 0.10 [5; -0.07] |
| 1-2 s | 0.08 [44; -0.06] | 0.11 [33; -0.11] |
| 2-3 s | 0.10 [47; -0.09] | 0.11 [47; -0.07] |
| 3-4 s | 0.28 [39; -0.03] | 0.26 [39; +0.01] |
| 4-6 s | 1.24 [27; +1.06] | 0.76 [13; +0.52] |
| 6-8 s | n/a | n/a |
| 8-14 s | n/a | n/a |

## Per run

| run | first det (m, centre) | confirmed (m) | speed MAE | n_est | e2e ms | end |
|---|---|---|---|---|---|---|
| SA_cloud_yolo11x_rep1_run | 57.47 | 55.48 | 0.654 | 33 | 24.6 | reached_end_distance |
| SA_cloud_yolo11x_rep2_run | 57.34 | 55.34 | 0.299 | 35 | 24.5 | reached_end_distance |
| SA_cloud_yolo11x_rep3_run | 49.42 | 47.47 | 0.312 | 26 | 24.7 | reached_end_distance |
| SA_cloud_yolo11x_rep4_run | 57.29 | 55.37 | 0.288 | 37 | 24.6 | reached_end_distance |
| SA_cloud_yolo11x_rep5_run | 59.56 | 52.63 | 0.082 | 31 | 25.0 | reached_end_distance |
| SA_edge_yolo11l_rep1_run | 57.13 | 41.29 | 0.112 | 23 | 17.9 | reached_end_distance |
| SA_edge_yolo11l_rep2_run | 47.42 | 45.42 | 0.320 | 23 | 18.0 | reached_end_distance |
| SA_edge_yolo11l_rep3_run | 57.37 | 46.52 | 0.350 | 32 | 17.8 | reached_end_distance |
| SA_edge_yolo11l_rep4_run | 48.48 | 46.41 | 0.116 | 30 | 18.2 | reached_end_distance |
| SA_edge_yolo11l_rep5_run | 48.45 | 46.48 | 0.164 | 29 | 18.2 | reached_end_distance |

## Comparison with the thesis expectations (qualitative)

The thesis reference numbers are not backed by stored code or data (docs/internal/ch3_errata.md), the
geometry here is provisional and was not tuned to them. Plainly:

- First detection: cloud (YOLO11x) about 56 m, edge (YOLO11l FP16 TensorRT) about 52 m (centre distance at
  capture). The thesis said cloud > 50 m (consistent) and edge about 38 m (not reproduced: the edge model
  detects only a few metres later than the cloud model, and the 5 m gap is about one sd). With the
  3-consecutive-frame confirmation the gap widens to about 8 m (53 m vs 45 m), nearer to the thesis
  direction but still far from 38 m. The device tier (about 20 m) was not run (TODO, waits for Orin profiling).
- Speed error: edge MAE 0.21 m/s, cloud 0.33 m/s. The thesis expected edge about 2x cloud and about 1 m/s;
  here edge is not worse than cloud and both are well below 1 m/s. The difference between tiers is not
  significant with 5 reps (sd 0.11 to 0.21).
- Where the error comes from: between about 20 m and 50 m the error is 0.1 m/s for both tiers. Below
  20 m it grows (cloud 1.1 m/s, edge 0.5 m/s, a few outlier depths) because RGB and depth are captured
  one sim tick apart (the depth frame is the next frame in 95% of sent frames, +0.033 s; 4.6% of sent frames have no depth within +-1 frame and yield no position), so the central region of the
  box can fall on background when the target is large and close. This is a property of the specified method and
  the async world, not tuned away.
- Detection range is set mostly by target size in pixels (800 px wide, FOV 90: a car is about 6 px wide at
  140 m and about 15 px at 55 m), so both models first detect at 45 to 60 m; the first-detection spread
  across reps (sd 4 to 5 m) is the same size as the tier difference.
