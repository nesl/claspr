# Class A (surveillance) results

Runs: cloud x5, edge x5. Geometry is provisional (docs/scenarios.md). Distances are 3D from the camera.

## Per tier (mean +- sd over reps)

| metric | cloud | edge |
|---|---|---|
| first detection, distance to centre at capture (m) | 57.09 +- 2.11 (n=5) | 53.94 +- 4.43 (n=5) |
| first detection, distance to bbox surface at capture (m) | 55.23 +- 2.11 (n=5) | 52.07 +- 4.43 (n=5) |
| first detection, distance to centre at reply (m) | 56.00 +- 2.05 (n=5) | 52.90 +- 4.37 (n=5) |
| confirmed detection, distance to centre at capture (m) | 53.16 +- 2.61 (n=5) | 48.95 +- 4.83 (n=5) |
| confirmed detection, distance to bbox surface at capture (m) | 51.30 +- 2.61 (n=5) | 47.09 +- 4.83 (n=5) |
| confirmed detection, distance to centre at reply (m) | 52.19 +- 2.59 (n=5) | 47.89 +- 4.66 (n=5) |
| speed MAE (m/s) | 0.207 +- 0.107 (n=5) | 0.310 +- 0.125 (n=5) |
| speed bias (est - true, m/s) | -0.032 +- 0.134 (n=5) | 0.071 +- 0.096 (n=5) |
| speed MAE, bottom-centre ground-plane method (m/s) | 0.777 +- 0.063 (n=5) | 0.763 +- 0.026 (n=5) |
| speed bias, bottom-centre ground-plane method (m/s) | 0.692 +- 0.130 (n=5) | 0.747 +- 0.040 (n=5) |
| speed estimates per run | 36.6 +- 2.4 (n=5) | 32.2 +- 2.4 (n=5) |
| processed frames matched to GT | 45.6 +- 2.4 (n=5) | 41.2 +- 2.4 (n=5) |
| RGB/depth pairs rejected (frame/timestamp/pose mismatch) | 0.0 +- 0.0 (n=5) | 0.0 +- 0.0 (n=5) |
| RGB/depth frames left unpaired | 0.2 +- 0.4 (n=5) | 0.4 +- 0.5 (n=5) |
| e2e latency mean (ms) | 25.4 +- 0.3 (n=5) | 18.5 +- 0.3 (n=5) |
| e2e latency p90 (ms) | 27.9 +- 0.7 (n=5) | 20.6 +- 0.9 (n=5) |
| e2e latency p99 (ms) | 34.7 +- 1.3 (n=5) | 27.7 +- 1.3 (n=5) |
| server total mean (ms) | 13.3 +- 0.2 (n=5) | 5.6 +- 0.1 (n=5) |
| server inference mean (ms) | 12.7 +- 0.2 (n=5) | 5.0 +- 0.1 (n=5) |
| serialise+compress mean (ms) | 51.6 +- 1.8 (n=5) | 50.3 +- 0.9 (n=5) |
| send fps | 9.91 +- 0.21 (n=5) | 10.02 +- 0.05 (n=5) |
| frames sent | 131.8 +- 0.4 (n=5) | 132.8 +- 1.8 (n=5) |
| frames dropped | 0.0 +- 0.0 (n=5) | 0.0 +- 0.0 (n=5) |
| sim/wall ratio | 1.001 +- 0.002 (n=5) | 1.001 +- 0.001 (n=5) |
| target speed mean abs deviation from 10 m/s (m/s) | 0.067 +- 0.022 (n=5) | 0.069 +- 0.025 (n=5) |
| target speed max abs deviation (m/s) | 0.864 +- 0.095 (n=5) | 0.959 +- 0.252 (n=5) |
| client iteration dt p99 (ms) | 1.6 +- 0.2 (n=5) | 1.5 +- 0.0 (n=5) |

## Speed error vs distance (centre, m): both methods

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the central 20% of the box; ground = bottom-centre pixel of the box back-projected onto the ground plane.

| bin | cloud depth | cloud ground | edge depth | edge ground |
|---|---|---|---|---|
| 10-20 m | 0.58 [43; +0.16] | 0.64 [43; +0.29] | 0.81 [47; +0.43] | 0.55 [47; +0.50] |
| 20-30 m | 0.11 [51; -0.10] | 0.73 [51; +0.73] | 0.09 [51; -0.08] | 0.75 [51; +0.75] |
| 30-40 m | 0.10 [51; -0.09] | 0.92 [51; +0.92] | 0.11 [48; -0.09] | 0.86 [48; +0.86] |
| 40-50 m | 0.08 [38; -0.08] | 0.81 [38; +0.78] | 0.06 [15; -0.05] | 1.14 [15; +1.14] |
| 50-60 m | n/a | n/a | n/a | n/a |
| 60-80 m | n/a | n/a | n/a | n/a |
| 80-100 m | n/a | n/a | n/a | n/a |
| 100-150 m | n/a | n/a | n/a | n/a |

## Speed error vs time since first detection (s): both methods

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the central 20% of the box; ground = bottom-centre pixel of the box back-projected onto the ground plane.

| bin | cloud depth | cloud ground | edge depth | edge ground |
|---|---|---|---|---|
| 0-1 s | 0.17 [4; -0.17] | 0.27 [4; +0.15] | 0.14 [1; -0.14] | 0.91 [1; +0.91] |
| 1-2 s | 0.08 [47; -0.08] | 0.93 [47; +0.91] | 0.09 [39; -0.09] | 0.94 [39; +0.94] |
| 2-3 s | 0.09 [49; -0.08] | 0.84 [49; +0.84] | 0.09 [50; -0.08] | 0.84 [50; +0.84] |
| 3-4 s | 0.12 [49; -0.12] | 0.70 [49; +0.70] | 0.41 [49; +0.10] | 0.65 [49; +0.61] |
| 4-6 s | 0.69 [34; +0.24] | 0.66 [34; +0.22] | 0.93 [22; +0.61] | 0.51 [22; +0.51] |
| 6-8 s | n/a | n/a | n/a | n/a |
| 8-14 s | n/a | n/a | n/a | n/a |

## Per run

| run | first det (m, centre) | confirmed (m) | speed MAE | n_est | e2e ms | end |
|---|---|---|---|---|---|---|
| SA_cloud_yolo11x_rep1_eq | 58.23 | 56.48 | 0.191 | 38 | 25.5 | reached_end_distance |
| SA_cloud_yolo11x_rep2_eq | 57.04 | 55.05 | 0.331 | 40 | 25.4 | reached_end_distance |
| SA_cloud_yolo11x_rep3_eq | 59.65 | 51.72 | 0.111 | 35 | 25.8 | reached_end_distance |
| SA_cloud_yolo11x_rep4_eq | 56.56 | 52.57 | 0.100 | 36 | 25.2 | reached_end_distance |
| SA_cloud_yolo11x_rep5_eq | 53.97 | 49.97 | 0.302 | 34 | 25.0 | reached_end_distance |
| SA_edge_yolo11l_rep1_eq | 57.13 | 50.20 | 0.309 | 35 | 18.0 | reached_end_distance |
| SA_edge_yolo11l_rep2_eq | 58.08 | 56.82 | 0.122 | 34 | 18.5 | reached_end_distance |
| SA_edge_yolo11l_rep3_eq | 55.80 | 45.00 | 0.295 | 31 | 18.7 | reached_end_distance |
| SA_edge_yolo11l_rep4_eq | 50.98 | 47.03 | 0.355 | 32 | 18.8 | reached_end_distance |
| SA_edge_yolo11l_rep5_eq | 47.70 | 45.70 | 0.469 | 29 | 18.5 | reached_end_distance |

## Notes

- These are the runs with the strict pairing rule (image.frame, image.timestamp and transform all equal;
  label `eq`). All 1,325 selected pairs passed: 0 rejected (0 frame, 0 timestamp, 0 pose mismatches); 0 to 1
  frame per run was left unpaired (arrived without a partner).
- Both speed estimators are reported side by side. The depth method (central 20%) has MAE 0.21 (cloud) and
  0.31 (edge) m/s overall, about 0.1 m/s between 20 and 50 m, and larger error at 10-20 m (0.6 to 0.8). The
  bottom-centre ground-plane method has MAE 0.78 / 0.76 m/s with a consistent positive bias of about +0.7
  (a scale error of about 7%, plane z = 0 not tuned), and is not better than the depth method except
  marginally at 10-20 m. The near-range increase of the depth method is therefore not removed by the
  ground-contact method either (0.55-0.64 at 10-20 m).
- Versus the previous pairing runs (`class_a_results_prev_pairing.md`, pairs matched by frame only): first
  detection 57.1 / 53.9 m (cloud / edge) vs 57.2 / 55.9; confirmed 53.2 / 49.0 vs 54.7 / 46.7; depth-method
  MAE 0.21 / 0.31 vs 0.38 / 0.23. Differences are within the rep-to-rep spread (sd 0.1 to 0.2 for MAE, 2 to 7 m
  for detection distance); with 5 reps there is no tier ordering in speed error (cloud lower here, edge
  lower before).
- Thesis comparison unchanged: cloud above 50 m reproduced; edge about 38 m not (54 m first, 49 m
  confirmed); edge speed error is not 2x cloud's in the earlier runs and is 1.5x here (0.31 vs 0.21), still
  well below 1 m/s; device tier not run.
