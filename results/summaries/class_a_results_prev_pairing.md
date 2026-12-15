# Class A (surveillance) results

Runs: cloud x5, edge x5. Geometry is provisional (docs/scenarios.md). Distances are 3D from the camera.

## Per tier (mean +- sd over reps)

| metric | cloud | edge |
|---|---|---|
| first detection, distance to centre at capture (m) | 57.22 +- 1.16 (n=5) | 55.90 +- 3.22 (n=5) |
| first detection, distance to bbox surface at capture (m) | 55.36 +- 1.16 (n=5) | 54.04 +- 3.23 (n=5) |
| first detection, distance to centre at reply (m) | 56.09 +- 1.32 (n=5) | 54.89 +- 3.28 (n=5) |
| confirmed detection, distance to centre at capture (m) | 54.70 +- 0.52 (n=5) | 46.71 +- 6.97 (n=5) |
| confirmed detection, distance to bbox surface at capture (m) | 52.84 +- 0.52 (n=5) | 44.84 +- 6.97 (n=5) |
| confirmed detection, distance to centre at reply (m) | 53.75 +- 0.41 (n=5) | 45.68 +- 7.00 (n=5) |
| speed MAE (m/s) | 0.381 +- 0.201 (n=5) | 0.228 +- 0.126 (n=5) |
| speed bias (est - true, m/s) | -0.048 +- 0.290 (n=5) | -0.024 +- 0.161 (n=5) |
| speed MAE, bottom-centre ground-plane method (m/s) | 0.782 +- 0.032 (n=5) | 0.735 +- 0.025 (n=5) |
| speed bias, bottom-centre ground-plane method (m/s) | 0.633 +- 0.247 (n=5) | 0.735 +- 0.025 (n=5) |
| ground-plane MAE, plane = road mesh z 0.22 (m/s) | 0.445 +- 0.197 (n=5) | 0.274 +- 0.029 (n=5) |
| ground-plane bias, plane = road mesh z 0.22 (m/s) | 0.168 +- 0.234 (n=5) | 0.264 +- 0.024 (n=5) |
| ground-plane MAE, plane = GT bbox bottom per frame (m/s) | 0.443 +- 0.199 (n=5) | 0.270 +- 0.030 (n=5) |
| ground-plane bias, plane = GT bbox bottom per frame (m/s) | 0.163 +- 0.234 (n=5) | 0.259 +- 0.024 (n=5) |
| speed estimates per run | 37.0 +- 1.7 (n=5) | 30.0 +- 2.5 (n=5) |
| processed frames matched to GT | 46.0 +- 1.7 (n=5) | 39.0 +- 2.5 (n=5) |
| RGB/depth pairs rejected (frame/timestamp/pose mismatch) | n/a | n/a |
| RGB/depth frames left unpaired | 0.4 +- 0.5 (n=5) | 0.4 +- 0.5 (n=5) |
| e2e latency mean (ms) | 25.8 +- 0.7 (n=5) | 18.6 +- 0.6 (n=5) |
| e2e latency p90 (ms) | 28.4 +- 1.1 (n=5) | 20.6 +- 1.2 (n=5) |
| e2e latency p99 (ms) | 43.5 +- 14.0 (n=5) | 32.2 +- 6.4 (n=5) |
| server total mean (ms) | 13.4 +- 0.2 (n=5) | 5.7 +- 0.2 (n=5) |
| server inference mean (ms) | 12.8 +- 0.2 (n=5) | 5.1 +- 0.2 (n=5) |
| serialise+compress mean (ms) | 50.4 +- 0.8 (n=5) | 51.1 +- 2.6 (n=5) |
| send fps | 10.03 +- 0.03 (n=5) | 10.01 +- 0.01 (n=5) |
| frames sent | 134.0 +- 2.9 (n=5) | 133.0 +- 1.4 (n=5) |
| frames dropped | 0.0 +- 0.0 (n=5) | 0.0 +- 0.0 (n=5) |
| sim/wall ratio | 1.002 +- 0.002 (n=5) | 1.002 +- 0.001 (n=5) |
| target speed mean abs deviation from 10 m/s (m/s) | 0.112 +- 0.057 (n=5) | 0.089 +- 0.017 (n=5) |
| target speed max abs deviation (m/s) | 1.231 +- 0.228 (n=5) | 1.149 +- 0.034 (n=5) |
| client iteration dt p99 (ms) | 1.5 +- 0.1 (n=5) | 1.4 +- 0.0 (n=5) |

## Speed error vs distance (centre, m): both methods

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the central 20% of the box; ground z0 = bottom-centre pixel back-projected onto plane z = 0; ground mesh = same with plane z = 0.22 (road mesh); ground gt = plane at the GT bbox bottom of each frame.

| bin | cloud depth | cloud ground z0 | cloud ground mesh | cloud ground gt | edge depth | edge ground z0 | edge ground mesh | edge ground gt |
|---|---|---|---|---|---|---|---|---|
| 10-20 m | 1.00 [40; +0.32] | 0.59 [40; +0.25] | 0.34 [40; -0.20] | 0.34 [40; -0.20] | 0.51 [45; +0.18] | 0.55 [45; +0.55] | 0.10 [45; +0.09] | 0.10 [45; +0.08] |
| 20-30 m | 0.24 [53; -0.11] | 0.77 [53; +0.70] | 0.38 [53; +0.23] | 0.38 [53; +0.22] | 0.10 [53; -0.10] | 0.72 [53; +0.72] | 0.25 [53; +0.25] | 0.25 [53; +0.24] |
| 30-40 m | 0.24 [51; -0.24] | 0.90 [51; +0.79] | 0.52 [51; +0.32] | 0.51 [51; +0.31] | 0.12 [45; -0.12] | 0.91 [45; +0.91] | 0.44 [45; +0.43] | 0.44 [45; +0.43] |
| 40-50 m | 0.16 [41; -0.14] | 0.84 [41; +0.69] | 0.58 [41; +0.23] | 0.57 [41; +0.22] | 0.13 [7; -0.13] | 0.92 [7; +0.92] | 0.44 [7; +0.44] | 0.43 [7; +0.43] |
| 50-60 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 60-80 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 80-100 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 100-150 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Speed error vs time since first detection (s): both methods

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the central 20% of the box; ground z0 = bottom-centre pixel back-projected onto plane z = 0; ground mesh = same with plane z = 0.22 (road mesh); ground gt = plane at the GT bbox bottom of each frame.

| bin | cloud depth | cloud ground z0 | cloud ground mesh | cloud ground gt | edge depth | edge ground z0 | edge ground mesh | edge ground gt |
|---|---|---|---|---|---|---|---|---|
| 0-1 s | 0.16 [6; -0.16] | 0.57 [6; +0.11] | 0.54 [6; -0.33] | 0.54 [6; -0.34] | n/a | n/a | n/a | n/a |
| 1-2 s | 0.15 [46; -0.14] | 0.94 [46; +0.87] | 0.59 [46; +0.39] | 0.59 [46; +0.39] | 0.15 [21; -0.15] | 0.93 [21; +0.93] | 0.48 [21; +0.46] | 0.48 [21; +0.45] |
| 2-3 s | 0.28 [51; -0.28] | 0.81 [51; +0.64] | 0.46 [51; +0.17] | 0.46 [51; +0.17] | 0.09 [49; -0.09] | 0.85 [49; +0.85] | 0.38 [49; +0.38] | 0.37 [49; +0.37] |
| 3-4 s | 0.21 [49; -0.07] | 0.75 [49; +0.72] | 0.36 [49; +0.25] | 0.36 [49; +0.24] | 0.13 [49; -0.13] | 0.65 [49; +0.65] | 0.20 [49; +0.19] | 0.19 [49; +0.18] |
| 4-6 s | 1.18 [33; +0.43] | 0.61 [33; +0.21] | 0.35 [33; -0.23] | 0.35 [33; -0.24] | 0.66 [31; +0.35] | 0.54 [31; +0.54] | 0.09 [31; +0.08] | 0.09 [31; +0.08] |
| 6-8 s | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 8-14 s | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Per run

| run | first det (m, centre) | confirmed (m) | speed MAE | n_est | e2e ms | end |
|---|---|---|---|---|---|---|
| SA_cloud_yolo11x_rep1_run | 56.30 | 53.99 | 0.739 | 40 | 26.9 | reached_end_distance |
| SA_cloud_yolo11x_rep2_run | 56.38 | 55.00 | 0.269 | 36 | 25.2 | reached_end_distance |
| SA_cloud_yolo11x_rep3_run | 59.17 | 54.31 | 0.291 | 37 | 25.5 | reached_end_distance |
| SA_cloud_yolo11x_rep4_run | 57.14 | 55.16 | 0.311 | 36 | 25.2 | reached_end_distance |
| SA_cloud_yolo11x_rep5_run | 57.10 | 55.06 | 0.293 | 36 | 26.0 | reached_end_distance |
| SA_edge_yolo11l_rep1_run | 51.00 | 49.11 | 0.148 | 30 | 18.8 | reached_end_distance |
| SA_edge_yolo11l_rep2_run | 57.30 | 46.60 | 0.309 | 33 | 18.9 | reached_end_distance |
| SA_edge_yolo11l_rep3_run | 54.31 | 42.48 | 0.138 | 26 | 18.3 | reached_end_distance |
| SA_edge_yolo11l_rep4_run | 58.74 | 56.86 | 0.134 | 31 | 19.4 | reached_end_distance |
| SA_edge_yolo11l_rep5_run | 58.14 | 38.48 | 0.410 | 30 | 17.7 | reached_end_distance |
