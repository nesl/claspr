# Class A (surveillance) results

Runs: cloud x5, device_yolo11m x5, device_yolo11n x5, edge x5. Geometry is provisional (docs/scenarios.md). Distances are 3D from the camera.


**Device tier (real Orin)**, added by the orin agent (labels `eq`, same strict pairing, 5 reps, Town02 road 12, CARLA on the 3090 Ti, port 2500, one Orin-lock hold per run). Columns `device_yolo11n` and `device_yolo11m`: the detector runs on the Jetson AGX Orin (TensorRT FP16 engines built on the Orin at 480x640 = the SA.yaml letterbox; yolo11n_fp16_orin_640.engine and yolo11m_fp16_orin_640.engine), the camera frame goes to the Orin as JPEG q90 over the real link (0.6 ms RTT, no emulated delay) through runners/orin/sa_proxy.py on flash, which keeps depth, back-projection and both speed estimators (same code as the cloud/edge server). Cloud = yolo11x (.pt, A6000), edge = yolo11l TRT FP16 (A6000). e2e/serialise rows are therefore not like-for-like: cloud/edge send raw BGR+depth over localhost; the device e2e covers client -> proxy (raw) -> JPEG encode -> Orin -> proxy, and the "server total" row is the proxy's (it includes the Orin round trip; the Orin-side inference is in each run's server_frames.csv `orin_infer_ms`). **YOLO11n has a recall problem at range**: first detection at 36.9 m against 54-57 m for cloud/edge (the target is 10 m/s, about 140 m away at the start), so only 11 speed estimates per run; YOLO11m TRT at the same input size sees it at 44.8 m (still shorter than yolo11l/x on the A6000 at 480x640: model size and the fp16 engine, same letterbox). The speed errors of the device rows are larger mainly because the estimates start later, at shorter range where the speed window is shorter.

## Per tier (mean +- sd over reps)

| metric | cloud | device_yolo11m | device_yolo11n | edge |
|---|---|---|---|---|
| first detection, distance to centre at capture (m) | 57.09 +- 2.11 (n=5) | 44.84 +- 1.81 (n=5) | 36.91 +- 1.01 (n=5) | 53.94 +- 4.43 (n=5) |
| first detection, distance to bbox surface at capture (m) | 55.23 +- 2.11 (n=5) | 42.97 +- 1.81 (n=5) | 35.04 +- 1.02 (n=5) | 52.07 +- 4.43 (n=5) |
| first detection, distance to centre at reply (m) | 56.00 +- 2.05 (n=5) | 43.18 +- 1.80 (n=5) | 35.94 +- 1.10 (n=5) | 52.90 +- 4.37 (n=5) |
| confirmed detection, distance to centre at capture (m) | 53.16 +- 2.61 (n=5) | 43.18 +- 1.80 (n=5) | 29.12 +- 6.32 (n=5) | 48.95 +- 4.83 (n=5) |
| confirmed detection, distance to bbox surface at capture (m) | 51.30 +- 2.61 (n=5) | 41.31 +- 1.81 (n=5) | 27.23 +- 6.33 (n=5) | 47.09 +- 4.83 (n=5) |
| confirmed detection, distance to centre at reply (m) | 52.19 +- 2.59 (n=5) | 41.36 +- 2.29 (n=5) | 27.83 +- 6.11 (n=5) | 47.89 +- 4.66 (n=5) |
| speed MAE (m/s) | 0.207 +- 0.107 (n=5) | 0.659 +- 0.206 (n=5) | 0.879 +- 0.365 (n=5) | 0.310 +- 0.125 (n=5) |
| speed bias (est - true, m/s) | -0.032 +- 0.134 (n=5) | -0.228 +- 0.231 (n=5) | 0.342 +- 0.549 (n=5) | 0.071 +- 0.096 (n=5) |
| speed MAE, bottom-centre ground-plane method (m/s) | 0.777 +- 0.063 (n=5) | 0.597 +- 0.048 (n=5) | 0.640 +- 0.186 (n=5) | 0.763 +- 0.026 (n=5) |
| speed bias, bottom-centre ground-plane method (m/s) | 0.692 +- 0.130 (n=5) | 0.352 +- 0.191 (n=5) | 0.500 +- 0.401 (n=5) | 0.747 +- 0.040 (n=5) |
| ground-plane MAE, plane = road mesh z 0.22 (m/s) | 0.345 +- 0.105 (n=5) | 0.418 +- 0.131 (n=5) | 0.365 +- 0.207 (n=5) | 0.322 +- 0.051 (n=5) |
| ground-plane bias, plane = road mesh z 0.22 (m/s) | 0.223 +- 0.124 (n=5) | -0.100 +- 0.183 (n=5) | 0.040 +- 0.383 (n=5) | 0.276 +- 0.039 (n=5) |
| ground-plane MAE, plane = GT bbox bottom per frame (m/s) | 0.341 +- 0.105 (n=5) | 0.418 +- 0.131 (n=5) | 0.364 +- 0.208 (n=5) | 0.319 +- 0.052 (n=5) |
| ground-plane bias, plane = GT bbox bottom per frame (m/s) | 0.218 +- 0.124 (n=5) | -0.105 +- 0.183 (n=5) | 0.035 +- 0.383 (n=5) | 0.271 +- 0.039 (n=5) |
| speed estimates per run | 36.6 +- 2.4 (n=5) | 25.6 +- 3.3 (n=5) | 11.0 +- 1.7 (n=5) | 32.2 +- 2.4 (n=5) |
| processed frames matched to GT | 45.6 +- 2.4 (n=5) | 34.6 +- 3.3 (n=5) | 20.0 +- 1.7 (n=5) | 41.2 +- 2.4 (n=5) |
| RGB/depth pairs rejected (frame/timestamp/pose mismatch) | 0.0 +- 0.0 (n=5) | 0.0 +- 0.0 (n=5) | 0.2 +- 0.4 (n=5) | 0.0 +- 0.0 (n=5) |
| RGB/depth frames left unpaired | 0.2 +- 0.4 (n=5) | 0.6 +- 0.5 (n=5) | 0.4 +- 0.5 (n=5) | 0.4 +- 0.5 (n=5) |
| e2e latency mean (ms) | 25.4 +- 0.3 (n=5) | 40.8 +- 3.4 (n=5) | 36.5 +- 3.3 (n=5) | 18.5 +- 0.3 (n=5) |
| e2e latency p90 (ms) | 27.9 +- 0.7 (n=5) | 45.8 +- 4.5 (n=5) | 40.5 +- 5.3 (n=5) | 20.6 +- 0.9 (n=5) |
| e2e latency p99 (ms) | 34.7 +- 1.3 (n=5) | 72.0 +- 15.7 (n=5) | 56.3 +- 14.1 (n=5) | 27.7 +- 1.3 (n=5) |
| server total mean (ms) | 13.3 +- 0.2 (n=5) | 25.3 +- 1.3 (n=5) | 22.5 +- 1.3 (n=5) | 5.6 +- 0.1 (n=5) |
| server inference mean (ms) | 12.7 +- 0.2 (n=5) | 25.2 +- 1.3 (n=5) | 22.5 +- 1.3 (n=5) | 5.0 +- 0.1 (n=5) |
| serialise+compress mean (ms) | 51.6 +- 1.8 (n=5) | 61.2 +- 10.5 (n=5) | 56.4 +- 8.9 (n=5) | 50.3 +- 0.9 (n=5) |
| send fps | 9.91 +- 0.21 (n=5) | 9.09 +- 0.96 (n=5) | 9.55 +- 0.68 (n=5) | 10.02 +- 0.05 (n=5) |
| frames sent | 131.8 +- 0.4 (n=5) | 127.4 +- 9.0 (n=5) | 130.4 +- 6.6 (n=5) | 132.8 +- 1.8 (n=5) |
| frames dropped | 0.0 +- 0.0 (n=5) | 13.6 +- 15.3 (n=5) | 6.2 +- 10.0 (n=5) | 0.0 +- 0.0 (n=5) |
| sim/wall ratio | 1.001 +- 0.002 (n=5) | 1.004 +- 0.002 (n=5) | 1.002 +- 0.002 (n=5) | 1.001 +- 0.001 (n=5) |
| target speed mean abs deviation from 10 m/s (m/s) | 0.067 +- 0.022 (n=5) | 0.161 +- 0.041 (n=5) | 0.129 +- 0.029 (n=5) | 0.069 +- 0.025 (n=5) |
| target speed max abs deviation (m/s) | 0.864 +- 0.095 (n=5) | 1.273 +- 0.269 (n=5) | 1.176 +- 0.111 (n=5) | 0.959 +- 0.252 (n=5) |
| client iteration dt p99 (ms) | 1.6 +- 0.2 (n=5) | 2.9 +- 1.4 (n=5) | 2.2 +- 1.2 (n=5) | 1.5 +- 0.0 (n=5) |

## Speed error vs distance (centre, m): both methods

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the central 20% of the box; ground z0 = bottom-centre pixel back-projected onto plane z = 0; ground mesh = same with plane z = 0.22 (road mesh); ground gt = plane at the GT bbox bottom of each frame.

| bin | cloud depth | cloud ground z0 | cloud ground mesh | cloud ground gt | device_yolo11m depth | device_yolo11m ground z0 | device_yolo11m ground mesh | device_yolo11m ground gt | device_yolo11n depth | device_yolo11n ground z0 | device_yolo11n ground mesh | device_yolo11n ground gt | edge depth | edge ground z0 | edge ground mesh | edge ground gt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10-20 m | 0.58 [43; +0.16] | 0.64 [43; +0.29] | 0.24 [43; -0.16] | 0.24 [43; -0.16] | 0.91 [48; +0.08] | 0.44 [48; +0.17] | 0.38 [48; -0.27] | 0.38 [48; -0.28] | 0.95 [49; +0.42] | 0.61 [49; +0.47] | 0.34 [49; +0.01] | 0.34 [49; +0.01] | 0.81 [47; +0.43] | 0.55 [47; +0.50] | 0.17 [47; +0.04] | 0.17 [47; +0.04] |
| 20-30 m | 0.11 [51; -0.10] | 0.73 [51; +0.73] | 0.26 [51; +0.26] | 0.26 [51; +0.26] | 0.46 [49; -0.31] | 0.68 [49; +0.52] | 0.42 [49; +0.06] | 0.42 [49; +0.05] | 0.13 [6; -0.13] | 0.97 [6; +0.97] | 0.49 [6; +0.49] | 0.49 [6; +0.49] | 0.09 [51; -0.08] | 0.75 [51; +0.75] | 0.28 [51; +0.28] | 0.28 [51; +0.28] |
| 30-40 m | 0.10 [51; -0.09] | 0.92 [51; +0.92] | 0.45 [51; +0.44] | 0.45 [51; +0.43] | 0.55 [31; -0.54] | 0.71 [31; +0.43] | 0.48 [31; -0.03] | 0.48 [31; -0.03] | n/a | n/a | n/a | n/a | 0.11 [48; -0.09] | 0.86 [48; +0.86] | 0.41 [48; +0.38] | 0.40 [48; +0.38] |
| 40-50 m | 0.08 [38; -0.08] | 0.81 [38; +0.78] | 0.44 [38; +0.30] | 0.44 [38; +0.30] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.06 [15; -0.05] | 1.14 [15; +1.14] | 0.65 [15; +0.65] | 0.65 [15; +0.65] |
| 50-60 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 60-80 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 80-100 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 100-150 m | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Speed error vs time since first detection (s): both methods

Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the central 20% of the box; ground z0 = bottom-centre pixel back-projected onto plane z = 0; ground mesh = same with plane z = 0.22 (road mesh); ground gt = plane at the GT bbox bottom of each frame.

| bin | cloud depth | cloud ground z0 | cloud ground mesh | cloud ground gt | device_yolo11m depth | device_yolo11m ground z0 | device_yolo11m ground mesh | device_yolo11m ground gt | device_yolo11n depth | device_yolo11n ground z0 | device_yolo11n ground mesh | device_yolo11n ground gt | edge depth | edge ground z0 | edge ground mesh | edge ground gt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 s | 0.17 [4; -0.17] | 0.27 [4; +0.15] | 0.29 [4; -0.29] | 0.30 [4; -0.30] | 0.19 [5; -0.12] | 1.22 [5; +1.22] | 0.73 [5; +0.73] | 0.73 [5; +0.73] | n/a | n/a | n/a | n/a | 0.14 [1; -0.14] | 0.91 [1; +0.91] | 0.43 [1; +0.43] | 0.42 [1; +0.42] |
| 1-2 s | 0.08 [47; -0.08] | 0.93 [47; +0.91] | 0.50 [47; +0.44] | 0.49 [47; +0.43] | 0.47 [43; -0.44] | 0.61 [43; +0.40] | 0.36 [43; -0.06] | 0.36 [43; -0.06] | 0.22 [17; -0.21] | 0.89 [17; +0.84] | 0.47 [17; +0.37] | 0.46 [17; +0.36] | 0.09 [39; -0.09] | 0.94 [39; +0.94] | 0.47 [39; +0.46] | 0.47 [39; +0.45] |
| 2-3 s | 0.09 [49; -0.08] | 0.84 [49; +0.84] | 0.37 [49; +0.36] | 0.37 [49; +0.35] | 0.59 [48; -0.43] | 0.68 [48; +0.38] | 0.50 [48; -0.08] | 0.50 [48; -0.08] | 1.15 [38; +0.61] | 0.55 [38; +0.38] | 0.31 [38; -0.07] | 0.31 [38; -0.08] | 0.09 [50; -0.08] | 0.84 [50; +0.84] | 0.38 [50; +0.37] | 0.38 [50; +0.36] |
| 3-4 s | 0.12 [49; -0.12] | 0.70 [49; +0.70] | 0.23 [49; +0.23] | 0.23 [49; +0.23] | 1.05 [31; +0.36] | 0.37 [31; +0.18] | 0.33 [31; -0.27] | 0.33 [31; -0.27] | n/a | n/a | n/a | n/a | 0.41 [49; +0.10] | 0.65 [49; +0.61] | 0.26 [49; +0.14] | 0.25 [49; +0.14] |
| 4-6 s | 0.69 [34; +0.24] | 0.66 [34; +0.22] | 0.27 [34; -0.23] | 0.27 [34; -0.23] | 1.55 [1; +1.55] | 0.25 [1; +0.25] | 0.20 [1; -0.20] | 0.20 [1; -0.20] | n/a | n/a | n/a | n/a | 0.93 [22; +0.61] | 0.51 [22; +0.51] | 0.06 [22; +0.04] | 0.06 [22; +0.04] |
| 6-8 s | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 8-14 s | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Per run

| run | first det (m, centre) | confirmed (m) | speed MAE | n_est | e2e ms | end |
|---|---|---|---|---|---|---|
| SA_cloud_yolo11x_rep1_eq | 58.23 | 56.48 | 0.191 | 38 | 25.5 | reached_end_distance |
| SA_cloud_yolo11x_rep2_eq | 57.04 | 55.05 | 0.331 | 40 | 25.4 | reached_end_distance |
| SA_cloud_yolo11x_rep3_eq | 59.65 | 51.72 | 0.111 | 35 | 25.8 | reached_end_distance |
| SA_cloud_yolo11x_rep4_eq | 56.56 | 52.57 | 0.100 | 36 | 25.2 | reached_end_distance |
| SA_cloud_yolo11x_rep5_eq | 53.97 | 49.97 | 0.302 | 34 | 25.0 | reached_end_distance |
| SA_device_yolo11m_rep1_eq | 43.88 | 42.61 | 0.454 | 28 | 37.2 | reached_end_distance |
| SA_device_yolo11m_rep2_eq | 48.03 | 46.36 | 0.921 | 28 | 43.3 | reached_end_distance |
| SA_device_yolo11m_rep3_eq | 43.93 | 42.04 | 0.559 | 26 | 39.2 | reached_end_distance |
| SA_device_yolo11m_rep4_eq | 43.81 | 42.12 | 0.833 | 20 | 45.4 | reached_end_distance |
| SA_device_yolo11m_rep5_eq | 44.56 | 42.79 | 0.526 | 26 | 38.9 | reached_end_distance |
| SA_device_yolo11n_rep1_eq | 36.01 | 24.12 | 1.385 | 10 | 35.1 | reached_end_distance |
| SA_device_yolo11n_rep2_eq | 38.59 | 36.93 | 0.625 | 14 | 35.1 | reached_end_distance |
| SA_device_yolo11n_rep3_eq | 37.11 | 35.07 | 0.454 | 10 | 42.4 | reached_end_distance |
| SA_device_yolo11n_rep4_eq | 36.44 | 24.71 | 1.056 | 10 | 34.7 | reached_end_distance |
| SA_device_yolo11n_rep5_eq | 36.42 | 24.78 | 0.876 | 11 | 35.2 | reached_end_distance |
| SA_edge_yolo11l_rep1_eq | 57.13 | 50.20 | 0.309 | 35 | 18.0 | reached_end_distance |
| SA_edge_yolo11l_rep2_eq | 58.08 | 56.82 | 0.122 | 34 | 18.5 | reached_end_distance |
| SA_edge_yolo11l_rep3_eq | 55.80 | 45.00 | 0.295 | 31 | 18.7 | reached_end_distance |
| SA_edge_yolo11l_rep4_eq | 50.98 | 47.03 | 0.355 | 32 | 18.8 | reached_end_distance |
| SA_edge_yolo11l_rep5_eq | 47.70 | 45.70 | 0.469 | 29 | 18.5 | reached_end_distance |
