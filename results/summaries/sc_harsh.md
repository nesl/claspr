# SC_harsh results

## SC_harsh (closer leader, harder brake; same rungs and networks as SC_stress)

Scenario `configs/scenarios/SC_harsh.yaml`: leader starts 15 m ahead (stress: 30 m), ego headway law d0 7.5 m + 0.75 s * v (stress: 15 m + 1.5 s * v), leader hard brake 10 -> 0 m/s at -9 m/s^2 (stress: -6). Rest identical (profile, PID + coast, remote detector rungs, networks on the detector link). In SC_stress no cell collided and min gap was about 17 m; harsh halves the margin and shortens the leader stop distance from 8.3 m to 5.6 m.

Progress: 1 runs done of 45 planned; collisions = runs with bumper gap < 0 (the kinematic leader has physics off, so the ego passes through it; later phases of a collided run are not meaningful); min gap shown as mean over reps / worst rep; min TTC = lowest of the reps; brake reaction = time from leader brake start to the first ego tick with brake > 0.1 (mean).

| rung | net | n | gap RMS m | min gap m (mean / worst) | collisions (runs) | min TTC s | hard-brake recall | brake reaction s | total age p50 / p90 ms | stress min gap m | stress collisions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11m_trt_orin | none | 1 | 1.5 | 5.4 / 5.4 | 0 | 1.1 | 1.00 | 0.40 | 564 / 640 | 16.9 | 0 |
| yolo11m_trt_orin | wifi | 0 | not run yet | - | - | - | - | - | - | - | - |
| yolo11m_trt_orin | 5g | 0 | not run yet | - | - | - | - | - | - | - | - |
| yoloworld_orin | none | 0 | not run yet | - | - | - | - | - | - | - | - |
| yoloworld_orin | wifi | 0 | not run yet | - | - | - | - | - | - | - | - |
| yoloworld_orin | 5g | 0 | not run yet | - | - | - | - | - | - | - | - |
| yoloworld_edge | none | 0 | not run yet | - | - | - | - | - | - | - | - |
| yoloworld_edge | wifi | 0 | not run yet | - | - | - | - | - | - | - | - |
| yoloworld_edge | 5g | 0 | not run yet | - | - | - | - | - | - | - | - |
| gdino_tiny_edge | none | 0 | not run yet | - | - | - | - | - | - | - | - |
| gdino_tiny_edge | wifi | 0 | not run yet | - | - | - | - | - | - | - | - |
| gdino_tiny_edge | 5g | 0 | not run yet | - | - | - | - | - | - | - | - |
| yolov8x_cloud | none | 0 | not run yet | - | - | - | - | - | - | - | - |
| yolov8x_cloud | wifi | 0 | not run yet | - | - | - | - | - | - | - | - |
| yolov8x_cloud | 5g | 0 | not run yet | - | - | - | - | - | - | - | - |

<!-- NARRATIVE --> does the harsh variant separate the rungs: where do collisions begin, and what does the network add.

