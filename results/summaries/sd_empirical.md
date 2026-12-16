# SD empirical EMERGENCY table (policy arbiter_emp)

Source: 284 SB / SB_long / Orin-real-screen runs (car and person obstacles, all tiers) found under the main checkout and the sb, orin, sbl and h100 worktrees; 127 car-obstacle runs enter the table. NO SD episodes were used, so the Friday sweep is out-of-sample.

Per run: the logged frames of the screen (server_frames.csv hit flags, frames.csv capture times, delays.csv down-link delays) are replayed through the common SD trigger rule k=2, W=0.5 s (analysis/trigger_resummary.process_run, exact for rules at least as loose as the logged one: screen2 used k=3, W=0.3 s). `trigger distance` = bumper distance to the obstacle when the brake command is received; `lag` = first positive frame to brake received. A run whose frames never satisfy the rule counts as a failure (no brake). Emulated-device runs (`device_emul`, edge placement with Orin latency padding) are excluded because their latency is not the Orin's; so is yolo11m@edge_a6000 (only measured as emulated device), which therefore has no cell and cannot be chosen by arbiter_emp.

## Cells (car obstacle)

| rung@placement | net | mph | n | braked | trigger distance m mean (p10/p50/p90) | P(distance >= 50 m) | lag s mean (p10/p50/p90) | P(lag <= 0.3 s) |
|---|---|---|---|---|---|---|---|---|
| gdino_tiny@edge_a6000 | 5g | 40 | 8 | 8 | 154.5 (131.6/164.7/170.3) | 1.00 | 0.59 (0.47/0.55/0.78) | 0.00 |
| gdino_tiny@edge_a6000 | 5g | 60 | 4 | 4 | 169.7 (140.9/171.6/196.9) | 1.00 | 0.61 (0.50/0.61/0.72) | 0.00 |
| gdino_tiny@edge_a6000 | none | 40 | 8 | 8 | 173.9 (160.7/172.7/190.4) | 1.00 | 0.49 (0.36/0.47/0.62) | 0.00 |
| gdino_tiny@edge_a6000 | none | 60 | 4 | 4 | 141.0 (121.9/141.3/159.9) | 1.00 | 0.61 (0.45/0.62/0.77) | 0.00 |
| gdino_tiny@edge_a6000 | wifi | 40 | 8 | 8 | 171.0 (134.3/179.1/190.8) | 1.00 | 0.54 (0.42/0.51/0.68) | 0.00 |
| gdino_tiny@edge_a6000 | wifi | 60 | 4 | 4 | 174.2 (135.2/178.7/209.5) | 1.00 | 0.62 (0.52/0.61/0.73) | 0.00 |
| yolo11m@device_orin | none | 40 | 4 | 4 | 89.8 (88.0/89.0/92.2) | 1.00 | 0.34 (0.26/0.36/0.41) | 0.25 |
| yolo11x@edge_a6000 | 5g | 20 | 5 | 5 | 106.0 (102.7/107.0/108.6) | 1.00 | 0.40 (0.30/0.32/0.54) | 0.20 |
| yolo11x@edge_a6000 | 5g | 40 | 5 | 5 | 99.6 (96.6/98.1/103.4) | 1.00 | 0.37 (0.33/0.36/0.42) | 0.00 |
| yolo11x@edge_a6000 | 5g | 60 | 5 | 5 | 86.2 (81.6/86.3/91.1) | 1.00 | 0.44 (0.32/0.36/0.61) | 0.00 |
| yolo11x@edge_a6000 | none | 20 | 5 | 5 | 99.7 (96.9/100.0/102.2) | 1.00 | 0.30 (0.20/0.31/0.39) | 0.40 |
| yolo11x@edge_a6000 | none | 40 | 10 | 10 | 96.6 (92.3/95.7/101.7) | 1.00 | 0.35 (0.22/0.28/0.58) | 0.50 |
| yolo11x@edge_a6000 | none | 60 | 5 | 5 | 92.3 (87.8/92.6/96.1) | 1.00 | 0.22 (0.20/0.20/0.26) | 1.00 |
| yolo11x@edge_a6000 | wifi | 20 | 5 | 5 | 104.9 (101.3/106.2/107.7) | 1.00 | 0.36 (0.26/0.30/0.50) | 0.40 |
| yolo11x@edge_a6000 | wifi | 40 | 5 | 5 | 96.4 (93.0/95.0/101.2) | 1.00 | 0.38 (0.30/0.34/0.49) | 0.20 |
| yolo11x@edge_a6000 | wifi | 60 | 5 | 5 | 89.1 (86.0/88.6/92.7) | 1.00 | 0.33 (0.29/0.34/0.37) | 0.20 |
| yoloworld@device_orin | none | 40 | 1 | 1 | 143.1 (143.1/143.1/143.1) | 1.00 | 0.36 (0.36/0.36/0.36) | 0.00 |
| yoloworld@edge_a6000 | 5g | 40 | 8 | 8 | 139.4 (132.9/138.6/146.9) | 1.00 | 0.28 (0.16/0.28/0.43) | 0.50 |
| yoloworld@edge_a6000 | 5g | 60 | 4 | 4 | 133.3 (125.7/130.6/143.1) | 1.00 | 0.32 (0.22/0.35/0.38) | 0.25 |
| yoloworld@edge_a6000 | none | 40 | 8 | 8 | 140.4 (133.2/142.3/146.2) | 1.00 | 0.18 (0.14/0.14/0.26) | 1.00 |
| yoloworld@edge_a6000 | none | 60 | 4 | 4 | 135.2 (129.9/135.8/140.0) | 1.00 | 0.24 (0.22/0.24/0.27) | 1.00 |
| yoloworld@edge_a6000 | wifi | 40 | 8 | 8 | 143.3 (138.2/144.3/147.5) | 1.00 | 0.21 (0.16/0.21/0.27) | 1.00 |
| yoloworld@edge_a6000 | wifi | 60 | 4 | 4 | 135.9 (132.3/135.7/139.6) | 1.00 | 0.29 (0.26/0.28/0.33) | 0.75 |

P(brake received before X m) for X = 20..80 m is in sd_empirical_table.csv (columns p_before_X, plus p_lag_le_T for T = 0.10..1.00 s). At 40 and 60 mph every YOLO-class cell has P(distance >= 80 m) of about 1: the SB obstacle is detectable from 85 to 100 m, so the distance statistic saturates for the late-reveal ranges of SD (45 to 60 m) and cannot rank the choices there.

## Why the selection statistic is the trigger lag, not the trigger distance

The SD obstacle appears at 45 to 60 m. A choice's SB trigger distance (85 to 100 m for yolo11m/x, 135 to 175 m for yoloworld and gdino_tiny) measures how early the obstacle becomes detectable, which is irrelevant once the obstacle only appears at 50 m. What carries over is the time a choice needs, once the obstacle is visible, to produce the second positive and deliver the brake (the lag). arbiter_emp therefore maximises the shrunk probability that the brake is received within t_crit = (gap - v^2/(2 a) - margin) / v (a = 6 m/s^2, margin = 3 m, SD.yaml EMERGENCY deadline parameters), with no deadline-feasibility gating and no 40 ms floor. Shrinkage m = 3 toward the table-wide mean, minimum n = 3, speed interpolated linearly between the 40 and 60 mph cells (SD cruise 24 m/s = 53.7 mph, flagged when extrapolated), network falls back to any measured network of the same (rung, placement). If the stop is already infeasible (t_crit <= 0) the lowest mean lag wins. A 0.10 hysteresis on the score avoids flapping.

## What the table says at SD speed (24 m/s, wifi)

| gap m | t_crit s | choice | P(lag <= t_crit) shrunk | mean lag s | n |
|---|---|---|---|---|---|
| 45 | -0.25 | yolo11m@device_orin | 0.00 | 0.34 | 4.0 (extrapolated) |
| 45 | -0.25 | yolo11x@edge_a6000 | 0.00 | 0.35 | 5.0 |
| 45 | -0.25 | yoloworld@edge_a6000 **(chosen)** | 0.00 | 0.27 | 5.3 |
| 45 | -0.25 | gdino_tiny@edge_a6000 | 0.00 | 0.60 | 5.3 |
| 50 | -0.04 | yolo11m@device_orin | 0.00 | 0.34 | 4.0 (extrapolated) |
| 50 | -0.04 | yolo11x@edge_a6000 | 0.00 | 0.35 | 5.0 |
| 50 | -0.04 | yoloworld@edge_a6000 **(chosen)** | 0.00 | 0.27 | 5.3 |
| 50 | -0.04 | gdino_tiny@edge_a6000 | 0.00 | 0.60 | 5.3 |
| 55 | 0.17 | yoloworld@edge_a6000 **(chosen)** | 0.05 | 0.27 | 5.3 |
| 55 | 0.17 | yolo11m@device_orin | 0.02 | 0.34 | 4.0 (extrapolated) |
| 55 | 0.17 | yolo11x@edge_a6000 | 0.01 | 0.35 | 5.0 |
| 55 | 0.17 | gdino_tiny@edge_a6000 | 0.01 | 0.60 | 5.3 |
| 60 | 0.38 | yoloworld@edge_a6000 **(chosen)** | 0.78 | 0.27 | 5.3 |
| 60 | 0.38 | yolo11x@edge_a6000 | 0.73 | 0.35 | 5.0 |
| 60 | 0.38 | yolo11m@device_orin | 0.60 | 0.34 | 4.0 (extrapolated) |
| 60 | 0.38 | gdino_tiny@edge_a6000 | 0.21 | 0.60 | 5.3 |
| 70 | 0.79 | yoloworld@edge_a6000 **(chosen)** | 0.99 | 0.27 | 5.3 |
| 70 | 0.79 | yolo11x@edge_a6000 | 0.99 | 0.35 | 5.0 |
| 70 | 0.79 | yolo11m@device_orin | 0.99 | 0.34 | 4.0 (extrapolated) |
| 70 | 0.79 | gdino_tiny@edge_a6000 | 0.95 | 0.60 | 5.3 |
| 90 | 1.62 | yolo11m@device_orin | 1.00 | 0.34 | 4.0 (extrapolated) |
| 90 | 1.62 | yolo11x@edge_a6000 | 1.00 | 0.35 | 5.0 |
| 90 | 1.62 | yoloworld@edge_a6000 **(chosen)** | 1.00 | 0.27 | 5.3 |
| 90 | 1.62 | gdino_tiny@edge_a6000 | 1.00 | 0.60 | 5.3 |

## Coverage and gaps

- Measured at 40 and 60 mph with real placements: yolo11x@edge_a6000 (wifi, 5g, none; also 20 mph), yoloworld@edge_a6000 and gdino_tiny@edge_a6000 (wifi, 5g, none at 40 and 60 mph), yolo11m@device_orin (40 mph: none, wifi, 5g; 60 mph: none only), yoloworld@device_orin and gdino_tiny@device_orin (40 mph, none, no 60).
- Missing: yolo11m@edge_a6000 (never run with the real server and no padding), anything at 24 m/s itself (interpolated), yolo11m@device_orin at 60 mph for wifi/5g, all `dynamic` conditions (the arbiter's observed network name is the nearest profile), the cloud placement with the public_cloud trace, car-only (person cells exist but SD's obstacle is a car).
- Orin cells carry the network label of the emulated uplink in the runs; the Orin path itself has no network, so arbiter_emp falls back across networks for it.
- n per cell is 4 to 10: the table is coarse; the shrinkage and the minimum-n rule are there for that reason. The 5-rep SB cells at 60 mph on 5g/wifi have a lag sd of about 0.1 s.
- Leakage: the table uses no SD episode. The hit-rate check (sd_hitrate.md) uses SD sweep frames but only to test a hypothesis, not to build the table.
