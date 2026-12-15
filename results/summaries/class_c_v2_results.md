# Class C v2 results (headway gap controller, profile leader, JPEG transport)

25 runs finished (25 with data). Mean +- sd over reps (n = reps column). Controller `pid`/`mpc` use the constant-time-headway law (desired gap = 15 m + 1.5 s * v_ego, perceived bumper gap from depth). `ch3_parity_*` = vendored Ch3 path, zlib frames, parity reference only.


## pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | settled mean | settled sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 6.16 +- 0.14 | 6.36 +- 0.16 | 3.95 +- 0.47 | 3.65 +- 0.43 | 25.55 +- 0.12 | 0 |
| cc | none | 3 | 4.00 +- 0.04 | 3.52 +- 0.09 | 1.88 +- 0.20 | 1.47 +- 0.25 | 25.84 +- 0.10 | 0 |
| cc | wifi | 3 | 5.12 +- 0.04 | 5.05 +- 0.05 | 2.74 +- 0.06 | 2.76 +- 0.37 | 25.78 +- 0.22 | 0 |
| cc | 5g | 2 | 6.48 +- 0.11 | 6.34 +- 0.06 | 3.50 +- 0.12 | 3.22 +- 0.10 | 26.18 +- 0.32 | 0 |
| dc | none | 3 | 6.07 +- 0.14 | 6.23 +- 0.22 | 4.04 +- 0.58 | 4.09 +- 0.20 | 25.88 +- 0.45 | 0 |
| dc | wifi | 2 | 5.44 +- 0.62 | 5.37 +- 0.75 | 3.04 +- 0.69 | 2.92 +- 1.02 | 25.81 +- 0.55 | 0 |
| dc | 5g | 2 | 6.47 +- 0.28 | 6.60 +- 0.51 | 3.64 +- 0.54 | 4.06 +- 0.83 | 24.05 +- 0.61 | 0 |
| cd | none | 3 | 4.44 +- 0.28 | 4.17 +- 0.41 | 2.17 +- 0.35 | 2.01 +- 0.79 | 25.57 +- 0.10 | 0 |
| cd | wifi | 2 | 4.99 +- 0.04 | 4.94 +- 0.02 | 2.76 +- 0.36 | 2.69 +- 0.50 | 25.19 +- 0.58 | 0 |
| cd | 5g | 2 | 5.82 +- 0.25 | 5.71 +- 0.34 | 3.73 +- 0.34 | 3.54 +- 0.10 | 25.43 +- 0.25 | 0 |

Settled = last quarter of the run.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

| place | net | mean abs jerk | max abs jerk | ctrl_rate_legacy (ma15 mean) | ego speed max |
|---|---|---|---|---|---|
| dd | none | 28.28 +- 0.12 | 261.4 +- 13.0 | 2.89 +- 0.32 | 13.85 +- 0.33 |
| cc | none | 21.69 +- 0.46 | 225.1 +- 28.8 | 1.69 +- 0.12 | 12.07 +- 0.28 |
| cc | wifi | 26.21 +- 2.55 | 269.4 +- 19.1 | 2.43 +- 0.05 | 12.94 +- 0.69 |
| cc | 5g | 28.59 +- 0.62 | 230.0 +- 27.0 | 2.82 +- 0.29 | 13.99 +- 0.35 |
| dc | none | 27.56 +- 0.16 | 252.1 +- 21.8 | 2.66 +- 0.05 | 14.14 +- 0.17 |
| dc | wifi | 25.64 +- 2.22 | 236.2 +- 38.8 | 2.53 +- 0.03 | 13.35 +- 0.72 |
| dc | 5g | 28.66 +- 0.22 | 217.4 +- 14.1 | 2.64 +- 0.05 | 14.02 +- 0.01 |
| cd | none | 23.71 +- 6.86 | 219.7 +- 56.8 | 1.95 +- 0.49 | 13.23 +- 0.85 |
| cd | wifi | 24.32 +- 2.21 | 275.1 +- 13.4 | 2.16 +- 0.34 | 13.32 +- 0.01 |
| cd | 5g | 26.43 +- 1.70 | 239.4 +- 22.0 | 2.54 +- 0.07 | 13.52 +- 0.05 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc | encode | uplink(local) | net up | decode | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 112 / 153 | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 110 / 136 | 0 / 0 | 0 / 0 | 0 / 0 | 53 / 88 | 281 / 371 |
| cc | none | 69 / 103 | 14 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 56 / 74 | 0 / 0 | 0 / 0 | 0 / 0 | 32 / 70 | 180 / 262 |
| cc | wifi | 93 / 137 | 14 / 20 | 0 / 0 | 11 / 14 | 6 / 8 | 53 / 70 | 0 / 0 | 10 / 12 | 0 / 0 | 50 / 87 | 258 / 284 |
| cc | 5g | 113 / 150 | 14 / 18 | 0 / 0 | 14 / 23 | 6 / 8 | 51 / 68 | 0 / 0 | 15 / 34 | 0 / 0 | 47 / 84 | 267 / 360 |
| dc | none | 111 / 155 | 14 / 19 | 0 / 0 | 0 / 0 | 6 / 9 | 106 / 123 | 0 / 0 | 0 / 0 | 0 / 0 | 52 / 89 | 279 / 366 |
| dc | wifi | 150 / 203 | 13 / 19 | 0 / 0 | 10 / 12 | 6 / 8 | 105 / 118 | 0 / 0 | 10 / 12 | 0 / 0 | 51 / 104 | 350 / 420 |
| dc | 5g | 114 / 155 | 13 / 17 | 0 / 0 | 13 / 22 | 6 / 8 | 105 / 120 | 0 / 0 | 15 / 46 | 0 / 0 | 44 / 85 | 348 / 377 |
| cd | none | 70 / 107 | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 8 | 58 / 91 | 0 / 0 | 0 / 0 | 0 / 0 | 30 / 75 | 175 / 261 |
| cd | wifi | 107 / 147 | 14 / 20 | 0 / 0 | 11 / 14 | 6 / 8 | 56 / 74 | 0 / 0 | 10 / 12 | 0 / 0 | 47 / 83 | 260 / 309 |
| cd | 5g | 113 / 151 | 13 / 19 | 0 / 0 | 14 / 24 | 6 / 8 | 52 / 69 | 0 / 0 | 15 / 34 | 0 / 0 | 46 / 87 | 268 / 356 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.11 +- 0.07 | 0.19 +- 0.18 | 7.0 | 250 |
| cc | none | 0.02 +- 0.03 | 0.14 +- 0.09 | 9.9 | 250 |
| cc | wifi | -0.07 +- 0.03 | 0.09 +- 0.05 | 9.5 | 251 |
| cc | 5g | -0.02 +- 0.13 | 0.21 +- 0.02 | 8.2 | 250 |
| dc | none | -0.02 +- 0.04 | 0.09 +- 0.02 | 7.4 | 251 |
| dc | wifi | -0.04 +- 0.02 | 0.13 +- 0.08 | 8.0 | 250 |
| dc | 5g | -0.07 +- 0.02 | 0.09 +- 0.01 | 5.8 | 251 |
| cd | none | -0.01 +- 0.02 | 0.10 +- 0.04 | 9.7 | 250 |
| cd | wifi | -0.03 +- 0.02 | 0.08 +- 0.03 | 9.2 | 251 |
| cd | 5g | -0.02 +- 0.01 | 0.11 +- 0.01 | 8.2 | 251 |

Figures: `class_c_v2_figs/` (timeseries_pid/mpc.png: gap error, speed, jerk for rep 0 network none; gap_rms_*.png).


## What looks wrong

PARTIAL (PID only, 25 runs at 11:35). 
- Jerk is 22-29 m/s^3 mean and 220-275 max in every cell: throttle/brake switching, unchanged by the softer PID. Not smooth.
- Gap error is positive everywhere (settled +1.9 to +4.0 m): the ego trails the desired gap. It grows with network delay (cc RMS 4.0 none, 5.1 wifi, 6.5 5g) and with device placement (dd/dc RMS ~6.1: slower server compute ~106-110 ms vs ~56 ms).
- ctrl_rate_legacy (separate, Ch3 definition) is not a jerk measure.
- Min bumper gap is ~24-26 m everywhere, no collisions: the scenario never stresses safety.
- dd frame rate is 7 Hz (padded Orin YOLO time), others ~10 Hz.
