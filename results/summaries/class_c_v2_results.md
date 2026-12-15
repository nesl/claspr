# Class C v2 results (headway gap controller, profile leader, JPEG transport)

27 runs finished (27 with data). Mean +- sd over reps (n = reps column). Controller `pid`/`mpc` use the constant-time-headway law (desired gap = 15 m + 1.5 s * v_ego, perceived bumper gap from depth). `ch3_parity_*` = vendored Ch3 path, zlib frames, parity reference only.


## pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 6.16 +- 0.14 | 6.36 +- 0.16 | 3.45 +- 0.85 | 3.31 +- 0.68 | 5.59 +- 0.43 | 5.31 +- 0.19 | 25.55 +- 0.12 | 0 |
| cc | none | 3 | 4.00 +- 0.04 | 3.52 +- 0.09 | 2.88 +- 0.21 | 1.80 +- 0.11 | 3.40 +- 0.04 | 0.62 +- 0.39 | 25.84 +- 0.10 | 0 |
| cc | wifi | 3 | 5.12 +- 0.04 | 5.05 +- 0.05 | 3.20 +- 0.09 | 2.02 +- 0.54 | 5.14 +- 0.35 | 4.35 +- 0.05 | 25.78 +- 0.22 | 0 |
| cc | 5g | 2 | 6.48 +- 0.11 | 6.34 +- 0.06 | 4.52 +- 0.24 | 2.99 +- 0.18 | 6.21 +- 0.58 | 5.18 +- 0.01 | 26.18 +- 0.32 | 0 |
| dc | none | 3 | 6.07 +- 0.14 | 6.23 +- 0.22 | 3.42 +- 0.28 | 2.73 +- 0.11 | 6.08 +- 0.65 | 5.25 +- 0.06 | 25.88 +- 0.45 | 0 |
| dc | wifi | 3 | 5.90 +- 0.83 | 5.97 +- 1.04 | 3.40 +- 0.34 | 3.13 +- 0.63 | 5.30 +- 0.76 | 4.58 +- 1.48 | 25.98 +- 0.51 | 0 |
| dc | 5g | 2 | 6.47 +- 0.28 | 6.60 +- 0.51 | 3.87 +- 0.03 | 3.76 +- 0.49 | 4.54 +- 1.67 | 5.96 +- 0.25 | 24.05 +- 0.61 | 0 |
| cd | none | 3 | 4.44 +- 0.28 | 4.17 +- 0.41 | 3.18 +- 0.45 | 2.25 +- 0.65 | 3.56 +- 0.48 | 2.27 +- 1.35 | 25.57 +- 0.10 | 0 |
| cd | wifi | 3 | 5.11 +- 0.17 | 5.09 +- 0.22 | 2.85 +- 0.07 | 1.67 +- 0.60 | 5.03 +- 0.41 | 4.58 +- 0.23 | 25.51 +- 0.65 | 0 |
| cd | 5g | 2 | 5.82 +- 0.25 | 5.71 +- 0.34 | 3.14 +- 0.01 | 2.10 +- 0.19 | 5.43 +- 0.69 | 5.08 +- 0.19 | 25.43 +- 0.25 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 12.67 +- 0.33 | 44.8 +- 0.8 | 12.49 / 43.4 | 28.28 +- 0.12 | 261.4 +- 13.0 | 19.17 | 2.89 +- 0.32 | 13.85 +- 0.33 |
| cc | none | 8.88 +- 0.38 | 34.4 +- 5.0 | 8.71 / 33.1 | 21.69 +- 0.46 | 225.1 +- 28.8 | 13.25 | 1.69 +- 0.12 | 12.07 +- 0.28 |
| cc | wifi | 12.72 +- 0.99 | 45.1 +- 0.6 | 12.47 / 43.0 | 26.21 +- 2.55 | 269.4 +- 19.1 | 19.03 | 2.43 +- 0.05 | 12.94 +- 0.69 |
| cc | 5g | 12.40 +- 0.05 | 44.8 +- 0.1 | 12.20 / 43.9 | 28.59 +- 0.62 | 230.0 +- 27.0 | 19.23 | 2.82 +- 0.29 | 13.99 +- 0.35 |
| dc | none | 12.81 +- 0.21 | 44.1 +- 0.2 | 12.62 / 42.5 | 27.56 +- 0.16 | 252.1 +- 21.8 | 19.22 | 2.66 +- 0.05 | 14.14 +- 0.17 |
| dc | wifi | 11.90 +- 0.78 | 45.6 +- 1.4 | 11.72 / 43.7 | 26.79 +- 2.44 | 248.8 +- 36.4 | 18.11 | 2.77 +- 0.35 | 13.65 +- 0.73 |
| dc | 5g | 12.12 +- 0.13 | 42.6 +- 0.2 | 11.94 / 41.2 | 28.66 +- 0.22 | 217.4 +- 14.1 | 19.03 | 2.64 +- 0.05 | 14.02 +- 0.01 |
| cd | none | 10.15 +- 2.51 | 35.6 +- 8.8 | 9.94 / 34.7 | 23.71 +- 6.86 | 219.7 +- 56.8 | 15.57 | 1.95 +- 0.49 | 13.23 +- 0.85 |
| cd | wifi | 11.86 +- 1.28 | 44.6 +- 0.5 | 11.64 / 42.8 | 25.86 +- 2.83 | 274.7 +- 11.0 | 17.96 | 2.22 +- 0.29 | 13.42 +- 0.14 |
| cd | 5g | 12.09 +- 0.76 | 45.0 +- 0.1 | 11.87 / 44.5 | 26.43 +- 1.70 | 239.4 +- 22.0 | 18.52 | 2.54 +- 0.07 | 13.52 +- 0.05 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc | encode | uplink(local) | net up | decode | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 112 / 153 | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 110 / 136 | 0 / 0 | 0 / 0 | 0 / 0 | 53 / 88 | 281 / 371 |
| cc | none | 69 / 103 | 14 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 56 / 74 | 0 / 0 | 0 / 0 | 0 / 0 | 32 / 70 | 180 / 262 |
| cc | wifi | 93 / 137 | 14 / 20 | 0 / 0 | 11 / 14 | 6 / 8 | 53 / 70 | 0 / 0 | 10 / 12 | 0 / 0 | 50 / 87 | 258 / 284 |
| cc | 5g | 113 / 150 | 14 / 18 | 0 / 0 | 14 / 23 | 6 / 8 | 51 / 68 | 0 / 0 | 15 / 34 | 0 / 0 | 47 / 84 | 267 / 360 |
| dc | none | 111 / 155 | 14 / 19 | 0 / 0 | 0 / 0 | 6 / 9 | 106 / 123 | 0 / 0 | 0 / 0 | 0 / 0 | 52 / 89 | 279 / 366 |
| dc | wifi | 138 / 187 | 13 / 19 | 0 / 0 | 10 / 13 | 6 / 8 | 107 / 123 | 0 / 0 | 10 / 12 | 0 / 0 | 50 / 99 | 349 / 404 |
| dc | 5g | 114 / 155 | 13 / 17 | 0 / 0 | 13 / 22 | 6 / 8 | 105 / 120 | 0 / 0 | 15 / 46 | 0 / 0 | 44 / 85 | 348 / 377 |
| cd | none | 70 / 107 | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 8 | 58 / 91 | 0 / 0 | 0 / 0 | 0 / 0 | 30 / 75 | 175 / 261 |
| cd | wifi | 104 / 144 | 14 / 21 | 0 / 0 | 11 / 14 | 6 / 8 | 55 / 73 | 0 / 0 | 10 / 12 | 0 / 0 | 49 / 84 | 258 / 303 |
| cd | 5g | 113 / 151 | 13 / 19 | 0 / 0 | 14 / 24 | 6 / 8 | 52 / 69 | 0 / 0 | 15 / 34 | 0 / 0 | 46 / 87 | 268 / 356 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.11 +- 0.07 | 0.19 +- 0.18 | 7.0 | 250 |
| cc | none | 0.02 +- 0.03 | 0.14 +- 0.09 | 9.9 | 250 |
| cc | wifi | -0.07 +- 0.03 | 0.09 +- 0.05 | 9.5 | 251 |
| cc | 5g | -0.02 +- 0.13 | 0.21 +- 0.02 | 8.2 | 250 |
| dc | none | -0.02 +- 0.04 | 0.09 +- 0.02 | 7.4 | 251 |
| dc | wifi | -0.07 +- 0.05 | 0.25 +- 0.18 | 7.4 | 251 |
| dc | 5g | -0.07 +- 0.02 | 0.09 +- 0.01 | 5.8 | 251 |
| cd | none | -0.01 +- 0.02 | 0.10 +- 0.04 | 9.7 | 250 |
| cd | wifi | -0.01 +- 0.03 | 0.10 +- 0.04 | 9.2 | 251 |
| cd | 5g | -0.02 +- 0.01 | 0.11 +- 0.01 | 8.2 | 251 |

Figures: `class_c_v2_figs/` (timeseries_pid/mpc.png: gap error, speed, jerk for rep 0 network none; gap_rms_*.png).


## What looks wrong

<!--ANOMALIES-->
