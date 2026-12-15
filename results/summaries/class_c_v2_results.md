# Class C v2 results (headway gap controller, profile leader, JPEG transport)

52 runs finished (52 with data). Mean +- sd over reps (n = reps column). Controller `pid`/`mpc` use the constant-time-headway law (desired gap = 15 m + 1.5 s * v_ego, perceived bumper gap from depth). `ch3_parity_*` = vendored Ch3 path, zlib frames, parity reference only.


## v3: real Orin detector tier (YOLO11m TRT), fixed camera path - pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 1 | 53.58 +- - | 62.24 +- - | 3.04 +- - | 2.63 +- - | 49.76 +- - | 5.40 +- - | 23.40 +- - | 0 |
| dc | none | 1 | 4.67 +- - | 4.43 +- - | 3.46 +- - | 2.08 +- - | 3.34 +- - | 0.92 +- - | 25.80 +- - | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 5.47 +- - | 76.3 +- - | 5.37 / 74.4 | 16.66 +- - | 1071.3 +- - | 9.08 | 3.13 +- - | 12.40 +- - |
| dc | none | 9.26 +- - | 35.5 +- - | 9.09 / 32.3 | 24.19 +- - | 140.0 +- - | 14.14 | 2.33 +- - | 12.12 +- - |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 34 / 54 | 29 / 38 | 4 / 6 | 12 / 16 | 0 / 0 | 0 / 0 | 7 / 8 | 19 / 20 | 0 / 0 | 14 / 15 | 1 / 49 | 0 / 0 | 0 / 0 | 0 / 0 | 61 / 69 | 133 / 191 |
| dc | none | 39 / 56 | 32 / 40 | 5 / 7 | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 19 / 21 | 0 / 0 | 15 / 16 | 35 / 52 | 0 / 0 | 0 / 0 | 0 / 0 | 31 / 74 | 139 / 233 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | 4.57 +- - | 4.99 +- - | 9.9 | 289 |
| dc | none | -0.33 +- - | 0.50 +- - | 10.0 | 257 |

## v2_prefix: padded Orin emulation (emulated=true), camera-wait artefact in cap->enc, cc/cd network trace start index not seeded - pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 6.16 +- 0.14 | 6.36 +- 0.16 | 3.45 +- 0.85 | 3.31 +- 0.68 | 5.59 +- 0.43 | 5.31 +- 0.19 | 25.55 +- 0.12 | 0 |
| cc | none | 3 | 4.00 +- 0.04 | 3.52 +- 0.09 | 2.88 +- 0.21 | 1.80 +- 0.11 | 3.40 +- 0.04 | 0.62 +- 0.39 | 25.84 +- 0.10 | 0 |
| cc | wifi | 3 | 5.12 +- 0.04 | 5.05 +- 0.05 | 3.20 +- 0.09 | 2.02 +- 0.54 | 5.14 +- 0.35 | 4.35 +- 0.05 | 25.78 +- 0.22 | 0 |
| cc | 5g | 3 | 6.37 +- 0.18 | 6.30 +- 0.07 | 4.13 +- 0.58 | 2.79 +- 0.33 | 5.89 +- 0.66 | 4.96 +- 0.31 | 25.99 +- 0.37 | 0 |
| dc | none | 3 | 6.07 +- 0.14 | 6.23 +- 0.22 | 3.42 +- 0.28 | 2.73 +- 0.11 | 6.08 +- 0.65 | 5.25 +- 0.06 | 25.88 +- 0.45 | 0 |
| dc | wifi | 3 | 5.90 +- 0.83 | 5.97 +- 1.04 | 3.40 +- 0.34 | 3.13 +- 0.63 | 5.30 +- 0.76 | 4.58 +- 1.48 | 25.98 +- 0.51 | 0 |
| dc | 5g | 3 | 7.58 +- 1.59 | 8.01 +- 2.04 | 3.77 +- 0.13 | 3.75 +- 0.40 | 4.91 +- 1.46 | 5.84 +- 0.27 | 23.22 +- 1.27 | 0 |
| cd | none | 3 | 4.44 +- 0.28 | 4.17 +- 0.41 | 3.18 +- 0.45 | 2.25 +- 0.65 | 3.56 +- 0.48 | 2.27 +- 1.35 | 25.57 +- 0.10 | 0 |
| cd | wifi | 3 | 5.11 +- 0.17 | 5.09 +- 0.22 | 2.85 +- 0.07 | 1.67 +- 0.60 | 5.03 +- 0.41 | 4.58 +- 0.23 | 25.51 +- 0.65 | 0 |
| cd | 5g | 3 | 5.79 +- 0.21 | 5.70 +- 0.27 | 3.28 +- 0.20 | 2.16 +- 0.17 | 5.50 +- 0.57 | 4.95 +- 0.23 | 25.62 +- 0.35 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 12.67 +- 0.33 | 44.8 +- 0.8 | 12.49 / 43.4 | 28.28 +- 0.12 | 261.4 +- 13.0 | 19.17 | 2.89 +- 0.32 | 13.85 +- 0.33 |
| cc | none | 8.88 +- 0.38 | 34.4 +- 5.0 | 8.71 / 33.1 | 21.69 +- 0.46 | 225.1 +- 28.8 | 13.25 | 1.69 +- 0.12 | 12.07 +- 0.28 |
| cc | wifi | 12.72 +- 0.99 | 45.1 +- 0.6 | 12.47 / 43.0 | 26.21 +- 2.55 | 269.4 +- 19.1 | 19.03 | 2.43 +- 0.05 | 12.94 +- 0.69 |
| cc | 5g | 12.65 +- 0.35 | 45.1 +- 0.4 | 12.43 / 44.2 | 28.61 +- 0.51 | 237.3 +- 24.3 | 19.39 | 2.83 +- 0.24 | 14.14 +- 0.36 |
| dc | none | 12.81 +- 0.21 | 44.1 +- 0.2 | 12.62 / 42.5 | 27.56 +- 0.16 | 252.1 +- 21.8 | 19.22 | 2.66 +- 0.05 | 14.14 +- 0.17 |
| dc | wifi | 11.90 +- 0.78 | 45.6 +- 1.4 | 11.72 / 43.7 | 26.79 +- 2.44 | 248.8 +- 36.4 | 18.11 | 2.77 +- 0.35 | 13.65 +- 0.73 |
| dc | 5g | 12.36 +- 0.36 | 48.9 +- 9.0 | 12.09 / 44.2 | 31.17 +- 3.55 | 523.3 +- 432.7 | 19.99 | 2.65 +- 0.05 | 13.99 +- 0.05 |
| cd | none | 10.15 +- 2.51 | 35.6 +- 8.8 | 9.94 / 34.7 | 23.71 +- 6.86 | 219.7 +- 56.8 | 15.57 | 1.95 +- 0.49 | 13.23 +- 0.85 |
| cd | wifi | 11.86 +- 1.28 | 44.6 +- 0.5 | 11.64 / 42.8 | 25.86 +- 2.83 | 274.7 +- 11.0 | 17.96 | 2.22 +- 0.29 | 13.42 +- 0.14 |
| cd | 5g | 12.47 +- 0.82 | 45.2 +- 0.3 | 12.24 / 44.4 | 27.32 +- 1.88 | 253.2 +- 26.5 | 19.08 | 2.59 +- 0.09 | 13.76 +- 0.35 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 112 / 153 | - / - | - / - | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 110 / 136 | 0 / 0 | 0 / 0 | 0 / 0 | 53 / 88 | 281 / 371 |
| cc | none | 69 / 103 | - / - | - / - | 14 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 56 / 74 | 0 / 0 | 0 / 0 | 0 / 0 | 32 / 70 | 180 / 262 |
| cc | wifi | 93 / 137 | - / - | - / - | 14 / 20 | 0 / 0 | 11 / 14 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 53 / 70 | 0 / 0 | 10 / 12 | 0 / 0 | 50 / 87 | 258 / 284 |
| cc | 5g | 109 / 146 | - / - | - / - | 13 / 18 | 0 / 0 | 14 / 24 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 51 / 65 | 0 / 0 | 15 / 34 | 0 / 0 | 47 / 85 | 262 / 354 |
| dc | none | 111 / 155 | - / - | - / - | 14 / 19 | 0 / 0 | 0 / 0 | 6 / 9 | 0 / 0 | 0 / 0 | - / - | 106 / 123 | 0 / 0 | 0 / 0 | 0 / 0 | 52 / 89 | 279 / 366 |
| dc | wifi | 138 / 187 | - / - | - / - | 13 / 19 | 0 / 0 | 10 / 13 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 107 / 123 | 0 / 0 | 10 / 12 | 0 / 0 | 50 / 99 | 349 / 404 |
| dc | 5g | 112 / 154 | - / - | - / - | 13 / 18 | 0 / 0 | 14 / 24 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 106 / 123 | 0 / 0 | 16 / 45 | 0 / 0 | 45 / 84 | 349 / 380 |
| cd | none | 70 / 107 | - / - | - / - | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 8 | 0 / 0 | 0 / 0 | - / - | 58 / 91 | 0 / 0 | 0 / 0 | 0 / 0 | 30 / 75 | 175 / 261 |
| cd | wifi | 104 / 144 | - / - | - / - | 14 / 21 | 0 / 0 | 11 / 14 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 55 / 73 | 0 / 0 | 10 / 12 | 0 / 0 | 49 / 84 | 258 / 303 |
| cd | 5g | 113 / 148 | - / - | - / - | 14 / 19 | 0 / 0 | 14 / 23 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 53 / 68 | 0 / 0 | 15 / 34 | 0 / 0 | 45 / 87 | 266 / 356 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.11 +- 0.07 | 0.19 +- 0.18 | 7.0 | 250 |
| cc | none | 0.02 +- 0.03 | 0.14 +- 0.09 | 9.9 | 250 |
| cc | wifi | -0.07 +- 0.03 | 0.09 +- 0.05 | 9.5 | 251 |
| cc | 5g | -0.01 +- 0.11 | 0.19 +- 0.03 | 8.3 | 250 |
| dc | none | -0.02 +- 0.04 | 0.09 +- 0.02 | 7.4 | 251 |
| dc | wifi | -0.07 +- 0.05 | 0.25 +- 0.18 | 7.4 | 251 |
| dc | 5g | 0.14 +- 0.29 | 0.29 +- 0.29 | 5.7 | 252 |
| cd | none | -0.01 +- 0.02 | 0.10 +- 0.04 | 9.7 | 250 |
| cd | wifi | -0.01 +- 0.03 | 0.10 +- 0.04 | 9.2 | 251 |
| cd | 5g | -0.01 +- 0.02 | 0.11 +- 0.01 | 8.2 | 250 |

## v2_prefix: padded Orin emulation (emulated=true), camera-wait artefact in cap->enc, cc/cd network trace start index not seeded - pid21

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 11.24 +- 0.78 | 11.97 +- 1.00 | 5.35 +- 0.46 | 4.45 +- 0.61 | 10.57 +- 0.76 | 6.65 +- 0.13 | 25.80 +- 2.34 | 0 |
| cc | none | 3 | 4.86 +- 1.04 | 3.75 +- 1.87 | 2.22 +- 0.40 | 0.90 +- 0.59 | 3.85 +- 2.69 | 2.75 +- 2.03 | 24.00 +- 0.64 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 8.99 +- 0.52 | 41.1 +- 6.5 | 8.82 / 38.0 | 23.55 +- 2.50 | 480.8 +- 311.1 | 15.73 | 1.41 +- 0.02 | 13.91 +- 0.37 |
| cc | none | 5.60 +- 2.45 | 25.1 +- 10.1 | 5.50 / 24.6 | 12.66 +- 6.03 | 219.7 +- 54.8 | 8.90 | 0.67 +- 0.26 | 12.28 +- 0.19 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 101 / 145 | - / - | - / - | 13 / 17 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 105 / 120 | 0 / 0 | 0 / 0 | 0 / 0 | 54 / 90 | 265 / 360 |
| cc | none | 63 / 85 | - / - | - / - | 14 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 55 / 70 | 0 / 0 | 0 / 0 | 0 / 0 | 27 / 65 | 163 / 244 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | 0.17 +- 0.23 | 0.47 +- 0.20 | 7.7 | 255 |
| cc | none | 0.01 +- 0.03 | 0.08 +- 0.03 | 9.9 | 250 |

## v2_prefix: padded Orin emulation (emulated=true), camera-wait artefact in cap->enc, cc/cd network trace start index not seeded - mpc

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 2 | 5.51 +- 0.01 | 5.39 +- 0.15 | 3.15 +- 0.61 | 3.19 +- 0.30 | 3.96 +- 0.16 | 5.31 +- 0.24 | 24.14 +- 0.11 | 0 |
| cc | none | 2 | 4.28 +- 0.10 | 4.01 +- 0.16 | 2.42 +- 0.14 | 1.85 +- 0.25 | 4.52 +- 0.72 | 3.54 +- 0.10 | 25.18 +- 0.21 | 0 |
| cc | wifi | 1 | 5.28 +- - | 5.24 +- - | 3.80 +- - | 2.41 +- - | 5.08 +- - | 5.07 +- - | 25.26 +- - | 0 |
| cc | 5g | 1 | 5.81 +- - | 5.61 +- - | 3.35 +- - | 2.75 +- - | 5.26 +- - | 4.88 +- - | 25.50 +- - | 0 |
| dc | none | 2 | 6.18 +- 0.03 | 6.46 +- 0.05 | 2.87 +- 0.08 | 2.68 +- 0.04 | 6.68 +- 0.08 | 5.21 +- 0.49 | 25.32 +- 0.69 | 0 |
| dc | wifi | 1 | 5.71 +- - | 5.75 +- - | 2.59 +- - | 2.96 +- - | 4.71 +- - | 5.43 +- - | 24.04 +- - | 0 |
| dc | 5g | 1 | 6.47 +- - | 6.73 +- - | 4.04 +- - | 4.29 +- - | 4.04 +- - | 5.53 +- - | 24.33 +- - | 0 |
| cd | none | 2 | 5.57 +- 0.57 | 5.73 +- 0.75 | 3.92 +- 1.34 | 3.65 +- 1.25 | 4.72 +- 0.05 | 4.32 +- 0.16 | 25.27 +- 0.22 | 0 |
| cd | wifi | 1 | 5.70 +- - | 5.84 +- - | 3.58 +- - | 4.43 +- - | 5.62 +- - | 5.27 +- - | 23.89 +- - | 0 |
| cd | 5g | 1 | 5.85 +- - | 5.75 +- - | 2.80 +- - | 2.79 +- - | 4.32 +- - | 5.04 +- - | 24.84 +- - | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 13.29 +- 0.10 | 45.4 +- 0.3 | 13.07 / 43.5 | 28.49 +- 1.53 | 254.3 +- 34.8 | 20.10 | 2.85 +- 0.04 | 14.17 +- 0.22 |
| cc | none | 12.22 +- 0.73 | 41.9 +- 0.4 | 11.99 / 40.8 | 26.84 +- 1.03 | 247.6 +- 17.9 | 18.41 | 2.09 +- 0.18 | 12.29 +- 0.56 |
| cc | wifi | 12.85 +- - | 44.8 +- - | 12.59 / 44.0 | 28.49 +- - | 224.4 +- - | 19.38 | 2.98 +- - | 13.03 +- - |
| cc | 5g | 12.78 +- - | 45.3 +- - | 12.60 / 43.8 | 27.84 +- - | 225.1 +- - | 19.34 | 2.79 +- - | 14.26 +- - |
| dc | none | 12.95 +- 0.00 | 45.7 +- 0.4 | 12.72 / 44.3 | 28.11 +- 0.24 | 234.8 +- 11.4 | 19.23 | 2.63 +- 0.03 | 13.81 +- 0.06 |
| dc | wifi | 12.81 +- - | 45.3 +- - | 12.64 / 43.2 | 29.56 +- - | 227.9 +- - | 19.72 | 2.67 +- - | 14.16 +- - |
| dc | 5g | 12.34 +- - | 43.8 +- - | 12.19 / 42.3 | 29.01 +- - | 265.9 +- - | 19.77 | 3.46 +- - | 14.34 +- - |
| cd | none | 12.73 +- 0.41 | 44.0 +- 0.3 | 12.49 / 42.7 | 28.17 +- 0.63 | 268.0 +- 4.7 | 19.62 | 2.70 +- 0.10 | 13.41 +- 0.02 |
| cd | wifi | 11.69 +- - | 42.6 +- - | 11.52 / 41.7 | 26.87 +- - | 229.8 +- - | 18.03 | 2.68 +- - | 14.56 +- - |
| cd | 5g | 12.16 +- - | 41.4 +- - | 12.00 / 39.4 | 27.14 +- - | 187.8 +- - | 18.26 | 2.31 +- - | 13.88 +- - |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 105 / 152 | - / - | - / - | 13 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 106 / 121 | 5 / 16 | 0 / 0 | 0 / 0 | 52 / 90 | 273 / 365 |
| cc | none | 63 / 91 | - / - | - / - | 14 / 19 | 0 / 0 | 0 / 0 | 6 / 9 | 0 / 0 | 0 / 0 | - / - | 55 / 69 | 4 / 15 | 0 / 0 | 0 / 0 | 32 / 81 | 197 / 258 |
| cc | wifi | 103 / 148 | - / - | - / - | 13 / 19 | 0 / 0 | 11 / 14 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 55 / 68 | 5 / 14 | 10 / 12 | 0 / 0 | 51 / 89 | 261 / 342 |
| cc | 5g | 104 / 137 | - / - | - / - | 13 / 18 | 0 / 0 | 14 / 25 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 49 / 57 | 4 / 7 | 15 / 34 | 0 / 0 | 47 / 83 | 253 / 347 |
| dc | none | 104 / 145 | - / - | - / - | 13 / 17 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 106 / 121 | 3 / 6 | 0 / 0 | 0 / 0 | 53 / 94 | 266 / 363 |
| dc | wifi | 106 / 146 | - / - | - / - | 13 / 17 | 0 / 0 | 10 / 12 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 107 / 122 | 3 / 7 | 10 / 12 | 0 / 0 | 51 / 92 | 343 / 365 |
| dc | 5g | 100 / 138 | - / - | - / - | 12 / 18 | 0 / 0 | 13 / 22 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 105 / 114 | 4 / 7 | 16 / 55 | 0 / 0 | 49 / 83 | 342 / 359 |
| cd | none | 94 / 140 | - / - | - / - | 13 / 17 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 57 / 70 | 24 / 54 | 0 / 0 | 0 / 0 | 50 / 90 | 259 / 322 |
| cd | wifi | 104 / 157 | - / - | - / - | 13 / 19 | 0 / 0 | 12 / 15 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 56 / 70 | 23 / 53 | 10 / 12 | 0 / 0 | 46 / 95 | 268 / 370 |
| cd | 5g | 96 / 137 | - / - | - / - | 13 / 17 | 0 / 0 | 14 / 22 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 52 / 63 | 12 / 39 | 15 / 32 | 0 / 0 | 57 / 93 | 255 / 355 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | 0.08 +- 0.01 | 0.12 +- 0.02 | 7.2 | 252 |
| cc | none | -0.01 +- 0.02 | 0.06 +- 0.01 | 9.9 | 250 |
| cc | wifi | 0.22 +- - | 0.64 +- - | 9.0 | 255 |
| cc | 5g | -0.00 +- - | 0.22 +- - | 8.3 | 254 |
| dc | none | 0.09 +- 0.11 | 0.17 +- 0.13 | 7.3 | 251 |
| dc | wifi | 0.03 +- - | 0.08 +- - | 6.3 | 251 |
| dc | 5g | 0.03 +- - | 0.95 +- - | 5.7 | 251 |
| cd | none | -0.02 +- 0.00 | 0.17 +- 0.05 | 9.0 | 251 |
| cd | wifi | -0.03 +- - | 0.11 +- - | 6.7 | 253 |
| cd | 5g | -0.02 +- - | 0.05 +- - | 7.5 | 252 |

Figures: `class_c_v2_figs/` (timeseries_pid/mpc.png: gap error, speed, jerk for rep 0 network none; gap_rms_*.png).


## What looks wrong

<!--ANOMALIES-->
