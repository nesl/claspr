# Class C v2 results (headway gap controller, profile leader, JPEG transport)

161 runs finished (143 with data). Mean +- sd over reps (n = reps column). Controller `pid`/`mpc` use the constant-time-headway law (desired gap = 15 m + 1.5 s * v_ego, perceived bumper gap from depth). `ch3_parity_*` = vendored Ch3 path, zlib frames, parity reference only.


## Headline (p50 / p90 ms per stage; stage p90s do not add up to the total p90)

### v3, pid

| place | net | n | gap RMS (m) | gap err cruise / hold (m) | filt jerk mean / max | cap->enc | encode | uplink (net up + Orin net) | server (Orin RPC + compute) | control | downlink (net down) | total age p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 4.05 | 3.13 / 3.57 | 8.69 / 31 | 46 / 66 | 14 / 18 | 0 / 0 | 62 / 78 | 0 / 0 | 0 / 0 | 147 / 189 |
| dd | wifi | 3 | 5.38 | 2.87 / 5.59 | 12.86 / 44 | 74 / 115 | 14 / 18 | 21 / 24 | 60 / 76 | 0 / 0 | 0 / 0 | 244 / 261 |
| dd | 5g | 3 | 5.82 | 3.14 / 5.43 | 13.09 / 44 | 87 / 131 | 13 / 18 | 33 / 66 | 57 / 70 | 0 / 0 | 0 / 0 | 247 / 342 |
| cc | none | 3 | 3.98 | 2.94 / 3.56 | 8.07 / 28 | 54 / 84 | 14 / 19 | 0 / 0 | 63 / 82 | 0 / 0 | 0 / 0 | 155 / 249 |
| cc | wifi | 3 | 5.16 | 3.13 / 5.09 | 12.36 / 41 | 85 / 121 | 14 / 20 | 10 / 13 | 59 / 76 | 0 / 0 | 10 / 12 | 244 / 267 |
| cc | 5g | 3 | 6.01 | 3.00 / 6.05 | 13.14 / 47 | 93 / 131 | 13 / 18 | 14 / 23 | 57 / 71 | 0 / 0 | 16 / 41 | 247 / 342 |
| dc | none | 3 | 4.01 | 2.80 / 3.51 | 9.03 / 31 | 52 / 76 | 14 / 19 | 0 / 0 | 63 / 78 | 0 / 0 | 0 / 0 | 153 / 212 |
| dc | wifi | 3 | 5.80 | 3.34 / 5.40 | 13.19 / 46 | 96 / 136 | 13 / 18 | 31 / 36 | 60 / 74 | 0 / 0 | 10 / 12 | 249 / 346 |
| dc | 5g | 3 | 6.78 | 3.80 / 5.53 | 11.87 / 42 | 92 / 133 | 13 / 17 | 46 / 88 | 58 / 71 | 0 / 0 | 16 / 40 | 280 / 352 |
| cd | none | 3 | 4.50 | 2.96 / 4.64 | 10.16 / 36 | 55 / 90 | 14 / 19 | 0 / 0 | 64 / 79 | 0 / 0 | 0 / 0 | 158 / 228 |
| cd | wifi | 3 | 5.20 | 3.12 / 5.11 | 12.87 / 44 | 69 / 120 | 14 / 18 | 10 / 13 | 59 / 73 | 0 / 0 | 10 / 12 | 243 / 263 |
| cd | 5g | 3 | 6.18 | 4.47 / 5.94 | 12.89 / 46 | 96 / 134 | 14 / 19 | 14 / 23 | 58 / 74 | 0 / 0 | 16 / 41 | 251 / 346 |

### v3, mpc

| place | net | n | gap RMS (m) | gap err cruise / hold (m) | filt jerk mean / max | cap->enc | encode | uplink (net up + Orin net) | server (Orin RPC + compute) | control | downlink (net down) | total age p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 3.50 | 2.49 / 2.72 | 7.19 / 24 | 48 / 70 | 14 / 18 | 0 / 0 | 65 / 77 | 4 / 13 | 0 / 0 | 149 / 245 |
| dd | wifi | 3 | 5.18 | 2.58 / 4.80 | 13.43 / 45 | 72 / 110 | 13 / 17 | 21 / 24 | 59 / 69 | 4 / 8 | 0 / 0 | 241 / 255 |
| dd | 5g | 3 | 5.97 | 3.86 / 5.41 | 13.00 / 44 | 86 / 127 | 13 / 17 | 33 / 68 | 57 / 70 | 4 / 7 | 0 / 0 | 243 / 343 |
| cc | none | 3 | 3.97 | 3.28 / 3.00 | 8.05 / 32 | 50 / 74 | 14 / 18 | 0 / 0 | 59 / 73 | 4 / 12 | 0 / 0 | 151 / 221 |
| cc | wifi | 3 | 5.13 | 2.72 / 4.51 | 13.23 / 44 | 71 / 118 | 14 / 18 | 10 / 13 | 57 / 68 | 4 / 8 | 10 / 12 | 241 / 256 |
| cc | 5g | 3 | 5.67 | 2.97 / 5.81 | 13.25 / 45 | 89 / 130 | 13 / 17 | 14 / 23 | 55 / 66 | 4 / 7 | 16 / 41 | 244 / 338 |
| dc | none | 3 | 3.37 | 2.51 / 2.51 | 6.06 / 20 | 43 / 56 | 13 / 17 | 0 / 0 | 59 / 73 | 3 / 4 | 0 / 0 | 142 / 158 |
| dc | wifi | 3 | 5.58 | 2.79 / 5.19 | 13.03 / 44 | 93 / 131 | 13 / 18 | 31 / 37 | 60 / 72 | 3 / 5 | 10 / 12 | 244 / 344 |
| dc | 5g | 3 | 6.75 | 3.69 / 6.00 | 12.02 / 43 | 91 / 128 | 13 / 17 | 46 / 86 | 59 / 70 | 3 / 5 | 16 / 40 | 330 / 350 |
| cd | none | 3 | 5.03 | 2.92 / 4.31 | 13.23 / 44 | 73 / 121 | 14 / 18 | 0 / 0 | 64 / 75 | 20 / 46 | 0 / 0 | 243 / 281 |
| cd | wifi | 3 | 5.69 | 3.39 / 5.44 | 13.36 / 47 | 92 / 132 | 13 / 17 | 10 / 13 | 61 / 73 | 19 / 45 | 10 / 12 | 250 / 347 |
| cd | 5g | 3 | 5.93 | 2.48 / 6.48 | 12.78 / 44 | 94 / 131 | 13 / 17 | 14 / 23 | 59 / 72 | 12 / 40 | 16 / 43 | 247 / 349 |

### v3, pid21

| place | net | n | gap RMS (m) | gap err cruise / hold (m) | filt jerk mean / max | cap->enc | encode | uplink (net up + Orin net) | server (Orin RPC + compute) | control | downlink (net down) | total age p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 4.19 | 1.89 / 2.22 | 3.85 / 21 | 43 / 56 | 14 / 17 | 0 / 0 | 57 / 70 | 0 / 0 | 0 / 0 | 142 / 158 |
| cc | none | 3 | 6.16 | 3.18 / 6.26 | 8.42 / 35 | 46 / 68 | 14 / 18 | 0 / 0 | 58 / 71 | 0 / 0 | 0 / 0 | 146 / 185 |

### v3g1, pid

| place | net | n | gap RMS (m) | gap err cruise / hold (m) | filt jerk mean / max | cap->enc | encode | uplink (net up + Orin net) | server (Orin RPC + compute) | control | downlink (net down) | total age p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 1 | 3.86 | 2.96 / 3.37 | 8.19 / 25 | 43 / 66 | 15 / 20 | 0 / 0 | 66 / 85 | 0 / 0 | 0 / 0 | 143 / 239 |
| cc | none | 2 | 4.47 | 3.08 / 3.69 | 9.84 / 33 | 34 / 66 | 15 / 20 | 0 / 0 | 67 / 88 | 0 / 0 | 0 / 0 | 175 / 233 |
| cc | wifi | 2 | 5.58 | 2.99 / 5.81 | 13.42 / 44 | 82 / 114 | 15 / 22 | 10 / 12 | 68 / 86 | 0 / 0 | 10 / 12 | 229 / 283 |
| cc | 5g | 2 | 6.08 | 2.86 / 5.48 | 13.01 / 46 | 80 / 114 | 15 / 22 | 13 / 22 | 68 / 87 | 0 / 0 | 15 / 41 | 233 / 329 |
| cd | none | 2 | 4.72 | 2.95 / 4.95 | 12.31 / 44 | 38 / 78 | 15 / 20 | 0 / 0 | 69 / 89 | 0 / 0 | 0 / 0 | 177 / 237 |
| cd | wifi | 2 | 5.54 | 2.93 / 5.60 | 13.00 / 44 | 79 / 114 | 15 / 22 | 10 / 12 | 67 / 86 | 0 / 0 | 10 / 12 | 229 / 283 |
| cd | 5g | 2 | 5.72 | 3.23 / 5.90 | 13.20 / 47 | 82 / 117 | 14 / 20 | 13 / 22 | 64 / 81 | 0 / 0 | 15 / 41 | 230 / 328 |


## v3: real Orin detector tier (YOLO11m TRT), fixed camera path - pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 4.05 +- 0.39 | 3.49 +- 0.46 | 3.13 +- 0.52 | 1.84 +- 0.33 | 3.57 +- 0.50 | 1.26 +- 1.47 | 25.54 +- 0.12 | 0 |
| dd | wifi | 3 | 5.38 +- 0.30 | 5.45 +- 0.38 | 2.87 +- 0.32 | 2.36 +- 0.13 | 5.59 +- 0.29 | 4.32 +- 0.14 | 26.14 +- 0.34 | 0 |
| dd | 5g | 3 | 5.82 +- 0.40 | 5.99 +- 0.47 | 3.14 +- 0.18 | 2.69 +- 0.05 | 5.43 +- 1.50 | 5.13 +- 0.52 | 25.55 +- 1.32 | 0 |
| cc | none | 3 | 3.98 +- 0.33 | 3.44 +- 0.55 | 2.94 +- 0.09 | 1.72 +- 0.11 | 3.56 +- 0.72 | 1.49 +- 1.76 | 25.32 +- 0.16 | 0 |
| cc | wifi | 3 | 5.16 +- 0.54 | 5.13 +- 0.75 | 3.13 +- 0.22 | 2.22 +- 0.12 | 5.09 +- 0.99 | 3.27 +- 1.55 | 26.06 +- 0.21 | 0 |
| cc | 5g | 3 | 6.01 +- 0.78 | 6.23 +- 1.01 | 3.00 +- 0.03 | 2.72 +- 0.17 | 6.05 +- 0.88 | 4.57 +- 0.60 | 26.51 +- 0.91 | 0 |
| dc | none | 3 | 4.01 +- 0.33 | 3.54 +- 0.47 | 2.80 +- 0.16 | 1.71 +- 0.16 | 3.51 +- 0.47 | 1.39 +- 1.63 | 25.60 +- 0.10 | 0 |
| dc | wifi | 3 | 5.80 +- 0.03 | 5.93 +- 0.04 | 3.34 +- 0.12 | 2.73 +- 0.24 | 5.40 +- 0.45 | 4.93 +- 0.23 | 25.23 +- 0.18 | 0 |
| dc | 5g | 3 | 6.78 +- 0.24 | 6.92 +- 0.20 | 3.80 +- 1.13 | 3.36 +- 0.29 | 5.53 +- 1.33 | 5.59 +- 0.26 | 23.40 +- 3.24 | 0 |
| cd | none | 3 | 4.50 +- 0.64 | 4.22 +- 0.91 | 2.96 +- 0.15 | 1.95 +- 0.31 | 4.64 +- 1.22 | 2.65 +- 1.76 | 26.20 +- 0.55 | 0 |
| cd | wifi | 3 | 5.20 +- 0.07 | 5.19 +- 0.09 | 3.12 +- 0.39 | 2.39 +- 0.14 | 5.11 +- 0.49 | 4.00 +- 0.32 | 25.77 +- 0.25 | 0 |
| cd | 5g | 3 | 6.18 +- 0.62 | 6.45 +- 0.78 | 4.47 +- 1.84 | 3.90 +- 2.09 | 5.94 +- 0.82 | 4.85 +- 0.34 | 25.62 +- 0.26 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 8.69 +- 2.18 | 31.3 +- 8.5 | 8.53 / 30.9 | 20.27 +- 5.17 | 192.9 +- 74.8 | 12.67 | 1.43 +- 0.33 | 12.48 +- 0.38 |
| dd | wifi | 12.86 +- 0.46 | 44.0 +- 0.2 | 12.62 / 42.0 | 28.15 +- 1.46 | 241.7 +- 8.7 | 19.20 | 2.54 +- 0.03 | 13.08 +- 0.26 |
| dd | 5g | 13.09 +- 0.34 | 43.8 +- 0.7 | 12.91 / 42.4 | 28.29 +- 0.96 | 251.3 +- 29.6 | 19.57 | 2.63 +- 0.07 | 13.77 +- 0.28 |
| cc | none | 8.07 +- 2.44 | 28.5 +- 10.6 | 7.90 / 28.2 | 17.74 +- 5.72 | 188.6 +- 68.8 | 11.49 | 1.34 +- 0.27 | 12.50 +- 0.23 |
| cc | wifi | 12.36 +- 1.11 | 40.7 +- 1.6 | 12.13 / 39.2 | 27.03 +- 1.23 | 213.9 +- 28.0 | 18.49 | 2.52 +- 0.45 | 13.59 +- 0.19 |
| cc | 5g | 13.14 +- 0.28 | 47.4 +- 2.0 | 12.90 / 45.4 | 28.05 +- 0.71 | 292.4 +- 9.6 | 20.13 | 2.56 +- 0.09 | 13.48 +- 0.06 |
| dc | none | 9.03 +- 2.21 | 30.7 +- 9.9 | 8.86 / 29.4 | 21.12 +- 5.89 | 161.2 +- 30.0 | 13.27 | 1.49 +- 0.35 | 12.44 +- 0.36 |
| dc | wifi | 13.19 +- 0.15 | 46.3 +- 1.2 | 12.96 / 44.2 | 29.03 +- 0.34 | 232.7 +- 30.0 | 19.80 | 2.61 +- 0.08 | 13.43 +- 0.23 |
| dc | 5g | 11.87 +- 0.32 | 42.3 +- 0.4 | 11.70 / 41.0 | 28.13 +- 1.44 | 221.6 +- 17.7 | 18.96 | 2.80 +- 0.18 | 14.19 +- 0.30 |
| cd | none | 10.16 +- 3.01 | 36.1 +- 11.4 | 9.95 / 35.1 | 22.61 +- 6.48 | 249.9 +- 79.4 | 15.11 | 1.91 +- 0.64 | 12.37 +- 0.47 |
| cd | wifi | 12.87 +- 0.35 | 44.2 +- 0.3 | 12.63 / 42.9 | 28.01 +- 1.48 | 280.8 +- 16.0 | 19.17 | 2.31 +- 0.03 | 13.05 +- 0.12 |
| cd | 5g | 12.89 +- 0.45 | 46.4 +- 0.4 | 12.69 / 44.8 | 28.50 +- 0.36 | 276.2 +- 14.9 | 19.42 | 2.62 +- 0.25 | 13.96 +- 0.14 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 46 / 66 | 40 / 54 | 5 / 6 | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 9 | 20 / 20 | 0 / 0 | 15 / 15 | 36 / 49 | 0 / 0 | 0 / 0 | 0 / 0 | 27 / 58 | 147 / 189 |
| dd | wifi | 74 / 115 | 43 / 55 | 5 / 7 | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 9 | 20 / 20 | 21 / 24 | 15 / 16 | 34 / 46 | 0 / 0 | 0 / 0 | 0 / 0 | 57 / 89 | 244 / 261 |
| dd | 5g | 87 / 131 | 40 / 53 | 5 / 6 | 13 / 18 | 0 / 0 | 0 / 0 | 6 / 9 | 20 / 20 | 33 / 66 | 15 / 15 | 31 / 41 | 0 / 0 | 0 / 0 | 0 / 0 | 51 / 86 | 247 / 342 |
| cc | none | 54 / 84 | 45 / 62 | 5 / 7 | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 57 / 73 | 0 / 0 | 0 / 0 | 0 / 0 | 27 / 68 | 155 / 249 |
| cc | wifi | 85 / 121 | 43 / 59 | 5 / 7 | 14 / 20 | 0 / 0 | 10 / 13 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 53 / 67 | 0 / 0 | 10 / 12 | 0 / 0 | 44 / 85 | 244 / 267 |
| cc | 5g | 93 / 131 | 40 / 56 | 5 / 7 | 13 / 18 | 0 / 0 | 14 / 23 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 51 / 63 | 0 / 0 | 16 / 41 | 0 / 0 | 50 / 89 | 247 / 342 |
| dc | none | 52 / 76 | 44 / 59 | 5 / 7 | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 20 / 20 | 0 / 0 | 15 / 16 | 37 / 48 | 0 / 0 | 0 / 0 | 0 / 0 | 27 / 60 | 153 / 212 |
| dc | wifi | 96 / 136 | 41 / 55 | 5 / 6 | 13 / 18 | 0 / 0 | 10 / 13 | 6 / 9 | 20 / 20 | 21 / 24 | 15 / 15 | 33 / 45 | 0 / 0 | 10 / 12 | 0 / 0 | 47 / 89 | 249 / 346 |
| dc | 5g | 92 / 133 | 37 / 47 | 4 / 6 | 13 / 17 | 0 / 0 | 14 / 23 | 6 / 8 | 20 / 20 | 32 / 65 | 15 / 15 | 32 / 42 | 0 / 0 | 16 / 40 | 0 / 0 | 48 / 91 | 280 / 352 |
| cd | none | 55 / 90 | 45 / 66 | 5 / 7 | 14 / 19 | 0 / 0 | 0 / 0 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 57 / 70 | 0 / 0 | 0 / 0 | 0 / 0 | 30 / 65 | 158 / 228 |
| cd | wifi | 69 / 120 | 43 / 57 | 5 / 7 | 14 / 18 | 0 / 0 | 10 / 13 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 52 / 65 | 0 / 0 | 10 / 12 | 0 / 0 | 50 / 89 | 243 / 263 |
| cd | 5g | 96 / 134 | 43 / 63 | 5 / 6 | 14 / 19 | 0 / 0 | 14 / 23 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 52 / 66 | 0 / 0 | 16 / 41 | 0 / 0 | 50 / 90 | 251 / 346 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.05 +- 0.01 | 0.06 +- 0.01 | 10.0 | 249 |
| dd | wifi | -0.07 +- 0.01 | 0.08 +- 0.01 | 9.6 | 250 |
| dd | 5g | -0.03 +- 0.03 | 0.11 +- 0.03 | 8.5 | 250 |
| cc | none | -0.03 +- 0.01 | 0.04 +- 0.01 | 9.9 | 250 |
| cc | wifi | 0.01 +- 0.06 | 0.20 +- 0.12 | 9.6 | 250 |
| cc | 5g | -0.07 +- 0.03 | 0.14 +- 0.12 | 8.4 | 250 |
| dc | none | -0.05 +- 0.00 | 0.05 +- 0.00 | 9.9 | 250 |
| dc | wifi | -0.07 +- 0.01 | 0.07 +- 0.01 | 8.3 | 249 |
| dc | 5g | -0.01 +- 0.07 | 0.17 +- 0.15 | 6.3 | 251 |
| cd | none | -0.03 +- 0.02 | 0.06 +- 0.02 | 9.8 | 250 |
| cd | wifi | -0.02 +- 0.02 | 0.06 +- 0.01 | 9.5 | 251 |
| cd | 5g | -0.06 +- 0.02 | 0.20 +- 0.20 | 8.3 | 250 |

## v3: real Orin detector tier (YOLO11m TRT), fixed camera path - pid21

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 4.19 +- 1.17 | 2.70 +- 2.06 | 1.89 +- 0.06 | 0.48 +- 0.02 | 2.22 +- 2.24 | 1.46 +- 1.73 | 23.55 +- 0.72 | 0 |
| cc | none | 3 | 6.16 +- 0.93 | 5.86 +- 1.16 | 3.18 +- 0.98 | 1.76 +- 0.94 | 6.26 +- 0.74 | 4.25 +- 0.59 | 25.33 +- 0.71 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3.85 +- 2.14 | 20.6 +- 11.4 | 3.78 / 19.7 | 8.68 +- 5.84 | 189.6 +- 89.3 | 6.11 | 0.49 +- 0.21 | 12.30 +- 0.10 |
| cc | none | 8.42 +- 1.32 | 35.0 +- 3.2 | 8.27 / 33.8 | 20.03 +- 3.57 | 287.8 +- 0.9 | 13.71 | 1.03 +- 0.19 | 12.76 +- 0.14 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 43 / 56 | 38 / 49 | 5 / 6 | 14 / 17 | 0 / 0 | 0 / 0 | 6 / 9 | 20 / 20 | 0 / 0 | 15 / 15 | 31 / 42 | 0 / 0 | 0 / 0 | 0 / 0 | 28 / 50 | 142 / 158 |
| cc | none | 46 / 68 | 40 / 54 | 5 / 7 | 14 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 51 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 29 / 50 | 146 / 185 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.01 +- 0.00 | 0.08 +- 0.03 | 10.0 | 251 |
| cc | none | 0.07 +- 0.13 | 0.17 +- 0.15 | 9.9 | 250 |

## v3: real Orin detector tier (YOLO11m TRT), fixed camera path - mpc

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 3 | 3.50 +- 0.13 | 2.80 +- 0.19 | 2.49 +- 0.06 | 1.53 +- 0.39 | 2.72 +- 0.09 | 0.37 +- 0.08 | 25.11 +- 0.11 | 0 |
| dd | wifi | 3 | 5.18 +- 0.11 | 5.21 +- 0.14 | 2.58 +- 0.24 | 2.27 +- 0.06 | 4.80 +- 0.24 | 4.70 +- 0.12 | 25.22 +- 0.15 | 0 |
| dd | 5g | 3 | 5.97 +- 0.62 | 6.14 +- 0.71 | 3.86 +- 1.50 | 3.30 +- 0.99 | 5.41 +- 0.47 | 4.73 +- 0.25 | 25.32 +- 1.12 | 0 |
| cc | none | 3 | 3.97 +- 0.36 | 3.45 +- 0.51 | 3.28 +- 0.86 | 2.45 +- 0.51 | 3.00 +- 0.27 | 1.07 +- 0.61 | 25.37 +- 0.29 | 0 |
| cc | wifi | 3 | 5.13 +- 0.23 | 5.10 +- 0.26 | 2.72 +- 0.25 | 2.27 +- 0.05 | 4.51 +- 0.21 | 4.26 +- 0.23 | 25.31 +- 0.18 | 0 |
| cc | 5g | 3 | 5.67 +- 0.35 | 5.80 +- 0.42 | 2.97 +- 0.13 | 2.45 +- 0.12 | 5.81 +- 0.90 | 4.95 +- 0.35 | 25.13 +- 0.14 | 0 |
| dc | none | 3 | 3.37 +- 0.06 | 2.53 +- 0.01 | 2.51 +- 0.20 | 1.55 +- 0.04 | 2.51 +- 0.05 | 0.27 +- 0.04 | 24.89 +- 0.06 | 0 |
| dc | wifi | 3 | 5.58 +- 0.11 | 5.61 +- 0.07 | 2.79 +- 0.25 | 2.72 +- 0.23 | 5.19 +- 0.38 | 4.79 +- 0.18 | 24.88 +- 0.15 | 0 |
| dc | 5g | 3 | 6.75 +- 0.19 | 7.10 +- 0.28 | 3.69 +- 1.14 | 4.01 +- 0.83 | 6.00 +- 0.94 | 5.69 +- 0.29 | 24.55 +- 1.64 | 0 |
| cd | none | 3 | 5.03 +- 0.24 | 5.06 +- 0.26 | 2.92 +- 0.27 | 2.94 +- 0.26 | 4.31 +- 0.46 | 4.02 +- 0.35 | 25.13 +- 0.07 | 0 |
| cd | wifi | 3 | 5.69 +- 0.28 | 5.82 +- 0.33 | 3.39 +- 0.35 | 2.94 +- 0.54 | 5.44 +- 0.59 | 4.78 +- 0.16 | 25.48 +- 0.17 | 0 |
| cd | 5g | 3 | 5.93 +- 0.11 | 6.11 +- 0.16 | 2.48 +- 0.39 | 2.91 +- 0.27 | 6.48 +- 0.62 | 5.21 +- 0.32 | 25.64 +- 0.31 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 7.19 +- 2.12 | 23.8 +- 2.9 | 7.05 / 23.3 | 16.22 +- 5.54 | 140.0 +- 0.0 | 10.22 | 1.29 +- 0.31 | 12.57 +- 0.35 |
| dd | wifi | 13.43 +- 0.23 | 45.3 +- 0.5 | 13.21 / 43.4 | 28.59 +- 1.28 | 275.8 +- 10.2 | 20.20 | 2.40 +- 0.13 | 13.15 +- 0.16 |
| dd | 5g | 13.00 +- 0.15 | 44.4 +- 1.2 | 12.78 / 43.1 | 29.21 +- 0.75 | 264.2 +- 28.8 | 19.97 | 2.90 +- 0.33 | 13.65 +- 0.19 |
| cc | none | 8.05 +- 1.53 | 32.0 +- 8.4 | 7.88 / 31.6 | 18.86 +- 4.72 | 205.3 +- 48.9 | 12.24 | 1.74 +- 0.27 | 12.66 +- 0.55 |
| cc | wifi | 13.23 +- 0.45 | 43.7 +- 0.4 | 13.00 / 42.0 | 28.16 +- 0.92 | 280.0 +- 16.7 | 19.55 | 2.68 +- 0.05 | 13.23 +- 0.56 |
| cc | 5g | 13.25 +- 0.18 | 45.4 +- 1.8 | 12.99 / 44.1 | 27.93 +- 0.67 | 261.1 +- 1.7 | 19.68 | 2.61 +- 0.03 | 13.55 +- 0.04 |
| dc | none | 6.06 +- 0.13 | 20.5 +- 1.0 | 5.93 / 20.0 | 13.95 +- 0.43 | 140.0 +- 0.0 | 8.48 | 1.09 +- 0.09 | 12.13 +- 0.19 |
| dc | wifi | 13.03 +- 0.29 | 43.8 +- 0.6 | 12.83 / 42.9 | 28.80 +- 0.48 | 264.4 +- 25.5 | 19.49 | 2.58 +- 0.07 | 13.75 +- 0.20 |
| dc | 5g | 12.02 +- 0.08 | 43.5 +- 0.9 | 11.84 / 41.6 | 27.71 +- 0.95 | 258.9 +- 19.1 | 18.94 | 2.95 +- 0.06 | 14.64 +- 0.79 |
| cd | none | 13.23 +- 0.40 | 43.8 +- 1.2 | 12.97 / 42.5 | 29.66 +- 0.45 | 256.9 +- 26.3 | 20.16 | 2.56 +- 0.10 | 13.46 +- 0.08 |
| cd | wifi | 13.36 +- 0.34 | 46.9 +- 0.1 | 13.14 / 44.4 | 28.61 +- 0.36 | 269.2 +- 15.6 | 19.93 | 2.80 +- 0.27 | 13.68 +- 0.28 |
| cd | 5g | 12.78 +- 0.24 | 43.7 +- 1.0 | 12.58 / 41.8 | 27.21 +- 0.13 | 235.3 +- 19.2 | 18.92 | 2.62 +- 0.20 | 14.01 +- 0.17 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 48 / 70 | 40 / 52 | 4 / 7 | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 9 | 20 / 20 | 0 / 0 | 15 / 15 | 38 / 47 | 4 / 13 | 0 / 0 | 0 / 0 | 23 / 81 | 149 / 245 |
| dd | wifi | 72 / 110 | 39 / 50 | 5 / 6 | 13 / 17 | 0 / 0 | 0 / 0 | 6 / 8 | 20 / 20 | 21 / 24 | 15 / 15 | 33 / 41 | 4 / 8 | 0 / 0 | 0 / 0 | 61 / 91 | 241 / 255 |
| dd | 5g | 86 / 127 | 37 / 47 | 4 / 6 | 13 / 17 | 0 / 0 | 0 / 0 | 6 / 9 | 20 / 20 | 33 / 68 | 15 / 15 | 31 / 41 | 4 / 7 | 0 / 0 | 0 / 0 | 49 / 87 | 243 / 343 |
| cc | none | 50 / 74 | 41 / 56 | 5 / 7 | 14 / 18 | 0 / 0 | 0 / 0 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 52 / 65 | 4 / 12 | 0 / 0 | 0 / 0 | 26 / 67 | 151 / 221 |
| cc | wifi | 71 / 118 | 39 / 51 | 5 / 7 | 14 / 18 | 0 / 0 | 10 / 13 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 51 / 60 | 4 / 8 | 10 / 12 | 0 / 0 | 60 / 90 | 241 / 256 |
| cc | 5g | 89 / 130 | 37 / 49 | 4 / 6 | 13 / 17 | 0 / 0 | 14 / 23 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 49 / 58 | 4 / 7 | 16 / 41 | 0 / 0 | 49 / 91 | 244 / 338 |
| dc | none | 43 / 56 | 38 / 49 | 4 / 6 | 13 / 17 | 0 / 0 | 0 / 0 | 6 / 8 | 20 / 20 | 0 / 0 | 15 / 15 | 33 / 44 | 3 / 4 | 0 / 0 | 0 / 0 | 23 / 43 | 142 / 158 |
| dc | wifi | 93 / 131 | 36 / 48 | 4 / 6 | 13 / 18 | 0 / 0 | 10 / 13 | 7 / 9 | 20 / 20 | 21 / 24 | 15 / 15 | 33 / 43 | 3 / 5 | 10 / 12 | 0 / 0 | 47 / 90 | 244 / 344 |
| dc | 5g | 91 / 128 | 35 / 46 | 4 / 6 | 13 / 17 | 0 / 0 | 14 / 23 | 6 / 9 | 20 / 20 | 32 / 63 | 15 / 15 | 32 / 41 | 3 / 5 | 16 / 40 | 0 / 0 | 49 / 90 | 330 / 350 |
| cd | none | 73 / 121 | 41 / 56 | 4 / 6 | 14 / 18 | 0 / 0 | 0 / 0 | 7 / 8 | 0 / 0 | 0 / 0 | - / - | 57 / 67 | 20 / 46 | 0 / 0 | 0 / 0 | 44 / 86 | 243 / 281 |
| cd | wifi | 92 / 132 | 40 / 54 | 4 / 6 | 13 / 17 | 0 / 0 | 10 / 13 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 55 / 65 | 19 / 45 | 10 / 12 | 0 / 0 | 51 / 92 | 250 / 347 |
| cd | 5g | 94 / 131 | 37 / 49 | 4 / 7 | 13 / 17 | 0 / 0 | 14 / 23 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 53 / 64 | 12 / 40 | 16 / 43 | 0 / 0 | 48 / 90 | 247 / 349 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.04 +- 0.01 | 0.04 +- 0.01 | 10.0 | 250 |
| dd | wifi | -0.04 +- 0.01 | 0.05 +- 0.01 | 9.7 | 250 |
| dd | 5g | -0.09 +- 0.08 | 0.24 +- 0.27 | 8.3 | 251 |
| cc | none | -0.06 +- 0.06 | 0.26 +- 0.10 | 9.9 | 250 |
| cc | wifi | -0.03 +- 0.01 | 0.15 +- 0.02 | 9.7 | 251 |
| cc | 5g | -0.04 +- 0.08 | 0.17 +- 0.05 | 8.3 | 251 |
| dc | none | -0.04 +- 0.03 | 0.12 +- 0.10 | 10.0 | 250 |
| dc | wifi | -0.04 +- 0.01 | 0.06 +- 0.00 | 8.1 | 251 |
| dc | 5g | -0.02 +- 0.03 | 0.17 +- 0.04 | 6.2 | 252 |
| cd | none | -0.09 +- 0.06 | 0.20 +- 0.11 | 9.3 | 251 |
| cd | wifi | -0.05 +- 0.02 | 0.17 +- 0.09 | 8.2 | 251 |
| cd | 5g | -0.02 +- 0.01 | 0.14 +- 0.13 | 7.3 | 251 |

## v3: real Orin detector tier (YOLO11m TRT), fixed camera path - ch3_parity_pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| cc | none | 1 | 9.46 +- - | 9.99 +- - | 9.41 +- - | 4.76 +- - | -6.32 +- - | 5.40 +- - | 13.75 +- - | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| cc | none | 14.29 +- - | 47.2 +- - | 14.14 / 44.1 | 35.20 +- - | 284.6 +- - | 22.98 | 26.70 +- - | 13.34 +- - |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cc | none | 98 / 139 | 43 / 57 | 4 / 6 | 107 / 131 | 1 / 1 | 0 / 0 | 9 / 11 | 0 / 0 | 0 / 0 | - / - | 57 / 72 | 0 / 0 | 0 / 0 | 0 / 0 | 51 / 92 | 344 / 369 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| cc | none | -0.49 +- - | 0.58 +- - | 5.5 | 1219 |

## v3: real Orin detector tier (YOLO11m TRT), fixed camera path - ch3_parity_mpc

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| cc | none | 1 | 93.89 +- - | 108.98 +- - | 17.83 +- - | 11.09 +- - | 96.77 +- - | 7.21 +- - | 27.84 +- - | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| cc | none | 5.34 +- - | 89.6 +- - | 5.20 / 81.0 | 18.33 +- - | 1418.6 +- - | 9.90 | 30.75 +- - | 13.45 +- - |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cc | none | 96 / 143 | 41 / 57 | 4 / 6 | 98 / 134 | 1 / 1 | 0 / 0 | 9 / 11 | 0 / 0 | 0 / 0 | - / - | 20 / 54 | 0 / 6 | 0 / 0 | 0 / 0 | 48 / 92 | 268 / 360 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| cc | none | -0.79 +- - | 2.04 +- - | 6.5 | 1378 |

## v3 on CARLA GPU1 (A6000; first 12+ runs only, kept separate) - pid

### Gap error (true bumper gap - desired gap, m) and safety

| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 1 | 3.86 +- - | 3.27 +- - | 2.96 +- - | 1.84 +- - | 3.37 +- - | 0.39 +- - | 25.66 +- - | 0 |
| cc | none | 2 | 4.47 +- 0.63 | 4.05 +- 0.95 | 3.08 +- 0.18 | 1.81 +- 0.12 | 3.69 +- 0.69 | 2.05 +- 1.76 | 25.67 +- 0.26 | 0 |
| cc | wifi | 2 | 5.58 +- 0.08 | 5.70 +- 0.10 | 2.99 +- 0.06 | 2.54 +- 0.02 | 5.81 +- 0.32 | 4.42 +- 0.25 | 26.10 +- 0.04 | 0 |
| cc | 5g | 2 | 6.08 +- 0.06 | 6.18 +- 0.10 | 2.86 +- 0.11 | 2.67 +- 0.02 | 5.48 +- 0.48 | 5.12 +- 0.11 | 25.20 +- 0.02 | 0 |
| cd | none | 2 | 4.72 +- 0.11 | 4.51 +- 0.22 | 2.95 +- 0.10 | 2.12 +- 0.02 | 4.95 +- 0.44 | 3.54 +- 0.34 | 25.81 +- 0.28 | 0 |
| cd | wifi | 2 | 5.54 +- 0.38 | 5.59 +- 0.46 | 2.93 +- 0.05 | 2.54 +- 0.10 | 5.60 +- 0.42 | 4.70 +- 0.14 | 26.18 +- 0.27 | 0 |
| cd | 5g | 2 | 5.72 +- 0.04 | 5.72 +- 0.05 | 3.23 +- 0.31 | 2.52 +- 0.08 | 5.90 +- 0.49 | 4.81 +- 0.39 | 25.89 +- 0.26 | 0 |

Settled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.

### Jerk (m/s^3, from ego acceleration) and legacy control rate

Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).

| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |
|---|---|---|---|---|---|---|---|---|---|
| dd | none | 8.19 +- - | 25.3 +- - | 8.03 / 24.4 | 20.65 +- - | 140.0 +- - | 11.57 | 1.50 +- - | 12.46 +- - |
| cc | none | 9.84 +- 3.61 | 33.3 +- 10.6 | 9.62 / 32.2 | 21.30 +- 7.51 | 201.1 +- 61.1 | 14.48 | 1.98 +- 0.38 | 12.55 +- 0.88 |
| cc | wifi | 13.42 +- 0.16 | 44.5 +- 0.9 | 13.20 / 43.2 | 29.99 +- 0.82 | 293.0 +- 6.2 | 20.31 | 2.43 +- 0.00 | 13.91 +- 0.12 |
| cc | 5g | 13.01 +- 0.09 | 46.0 +- 0.6 | 12.78 / 44.5 | 28.47 +- 0.54 | 260.8 +- 27.9 | 19.76 | 2.53 +- 0.00 | 13.85 +- 0.10 |
| cd | none | 12.31 +- 0.15 | 43.7 +- 1.6 | 12.06 / 43.0 | 27.32 +- 1.00 | 244.2 +- 6.8 | 18.68 | 2.40 +- 0.14 | 13.01 +- 0.38 |
| cd | wifi | 13.00 +- 0.15 | 43.9 +- 0.4 | 12.78 / 42.1 | 27.92 +- 0.78 | 256.7 +- 17.4 | 19.26 | 2.55 +- 0.29 | 12.93 +- 0.05 |
| cd | 5g | 13.20 +- 0.04 | 46.9 +- 0.9 | 12.98 / 44.8 | 27.91 +- 0.30 | 262.0 +- 3.9 | 19.48 | 2.77 +- 0.08 | 13.41 +- 0.03 |

### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)

| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dd | none | 43 / 66 | 33 / 42 | 5 / 8 | 15 / 20 | 0 / 0 | 0 / 0 | 7 / 10 | 20 / 21 | 0 / 0 | 16 / 16 | 39 / 54 | 0 / 0 | 0 / 0 | 0 / 0 | 25 / 83 | 143 / 239 |
| cc | none | 34 / 66 | 23 / 35 | 5 / 8 | 15 / 20 | 0 / 0 | 0 / 0 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 60 / 79 | 0 / 0 | 0 / 0 | 0 / 0 | 39 / 84 | 175 / 233 |
| cc | wifi | 82 / 114 | 23 / 33 | 5 / 7 | 15 / 22 | 0 / 0 | 10 / 12 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 61 / 77 | 0 / 0 | 10 / 12 | 0 / 0 | 44 / 87 | 229 / 283 |
| cc | 5g | 80 / 114 | 23 / 32 | 5 / 7 | 15 / 22 | 0 / 0 | 13 / 22 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 61 / 78 | 0 / 0 | 15 / 41 | 0 / 0 | 47 / 87 | 233 / 329 |
| cd | none | 38 / 78 | 24 / 36 | 5 / 8 | 15 / 20 | 0 / 0 | 0 / 0 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 62 / 80 | 0 / 0 | 0 / 0 | 0 / 0 | 35 / 78 | 177 / 237 |
| cd | wifi | 79 / 114 | 23 / 33 | 5 / 7 | 15 / 22 | 0 / 0 | 10 / 12 | 7 / 9 | 0 / 0 | 0 / 0 | - / - | 60 / 77 | 0 / 0 | 10 / 12 | 0 / 0 | 44 / 86 | 229 / 283 |
| cd | 5g | 82 / 117 | 22 / 31 | 5 / 8 | 14 / 20 | 0 / 0 | 13 / 22 | 6 / 8 | 0 / 0 | 0 / 0 | - / - | 57 / 73 | 0 / 0 | 15 / 41 | 0 / 0 | 42 / 90 | 230 / 328 |

### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate

| place | net | mean err | mean abs err | frame rate Hz | payload KB |
|---|---|---|---|---|---|
| dd | none | -0.04 +- - | 0.04 +- - | 10.0 | 251 |
| cc | none | -0.03 +- 0.01 | 0.10 +- 0.05 | 9.8 | 251 |
| cc | wifi | -0.04 +- 0.00 | 0.04 +- 0.00 | 9.0 | 252 |
| cc | 5g | -0.04 +- 0.01 | 0.05 +- 0.00 | 7.7 | 253 |
| cd | none | -0.08 +- 0.04 | 0.19 +- 0.05 | 9.9 | 251 |
| cd | wifi | 0.00 +- 0.05 | 0.15 +- 0.10 | 9.0 | 252 |
| cd | 5g | -0.02 +- 0.04 | 0.12 +- 0.06 | 7.9 | 252 |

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


## What looks wrong / notes

Plain statements, from the tables above (v3 = real Orin detector tier, CARLA on GPU0, camera path fixed; v3g1 = same code, CARLA on GPU1; v2_prefix = padded Orin emulation, old camera path).

1. **Gap error.** True gap minus desired gap stays positive in every cell: the ego trails the headway law by about 3 m (10 m/s cruise) and 3.5 to 6 m (5 m/s hold). No integral action in the v2 law; it is worst with latency (gap RMS 4.0 m with no network, 5.2 to 5.8 m with wifi, 5.8 to 6.8 m with 5g). The leader is never reached: minimum bumper gap stays above 23 m, 0 collisions in all runs, so the scenario does not stress safety.
2. **Jerk.** Raw jerk from CARLA acceleration (mean 21 to 29, max 140 to 300 m/s^3) is noise-dominated. Filtered (1 Hz) jerk is 8 to 10 m/s^3 mean (max 28 to 36) with no network and 12 to 13 mean (max about 44) with wifi/5g, i.e. delay turns the throttle/brake switching into a slow limit cycle (about 0.8 sign changes per second). Still not smooth driving in any cell.
3. **Placement and network.** With no network all four placements are about the same (gap RMS 4.0 to 4.5 m, total age 147 to 158 ms p50). The real Orin (dd, dc) is as good as the cloud A6000 for this task: Orin RPC p50 20 ms (inference 15 ms) vs cloud server compute about 56 ms (YOLOv8x plus tracking). Total age with wifi/5g is 243 to 280 ms p50 and p90 up to 352 ms; that is more than the added link delay alone (about 20 to 45 ms): while a frame is in flight the next one waits (single in-flight frame, Ch3 pattern), which shows up in cap->enc and apply wait. Frame rate falls to 6 to 8 Hz on 5g.
4. **Orin detector.** The existing static 640x640 YOLO11m TensorRT engine could not hold the 30 px leader (conf 0.2 to 0.3, many dropouts, ego stalled, gap RMS 54 m; run kept in `_dev/orin640_*`, not in tables). A static 544x960 FP16 engine (built on the Orin, 739 s) was used for all v3 device runs. The Orin was shared with other agents' services, so its 15 ms inference may include contention. Device perception uses YOLO11m, cloud perception YOLOv8x, by design (perception errors are similar: 0.04 to 0.2 m mean abs).
5. **Camera path (cap->enc).** The 70 to 140 ms was CARLA camera delivery (render and stream after the tick, p50 53 ms on the shared 3090 Ti, plus about 14 ms of Python depth conversion in the callback), not a pipeline queue. Fix: integer depth conversion (10.8 to 2.1 ms, bit-identical) and parallel RGB/depth encode. cc/none/PID cap->enc p50/p90: v2_prefix 69/103 ms, v3 on GPU0 54/84 ms (the fix alone), v3g1 on GPU1 34/66 ms (GPU placement adds a further gain; those runs are kept separate).
6. **v2.1 (`pid21`: slew-limited command and reference, conditional gap integral), none network, 3 reps.** dd (Orin): gap RMS 4.2 vs 4.05 m, filtered jerk 3.8/21 vs 8.7/31 m/s^3 (mean/max). cc: gap RMS 6.2 vs 4.0 m, filtered jerk 8.4/35 vs 8.1/28. So v2.1 cuts jerk for dd but not cc, and made cc gap error worse (hold-phase +6.3 m); the gains were tuned on one run and need tuning before it can be called better.
7. **Ch3 parity path (zlib frames, Ch3 PID/MPC, 1 rep each, cc/none).** PID: gap RMS 9.5 m, minimum gap 13.7 m, encode 107 ms, total age 344 ms; MPC: gap RMS 94 m (the vehicle does not keep up). The Ch3 path is a parity reference only.
8. **v2_prefix caveats.** The padded emulation runs (emulated=true) carry the camera artefact and, for cc/cd with wifi/5g, an unseeded trace start index (the seed was only passed with a pad file); do not compare them with v3 numbers.
9. **ctrl_rate_legacy** (separate, Ch3 definition, from the unclipped PID output) is reported as ctrl_rate_legacy_ma15; it is not a jerk measure.

## dd vs dc discrepancy (640 engine dev runs: dd/none gap RMS 53.6 m, dc/none 4.7 m)

Verdict: no code bug; a one-off consequence of the flaky 640x640 engine plus the controller's 1 s perception-dropout hold. Details and the 640 runs are in `appendix_orin640/` (not in the tables above).
1. **Engines.** Only the two first dev runs used the 640 engine (`yolo11m_fp16_orin.engine`, 12:07-12:13). The 544x960 engine server was restarted at 12:24; all 60 v3 dd/dc runs (earliest 12:33, `orin_imgsz [544,960]` in every run_cfg) used the 960 engine.
2. **Same path.** dd and dc call the same detector client with the original JPEG bytes, conf 0.1, classes 1,2,3,5,6,7, the Ch3 box-0/last-label rule, the same tracker, depth lookup and planner; `runners/sc` has no placement-specific branch (grep). Replaying the saved frames of a dd and a dc run through the service gives identical boxes on repeat (60/60), and 640 vs 960 on the same frames: 219 vs 265 (dd run) and 228 vs 270 (dc run) frames with a detection out of 325.
3. **Cause.** The 640 engine sees the 30 px leader in only about 60% of frames in both placements (first 12 s: dd 59%, dc 58%). In the dd run a dropout burst longer than the 1 s hold made the ego brake to a stop; the leader left and was never re-detected, so the perceived distance only came from far-range outliers (+25 m), giving 53.6 m RMS and +4.6 m mean perception error. The dc run happened not to hit a burst longer than 1 s. Perception error is defined identically for both (perceived centre distance minus true centre distance at capture).
4. **No reproduction.** Repeat with the 640 engine, 3 reps each: dd RMS 4.5 / 4.5 / 4.7 m, dc 3.9 / 3.7 / 4.8 m (perception error mean -0.04 to +0.36 m). With the 960 engine: dd 3.7 to 4.6 m, dc 3.7 to 4.5 m, perception error -0.05 for both.

## Dropout-injection sweep (960 engine, dd/none, PID, 3 reps; `appendix_orin640/dropout_sweep.csv`)
Detections of the real Orin path are discarded for a burst starting at t_rel 7 s (10 m/s phase) and the controller's hold time is 1 s (logged in run_meta params as gap_hold_s):

| burst | gap RMS (m) per rep | outcome |
|---|---|---|
| 0.5 s | 3.8, 3.6, 3.7 | recovers, same as no injection |
| 1 s | 39.7, 3.9, 44.9 | 2 of 3 runs stall for the rest of the run |
| 2 s | 55.3, 90.8, 38.2 | all stall |
| 3 s | 89.0, 78.9, 91.5 | all stall |

So any perception blackout of 1 s or more (the hold time) makes the Ch3 brake fallback stop the ego permanently, and the leader drives away: a design weakness of the Ch3 stop-on-no-waypoints behaviour, not of one placement. Minimum gap stays above 18 m in all of these runs (no collision).
