# FM rungs live in SB (stage 1)

latest_only, 10 fps, warm-up 10, trigger time_window k=2 W=0.5 s (capture time), audi.tt, 3 reps. Placements: edge = rung on the A6000, no network; cloud_shared = the same A6000 server with the wifi / 5g delay line (edge vs cloud differ by network only; the cloud tier shares the A6000 here). Device placement: NOT RUN, pending real Orin latency profiles (the runner accepts `--pad-file` for Orin samples). Distances: m before the obstacle (positive); brake rx / stop are averaged over runs that braked (braked = fraction of runs where the brake command arrived). Per-run cap 150 s (cap = runs ended by it). Stages are server medians: preprocess, model (prefill + decode for the VLM), total including the 13 ms parity sleep. Means over reps. phantom A rate = share of braked runs whose firing frames include one with no IoU>=0.3 GT match (analysis/phantom.py; details in phantom_brake.md).

| rung | mph | obstacle | placement | net | k | n | braked | first det (m) | brake rx (m) | stop (m) | collision | unsafe stop | e2e p50/p90 (ms) | pre / model / total p50 (ms) | queue p90 (ms) | dropped / sent | cap | phantom A rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yoloworld | 40 | car | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 139.4 | 133.1 | 115.6 | 0.00 | 0.00 | 69 / 119 | 1 / 12 / 32 | 1 | 53 / 45 | 0.00 | 0.00 |
| yoloworld | 40 | car | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 144.9 | 140.1 | 122.7 | 0.00 | 0.00 | 55 / 58 | 1 / 12 / 32 | 1 | 41 / 53 | 0.00 | 0.00 |
| yoloworld | 40 | car | edge_a6000 | none | 2 | 3 | 1.00 | 138.6 | 134.0 | 116.4 | 0.00 | 0.00 | 32 / 34 | 1 / 12 / 31 | 1 | 29 / 68 | 0.00 | 0.00 |
| yoloworld | 60 | car | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 138.3 | 128.5 | 86.6 | 0.00 | 0.00 | 71 / 120 | 2 / 13 / 34 | 2 | 60 / 35 | 0.00 | 0.00 |
| yoloworld | 60 | car | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 143.0 | 134.5 | 92.7 | 0.00 | 0.00 | 58 / 61 | 2 / 13 / 34 | 2 | 51 / 41 | 0.00 | 0.00 |
| yoloworld | 60 | car | edge_a6000 | none | 2 | 3 | 1.00 | 140.0 | 133.1 | 91.3 | 0.00 | 0.00 | 35 / 36 | 2 / 13 / 34 | 1 | 41 / 52 | 0.00 | 0.00 |
| yoloworld | 20 | person | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 43.2 | 40.0 | 36.2 | 0.00 | 0.00 | 67 / 105 | 1 / 12 / 32 | 1 | 89 / 160 | 0.00 | 0.33 |
| yoloworld | 20 | person | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 45.2 | 42.6 | 38.6 | 0.00 | 0.00 | 54 / 59 | 1 / 12 / 32 | 2 | 61 / 186 | 0.00 | 0.33 |
| yoloworld | 20 | person | edge_a6000 | none | 2 | 3 | 1.00 | 39.2 | 37.4 | 33.6 | 0.00 | 0.00 | 32 / 33 | 1 / 12 / 31 | 0 | 18 / 235 | 0.00 | 0.33 |
| yoloworld | 30 | person | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 39.7 | 35.5 | 26.0 | 0.00 | 0.00 | 67 / 109 | 1 / 12 / 32 | 1 | 74 / 108 | 0.00 | 0.00 |
| yoloworld | 30 | person | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 37.3 | 33.1 | 23.6 | 0.00 | 0.00 | 54 / 59 | 1 / 12 / 32 | 1 | 54 / 130 | 0.00 | 0.00 |
| yoloworld | 30 | person | edge_a6000 | none | 2 | 3 | 1.00 | 42.6 | 38.7 | 28.9 | 0.00 | 0.00 | 32 / 34 | 1 / 12 / 31 | 1 | 23 / 156 | 0.00 | 0.00 |
| gdino_tiny | 40 | car | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 178.6 | 165.7 | 148.4 | 0.00 | 0.00 | 218 / 272 | 35 / 125 / 181 | 1 | 61 / 17 | 0.00 | 0.00 |
| gdino_tiny | 40 | car | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 192.7 | 181.4 | 164.0 | 0.00 | 0.00 | 202 / 215 | 35 / 124 / 178 | 1 | 53 / 15 | 0.00 | 0.33 |
| gdino_tiny | 40 | car | edge_a6000 | none | 2 | 3 | 1.00 | 187.1 | 176.6 | 159.0 | 0.00 | 0.00 | 179 / 186 | 34 / 125 / 178 | 1 | 54 / 18 | 0.00 | 0.33 |
| gdino_tiny | 60 | car | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 198.1 | 183.3 | 141.4 | 0.00 | 0.00 | 219 / 254 | 35 / 124 / 180 | 1 | 61 / 12 | 0.00 | 0.00 |
| gdino_tiny | 60 | car | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 184.1 | 170.9 | 141.0 | 0.00 | 0.00 | 243 / 257 | 38 / 159 / 219 | 2 | 59 / 12 | 0.00 | 0.00 |
| gdino_tiny | 60 | car | edge_a6000 | none | 2 | 3 | 1.00 | 163.9 | 145.8 | 103.9 | 0.00 | 0.00 | 216 / 228 | 38 / 159 / 215 | 1 | 71 / 17 | 0.00 | 0.00 |
| gdino_tiny | 20 | person | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 96.9 | 91.4 | 87.4 | 0.00 | 0.00 | 259 / 304 | 36 / 160 / 217 | 1 | 133 / 54 | 0.00 | 0.33 |
| gdino_tiny | 20 | person | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 137.3 | 131.8 | 127.7 | 0.00 | 0.00 | 239 / 252 | 37 / 158 / 215 | 2 | 100 / 37 | 0.00 | 1.00 |
| gdino_tiny | 20 | person | edge_a6000 | none | 2 | 3 | 1.00 | 72.1 | 67.1 | 63.4 | 0.00 | 0.00 | 214 / 227 | 35 / 159 / 214 | 1 | 144 / 72 | 0.00 | 0.33 |
| gdino_tiny | 30 | person | cloud_shared_a6000 | 5g | 2 | 3 | 1.00 | 130.7 | 122.4 | 112.2 | 0.00 | 0.00 | 221 / 334 | 36 / 128 / 183 | 2 | 84 / 32 | 0.00 | 0.67 |
| gdino_tiny | 30 | person | cloud_shared_a6000 | wifi | 2 | 3 | 1.00 | 193.8 | 184.0 | 173.1 | 0.00 | 0.00 | 204 / 213 | 37 / 124 / 181 | 1 | 51 / 16 | 0.00 | 1.00 |
| gdino_tiny | 30 | person | edge_a6000 | none | 2 | 3 | 1.00 | 132.9 | 124.3 | 114.0 | 0.00 | 0.00 | 179 / 191 | 35 / 124 / 179 | 1 | 77 / 37 | 0.00 | 0.67 |
| qwen3b_grounding | 40 | car | cloud_shared_a6000 | wifi | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2192 / 2252 | 10 / 2129 / 2162 | 23 | 1445 / 65 | 1.00 | - |
| qwen3b_grounding | 40 | car | edge_a6000 | none | 1 | 1 | 1.00 | 143.4 | 86.2 | 68.7 | 0.00 | 0.00 | 267 / 2443 | 26 / 198 / 267 | 2 | 115 / 10 | 0.00 | 1.00 |
| qwen3b_grounding | 40 | car | edge_a6000 | none | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2165 / 2580 | 9 / 2128 / 2164 | 0 | 1444 / 65 | 1.00 | - |
| qwen3b_grounding | 20 | person | cloud_shared_a6000 | wifi | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2131 / 3333 | 10 / 2078 / 2106 | 3 | 297 / 17 | 0.00 | - |
| qwen3b_grounding | 20 | person | edge_a6000 | none | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2239 / 3225 | 8 / 2213 / 2238 | 1 | 299 / 17 | 0.00 | - |
