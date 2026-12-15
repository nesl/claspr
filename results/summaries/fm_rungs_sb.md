# FM rungs live in SB (stage 1)

latest_only, 10 fps, warm-up 10, trigger time_window k=2 W=0.5 s (capture time), audi.tt, 3 reps. Placements: edge = rung on the A6000, no network; cloud_shared = the same A6000 server with the wifi / 5g delay line (edge vs cloud differ by network only; the cloud tier shares the A6000 here). Device placement: NOT RUN, pending real Orin latency profiles (the runner accepts `--pad-file` for Orin samples). Distances: m before the obstacle (positive); brake rx / stop are averaged over runs that braked (braked = fraction of runs where the brake command arrived). Per-run cap 150 s (cap = runs ended by it). Stages are server medians: preprocess, model (prefill + decode for the VLM), total including the 13 ms parity sleep. Means over reps. phantom A rate = share of braked runs whose firing frames include one with no IoU>=0.3 GT match (analysis/phantom.py; details in phantom_brake.md).

| rung | mph | obstacle | placement | net | k | n | braked | first det (m) | brake rx (m) | stop (m) | collision | unsafe stop | e2e p50/p90 (ms) | pre / model / total p50 (ms) | queue p90 (ms) | dropped / sent | cap | phantom A rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yoloworld | 40 | car | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 135.6 | 130.4 | 112.8 | 0.00 | 0.00 | 67 / 101 | 2 / 12 / 32 | 2 | 52 / 47 | 0.00 | 0.00 |
| yoloworld | 40 | car | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 142.9 | 137.9 | 120.6 | 0.00 | 0.00 | 54 / 57 | 2 / 12 / 32 | 1 | 40 / 54 | 0.00 | 0.00 |
| yoloworld | 40 | car | edge_a6000 | none | 2 | 1 | 1.00 | 136.2 | 131.2 | 113.6 | 0.00 | 0.00 | 32 / 33 | 1 / 12 / 31 | 0 | 29 / 70 | 0.00 | 0.00 |
| yoloworld | 60 | car | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 142.2 | 132.2 | 90.0 | 0.00 | 0.00 | 65 / 103 | 1 / 12 / 32 | 2 | 55 / 38 | 0.00 | 0.00 |
| yoloworld | 60 | car | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 140.0 | 132.2 | 90.9 | 0.00 | 0.00 | 54 / 57 | 1 / 12 / 32 | 1 | 48 / 44 | 0.00 | 0.00 |
| yoloworld | 60 | car | edge_a6000 | none | 2 | 1 | 1.00 | 134.7 | 127.6 | 85.5 | 0.00 | 0.00 | 32 / 33 | 1 / 12 / 31 | 1 | 39 / 56 | 0.00 | 0.00 |
| yoloworld | 20 | person | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 41.7 | 39.4 | 35.7 | 0.00 | 0.00 | 65 / 92 | 1 / 12 / 32 | 1 | 82 / 169 | 0.00 | 0.00 |
| yoloworld | 20 | person | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 42.9 | 40.6 | 36.5 | 0.00 | 0.00 | 54 / 58 | 2 / 12 / 32 | 1 | 64 / 184 | 0.00 | 0.00 |
| yoloworld | 20 | person | edge_a6000 | none | 2 | 1 | 1.00 | 42.3 | 40.3 | 36.6 | 0.00 | 0.00 | 32 / 33 | 1 / 12 / 31 | 1 | 21 / 230 | 0.00 | 1.00 |
| yoloworld | 30 | person | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 40.4 | 36.5 | 27.2 | 0.00 | 0.00 | 65 / 96 | 2 / 12 / 32 | 1 | 68 / 112 | 0.00 | 0.00 |
| yoloworld | 30 | person | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 35.6 | 32.0 | 22.7 | 0.00 | 0.00 | 54 / 59 | 2 / 12 / 32 | 1 | 57 / 127 | 0.00 | 0.00 |
| yoloworld | 30 | person | edge_a6000 | none | 2 | 1 | 1.00 | 40.2 | 36.5 | 26.8 | 0.00 | 0.00 | 32 / 35 | 1 / 12 / 31 | 1 | 25 / 156 | 0.00 | 0.00 |
| gdino_tiny | 40 | car | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 175.2 | 162.3 | 145.1 | 0.00 | 0.00 | 222 / 288 | 35 / 130 / 189 | 2 | 63 / 17 | 0.00 | 0.00 |
| gdino_tiny | 40 | car | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 187.5 | 178.3 | 160.8 | 0.00 | 0.00 | 203 / 219 | 37 / 124 / 179 | 2 | 55 / 16 | 0.00 | 0.00 |
| gdino_tiny | 40 | car | edge_a6000 | none | 2 | 1 | 1.00 | 181.6 | 172.2 | 154.8 | 0.00 | 0.00 | 178 / 188 | 34 / 125 / 178 | 1 | 55 / 19 | 0.00 | 0.00 |
| gdino_tiny | 60 | car | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 186.2 | 169.2 | 127.1 | 0.00 | 0.00 | 215 / 227 | 35 / 126 / 184 | 1 | 65 / 14 | 0.00 | 0.00 |
| gdino_tiny | 60 | car | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 188.8 | 173.2 | 131.5 | 0.00 | 0.00 | 208 / 223 | 40 / 125 / 185 | 1 | 63 / 14 | 0.00 | 0.00 |
| gdino_tiny | 60 | car | edge_a6000 | none | 2 | 1 | 1.00 | 177.7 | 156.1 | 114.0 | 0.00 | 0.00 | 180 / 190 | 35 / 124 / 179 | 1 | 67 / 18 | 0.00 | 0.00 |
| gdino_tiny | 20 | person | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 76.6 | 72.1 | 67.9 | 0.00 | 0.00 | 216 / 251 | 35 / 124 / 179 | 1 | 144 / 66 | 0.00 | 0.00 |
| gdino_tiny | 20 | person | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 162.3 | 157.4 | 153.0 | 0.00 | 0.00 | 199 / 213 | 34 / 124 / 177 | 1 | 73 / 33 | 0.00 | 1.00 |
| gdino_tiny | 20 | person | edge_a6000 | none | 2 | 1 | 1.00 | 53.0 | 48.6 | 45.2 | 0.00 | 0.00 | 176 / 184 | 33 / 124 / 176 | 0 | 147 / 91 | 0.00 | 0.00 |
| gdino_tiny | 30 | person | cloud_shared_a6000 | 5g | 2 | 1 | 1.00 | 173.0 | 163.2 | 152.8 | 0.00 | 0.00 | 213 / 289 | 35 / 124 / 179 | 1 | 62 / 20 | 0.00 | 1.00 |
| gdino_tiny | 30 | person | cloud_shared_a6000 | wifi | 2 | 1 | 1.00 | 208.3 | 199.4 | 188.4 | 0.00 | 0.00 | 206 / 214 | 41 / 125 / 185 | 1 | 44 / 12 | 0.00 | 1.00 |
| gdino_tiny | 30 | person | edge_a6000 | none | 2 | 1 | 1.00 | 174.0 | 162.6 | 152.0 | 0.00 | 0.00 | 182 / 198 | 35 / 124 / 181 | 1 | 60 / 24 | 0.00 | 1.00 |
| qwen3b_grounding | 40 | car | cloud_shared_a6000 | wifi | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2192 / 2252 | 10 / 2129 / 2162 | 23 | 1445 / 65 | 1.00 | - |
| qwen3b_grounding | 40 | car | edge_a6000 | none | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2165 / 2580 | 9 / 2128 / 2164 | 0 | 1444 / 65 | 1.00 | - |
| qwen3b_grounding | 20 | person | cloud_shared_a6000 | wifi | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2131 / 3333 | 10 / 2078 / 2106 | 3 | 297 / 17 | 0.00 | - |
| qwen3b_grounding | 20 | person | edge_a6000 | none | 2 | 1 | 0.00 | - | - | - | 1.00 | 1.00 | 2239 / 3225 | 8 / 2213 / 2238 | 1 | 299 / 17 | 0.00 | - |
