# SB paper cells: edge / cloud (wifi, 5g) on the A6000 vs real Orin

Conditions: dnn_era = fixed W=0.5 s, k=2 (earlier 3-rep runs; framing pickle unless stated); rate = time_window_rate (new default), JPEG q90. Means over reps; brake rx / stop over runs that braked; phantom A = braked runs whose firing set has a frame with no IoU>=0.3 GT match (analysis/phantom.py; n/a-braked shown as '-'; for decision-mode Qwen the box is synthetic full-frame, so a 'yes' is matched only when the box overlaps the GT: phantom for Qwen decision is not meaningful, treat as n/a). cloud = the same A6000 server behind the delay line. e2e p50 is the logged per-frame end-to-end (ms) for A6000 cells.

| rung | obstacle | mph | placement | condition | n | braked | brake rx (m) | stop (m) | collision | e2e p50 (ms) | phantom A | framing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yoloworld | car | 40 | cloud-5g | dnn_era | 3 | 3/3 | 133.1 | 115.6 | 0.00 | 69 | 0/3 | pickle |
| yoloworld | car | 40 | cloud-wifi | dnn_era | 3 | 3/3 | 140.1 | 122.7 | 0.00 | 55 | 0/3 | pickle |
| yoloworld | car | 40 | edge | dnn_era | 3 | 3/3 | 134.0 | 116.4 | 0.00 | 32 | 0/3 | pickle |
| yoloworld | car | 60 | cloud-5g | dnn_era | 3 | 3/3 | 128.5 | 86.6 | 0.00 | 71 | 0/3 | pickle |
| yoloworld | car | 60 | cloud-wifi | dnn_era | 3 | 3/3 | 134.5 | 92.7 | 0.00 | 58 | 0/3 | pickle |
| yoloworld | car | 60 | edge | dnn_era | 3 | 3/3 | 133.1 | 91.3 | 0.00 | 35 | 0/3 | pickle |
| yoloworld | person | 20 | cloud-5g | dnn_era | 3 | 3/3 | 40.0 | 36.2 | 0.00 | 67 | 1/3 | pickle |
| yoloworld | person | 20 | cloud-wifi | dnn_era | 3 | 3/3 | 42.6 | 38.6 | 0.00 | 54 | 1/3 | pickle |
| yoloworld | person | 20 | edge | dnn_era | 3 | 3/3 | 37.4 | 33.6 | 0.00 | 32 | 1/3 | pickle |
| yoloworld | person | 30 | cloud-5g | dnn_era | 3 | 3/3 | 35.5 | 26.0 | 0.00 | 67 | 0/3 | pickle |
| yoloworld | person | 30 | cloud-wifi | dnn_era | 3 | 3/3 | 33.1 | 23.6 | 0.00 | 54 | 0/3 | pickle |
| yoloworld | person | 30 | edge | dnn_era | 3 | 3/3 | 38.7 | 28.9 | 0.00 | 32 | 0/3 | pickle |
| gdino_tiny | car | 40 | cloud-5g | dnn_era | 3 | 3/3 | 165.7 | 148.4 | 0.00 | 218 | 0/3 | pickle |
| gdino_tiny | car | 40 | cloud-wifi | dnn_era | 3 | 3/3 | 181.4 | 164.0 | 0.00 | 202 | 1/3 | pickle |
| gdino_tiny | car | 40 | edge | dnn_era | 3 | 3/3 | 176.6 | 159.0 | 0.00 | 179 | 1/3 | pickle |
| gdino_tiny | car | 60 | cloud-5g | dnn_era | 3 | 3/3 | 183.3 | 141.4 | 0.00 | 219 | 0/3 | pickle |
| gdino_tiny | car | 60 | cloud-wifi | dnn_era | 3 | 3/3 | 170.9 | 141.0 | 0.00 | 243 | 0/3 | pickle |
| gdino_tiny | car | 60 | edge | dnn_era | 3 | 3/3 | 145.8 | 103.9 | 0.00 | 216 | 0/3 | pickle |
| gdino_tiny | person | 20 | cloud-5g | dnn_era | 3 | 3/3 | 91.4 | 87.4 | 0.00 | 259 | 1/3 | pickle |
| gdino_tiny | person | 20 | cloud-wifi | dnn_era | 3 | 3/3 | 131.8 | 127.7 | 0.00 | 239 | 3/3 | pickle |
| gdino_tiny | person | 20 | edge | dnn_era | 3 | 3/3 | 67.1 | 63.4 | 0.00 | 214 | 1/3 | pickle |
| gdino_tiny | person | 30 | cloud-5g | dnn_era | 3 | 3/3 | 122.4 | 112.2 | 0.00 | 221 | 2/3 | jpeg/pickle |
| gdino_tiny | person | 30 | cloud-wifi | dnn_era | 3 | 3/3 | 184.0 | 173.1 | 0.00 | 204 | 3/3 | pickle |
| gdino_tiny | person | 30 | edge | dnn_era | 6 | 6/6 | 130.9 | 120.4 | 0.00 | 183 | 5/6 | jpeg/pickle |
| gdino_tiny | person | 30 | edge | rate | 3 | 3/3 | 83.0 | 72.9 | 0.00 | 174 | 3/3 | jpeg |
| qwen7b_decision | car | 40 | edge | rate | 1 | 1/1 | 91.0 | 73.7 | 0.00 | 230 | 0/1 | jpeg |

## Real Orin (device tier), from the orin agent (read-only copies of orin_fm_sb.csv / orin_fm_rate.csv)

Per-frame e2e for Orin runs is MODEL-BASED (clocks not synchronised; runners/orin/clockfix.py): delay line + server total + transfer. These files aggregate over scenarios; see them for their cell definitions.

### orin_fm_sb

| rung | tier | n | braked | phantom | first_det_m | brake_rx_m | stop_m | collided | e2e_p50_ms | pre_p50 | model_p50 | total_p50 | sent | dropped | gpu_temp | power_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gdino_tiny | device_orin_real | 3 | 0.00 |  |  |  |  | 1.00 | 670.13 | 11.36 | 660.59 | 697.21 | 185.00 | 1325.00 | 57.40 | 36.22 |
| gdino_tiny | edge_a6000 | 2 | 1.00 |  | 183.17 | 173.69 | 156.28 | 0.00 | 180.89 | 34.69 | 126.06 | 180.48 | 18.50 | 54.50 |  |  |
| qwen3b_decision | device_orin_real | 3 | 0.00 |  |  |  |  | 1.00 | 502.52 | 42.31 | 461.99 | 525.33 | 177.67 | 917.33 | 59.68 | 43.92 |
| qwen3b_grounding | edge_a6000 | 1 | 0.00 |  |  |  |  | 1.00 | 2164.76 | 9.20 | 2127.56 | 2164.28 | 65.00 | 1444.00 |  |  |
| yoloworld | device_orin_real | 3 | 1.00 | 0.00 | 143.31 | 138.01 | 119.22 | 0.00 | 76.67 | 1.94 | 50.26 | 75.11 | 40.00 | 55.67 | 48.59 | 25.38 |
| yoloworld | edge_a6000 | 2 | 1.00 |  | 137.55 | 132.62 | 115.01 | 0.00 | 32.04 | 1.48 | 11.56 | 31.64 | 68.50 | 29.50 |  |  |

### orin_fm_rate

| rung | condition | n | braked | collided | first_trigger_m | brake_rx_m | stop_m | phantom | W_at_fire_s | W_max_s | server_total_p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gdino_tiny | fixed W=0.5 s | 3 | 0 | 3 |  |  |  | 0.00 |  |  | 697.21 |
| gdino_tiny | rate-aware | 3 | 3 | 0 | 181.26 | 159.67 | 142.31 | 0.00 | 0.75 | 0.76 | 608.00 |
| qwen3b_decision | fixed W=0.5 s | 3 | 0 | 3 |  |  |  | 0.00 |  |  | 525.33 |
| qwen3b_decision | rate-aware | 3 | 2 | 1 | 51.13 | 32.02 | 14.56 | 0.00 | 0.70 | 0.72 | 524.34 |

