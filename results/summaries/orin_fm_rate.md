# Real Orin FM rungs: fixed W=0.5 s vs rate-aware trigger (time_window_rate)

Same setup as orin_fm_sb.md (40 mph car, audi.tt, no network, latest_only, 10 fps, warm-up 10, k=2, 3 reps, 150 s cap, real Orin via runners/orin/service.py). Fixed = label fm1 (pickle+zlib framing); rate-aware = label fm1_rate (`--trigger time_window_rate`, W = max(0.5 s, 1.2*(k-1)*p90 inter-result interval), JPEG framing q90). W columns: mean W at the firing frame and max W seen (floor 0.5 s for the first 5 results). Distances in m before the obstacle (first_trigger = bumper gap at the earliest firing frame). Phantom (analysis/phantom.py, rule A; sum over braked runs): for Qwen decision the detection is a synthetic full-frame box so the IoU rule is meaningless; phantom there uses GT visibility of the firing frames (runners/orin/phantom_offline.py; IoU-rule value is in orin_fm_rate_runs.csv). Per-run rows: orin_fm_rate_runs.csv.

| rung            | condition     |   n |   braked |   collided |   first_trigger_m |   brake_rx_m |   stop_m |   phantom |   W_at_fire_s |   W_max_s |   server_total_p50_ms |
|:----------------|:--------------|----:|---------:|-----------:|------------------:|-------------:|---------:|----------:|--------------:|----------:|----------------------:|
| gdino_tiny      | fixed W=0.5 s |   3 |        0 |          3 |             nan   |        nan   |    nan   |       0.0 |         nan   |     nan   |                 697.2 |
| gdino_tiny      | rate-aware    |   3 |        3 |          0 |             181.3 |        159.7 |    142.3 |       0.0 |           0.8 |       0.8 |                 608.0 |
| qwen3b_decision | fixed W=0.5 s |   3 |        0 |          3 |             nan   |        nan   |    nan   |       0.0 |         nan   |     nan   |                 525.3 |
| qwen3b_decision | rate-aware    |   3 |        2 |          1 |              51.1 |         32.0 |     14.6 |       0.0 |           0.7 |       0.7 |                 524.3 |

Reading: with W = 0.75 s (Grounding DINO) Grounding DINO now brakes in 3/3 runs, first trigger 171-195 m, brake received 150-173 m, stop 133-156 m before the obstacle, no collision (fixed W: 0/3, 3 collisions). Qwen decision (W = 0.70 s) brakes in 2/3 runs (first trigger 41 and 61 m, brake rx 23 and 41 m, final stop 5.5 and 23.7 m from the obstacle, no collision); rep 3 never got two "yes" frames within 0.7 s and collided. No phantom brakes in either condition (the firing frames show the true obstacle). The p90 inter-result interval is measured at the server from the update() call times, so W adapts to the Orin's own rate (0.70-0.76 s).

## JPEG vs pickle+zlib, YOLO11m TRT on the Orin (60 frames, 800x600, server total = unpack + 13 ms parity sleep + inference)

| framing | wire bytes p50 | client encode p50 | round trip p50 | server total p50 |
|---|---|---|---|---|
| pickle+zlib | 597 kB | 69-81 ms | 33.3-33.7 ms | 32.0-32.1 ms |
| JPEG q90 | 72 kB | 4.3-4.7 ms | 31.9-32.2 ms | 30.9-31.2 ms |

JPEG cuts the frame 8x and the client encode 15x, and lowers the server total by about 1 ms (JPEG decode is cheaper than zlib inflate + unpickle). Raw: results/orin_framing_bench.txt (two repeats each, alternating).
