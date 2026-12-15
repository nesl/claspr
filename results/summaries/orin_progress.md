# Orin profiling progress (living file)

Last update: 12:25 PST (ALL DONE; see orin_report.md, orin_profiling.md, orin_sb_device.md). Orin: AGX Orin dev kit, L4T R36.5 (JetPack 6.x), CUDA 12.6, TensorRT 10.3, power mode MAXN (not changed), GPU clock pinned 1300.5 MHz. Details: docs/orin_bringup.md.

## Per rung (same 248 saved frames as flash 4c; latency sample = 200 frames, batch 1; ms)

| rung | status | total p50 / p95 / p99 | pre / model / post (p50) | peak mem | GPU temp mean/max | power mean/max (W, rail sum) |
|---|---|---|---|---|---|---|
| YOLO11n TRT FP16 | done | 7.9 / 8.9 / 9.1 | 2.0 / 2.4 / 3.0 | engine 8 MB | 46 / 48 | 14.7 / 21.7 |
| YOLO11m TRT FP16 | done | 11.7 / 12.6 / 12.9 | 2.0 / 6.1 / 3.0 | engine 40 MB | 46.5 / 47.9 | 17.5 / 20.7 |
| YOLO11n torch fp16 | done | 23.8 / 24.6 / 24.9 | 1.9 / 18.7 / 2.7 | torch 51 MB | 45 / 46 | 13.4 / 14.8 |
| YOLO11m torch fp16 / fp32 | done | 29.2 / 30.0 / 30.1 and 28.0 / 28.6 / 28.8 | 1.8 / 24.1 / 2.7 | 109 / 185 MB | 46 / 47 | 17.8 / 21.5 |
| YOLO-World x (v8x-worldv2, fp32) | done | 44.0 / 45.5 / 45.6 | 1.9 / 40.2 / 1.3 | 995 MB | 52.9 / 57.3 | 22.1 / 37.2 |
| Grounding DINO tiny (fp32) | done | 590 / 594 / 598 | 8.4 / 579 / 2.2 | 1.76 GB | 57.5 / 62.3 | 39.5 / 43.0 |
| Qwen2.5-VL-3B decision (vLLM bf16) | done | 508 / 511 / 512 | TTFT 427 + decode 38 (2 tokens) | RAM used +16.5 GB | 60 / 67 | 39.4 / 53.5 |
| Qwen2.5-VL-3B grounding (vLLM bf16) | done (125 samples: 10269 / 10275 / 10276, TTFT 427, decode 9800, 216 tokens) | | | RAM used +19.5 GB | 62 / 65 | 40.6 / 51.3 |
| SimLingo action-only, model call (bf16 eager) | done | 299 / 300 / 300 (embed 153, head 146) | n/a | 2.09 GB torch peak | 54 / 60 | 33 / 46 |
| SimLingo action-only, LoRA merged + sdpa | done | 151 / 151 / 151.5 | n/a | 2.02 GB | 54 / 59 | 30 / 48 |

Flash/Orin p50 ratio (Orin slower): YOLO11n TRT 1.4x, YOLO11m TRT 1.7x (torch 4x), YOLO-World 3.3x, GDINO 3.6x, Qwen decision 2.9x, Qwen grounding 3.3x, SimLingo 4.2x (base) / 3.8x (merged+sdpa). Idle module power about 9.7 W, idle GPU temp about 42 C. Power means include the model-load phase.
Parity vs flash detections (248 frames): YOLO11m torch 99.4% matched, TRT 96.0% (conf diff 0.06), GDINO 96%, YOLO-World 100%.

## Real Orin as the device tier (YOLO11m TRT server on the Orin, CARLA + client on flash, 40 mph car, none network, same screen2 settings, 4 reps)

Done. Orin real vs padded emulation (screen_stage1, device/none, 5 reps):

| | real Orin TRT (n=4) | padded emulation (72 ms) | cloud A6000 none (yolo11x) |
|---|---|---|---|
| e2e p50 (ms) | 33.1 | 72.8 | 31.9 |
| server total p50 (ms, incl. 13 ms sleep) | 31.4 (infer 11.2) | about 72 | n/a |
| first detection (m) | 93.2 | 91.8 | 99.3 |
| brake received (m) | 86.8 | 83.9 | 92.9 |
| stop distance (m) | 69.3 | 65.8 | 75.1 |
| frames sent / dropped | 93.5 / 33.5 | 66 / 59 | 90 / 31 |
| collisions | 0 of 4 | 0 of 5 | 0 of 5 |

The real TensorRT Orin is about as fast as the cloud A6000 server; the Ch3 72 ms Orin samples are not reproduced by an FP16 TRT engine. (Orin clock is not synchronised with flash: per-frame e2e was recomputed from server receive-to-reply time plus the measured network part; the trigger e2e 33.4 ms uses only the client clock.)

## Blocked / caveats
* Storage: Orin / has 2.3 GB free (57 GB eMMC, no other disk): no jetson-containers image; used the existing unmodified venv of another study read-only plus our pip --target libs. Large weights live in RAM tmpfs (/dev/shm, /run/user/1000), which something else on the Orin wipes periodically (re-fetch script runners/orin/fetch_models.sh).
* GPU memory is not reported by nvidia-smi on Jetson; torch peak / tegrastats RAM delta used.
* Real run was done without the flash A6000 lock (lock queue 8+ deep; lead said not needed).

## Real-Orin screen (35 runs, 0 failures)
Done: 40/60 mph car, 20 mph person (none), 40 mph car wifi and 5g, 5 reps each; table in orin_sb_device.md.

## Remaining (was)
Qwen grounding 200-sample re-run (ETA 12:05), then final tables (results/summaries/orin_profiling.md/.csv), configs/latency files (written for all rungs; grounding file to be replaced by the 200-sample one), orin_report.md. ETA all: 12:30.
