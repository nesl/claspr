# SL report (SimLingo): async slowdown, faster action-only model, 34 ms gap

All on route bench2drive_146 (Town01), RTX A6000, bf16, default variant action-only (SL_LANG=0 SL_COT=0). Details: docs/simlingo_integration.md sections 13 to 15.

## (a) Why async was slower than sync
Cause: the harness started a new OS thread for every plan. Each new thread pays per-thread CUDA library setup (cuDNN handle 30 to 52 ms measured; first model call in a fresh thread 91 to 111 ms versus 72 ms; 200 ms versus 77 ms in a loaded microbenchmark). A persistent worker thread removes it.

| run | model wall ms | model thread CPU ms |
|---|---|---|
| sync | 75.9 | 75.7 |
| async, thread per plan | 190.1 | 93.5 |
| async, persistent worker | 77.4 | 75.8 |

Secondary: GIL contention from Python work in the same process (+14 ms at 15 ms of GIL work per 50 ms tick, +35 ms at 30 ms; zero when the load is in a separate process); in the real harness the main thread uses about 4 ms CPU per tick so it does not show (persistent worker = sync within 2 %). Not factors: GPU clocks/power state during idle waits (1800 to 1890 MHz, P-state 2, even with 500 ms idle gaps), torch thread count, GIL switch interval, CPU affinity. Pinned memory not tested.

## (b) Faster model call (sync, route 146, DS 100 in every variant)
| variant | model_ms mean / p50 / p90 / p99 | embed | head |
|---|---|---|---|
| baseline eager, LoRA unmerged | 75.9 / 71.9 / 86.7 / 100.5 | 36.0 | 39.8 |
| + LoRA merged | 60.0 / 58.4 / 63.4 / 71.6 | 36.4 | 23.5 |
| sdpa attention only | 54.8 / 51.9 / 65.8 / 73.1 | 22.4 | 32.2 |
| merged + compile (ViT, whole LLM) | 47.4 / 47.3 / 48.6 / 55.1 | 31.1 | 16.2 |
| merged + compile reduce-overhead | 47.0 / 46.1 / 47.4 / 48.2 | 30.7 | 16.1 |
| merged + sdpa + compile (ViT, LLM layers) | 34.7 / 33.0 / 40.0 / 42.8 | 20.0 | 14.5 |

Output check against the unmodified model on 3 saved inputs: bf16-level differences (speed waypoints up to 0.13 to 1.0 m at the far end, route 0.01 to 0.03 m; sdpa alone already differs by 0.09 to 0.36 and 0.03 to 0.04).

Async closed loop (20 Hz paced world, latest-only plans, last control held), action-only:
| worker / model | model ms | plan age mean (frames) | DS per rep |
|---|---|---|---|
| thread per plan, eager | 124 to 190 | 250 to 345 ms (5 to 7) | 57.6 / 66.7 / 18.7 (earlier), 33.6 |
| persistent, eager | 77 | 168 ms (2.7) | 100 / 100 / 100 |
| persistent, merged + sdpa + compile | 36 | 123 ms (2.5) | 100 / 100 / 100 |

## (c) The 34 ms gap
LinkVLA (arXiv 2603.01441) Table 2, H20 GPU, one trajectory per frame, CoT excluded. Same engineering on the A6000 (action-only, merged LoRA, sdpa, compile) gives 34.7 ms, so the gap to the action-only eager 75.9 ms is software (16 ms LoRA, 20 ms attention, 5 ms compile), not the GPU class. With commentary the model remains about 1 s (text decode 88 %).

## Files
runners/simlingo/: patch_sl2.py to patch_sl9.py (variants and instrumentation), bench_hook.py, run_cfg.sh, sl_table.py, age_stats.py; paths default to /home/pragya/claspr/third_party/simlingo. Run outputs in results/sl (git-ignored).

## Decisions / anomalies
- Compile whole-LLM with sdpa fails (transformers sdpa mask check under dynamo); layers are compiled instead.
- Compile warm-up 45 to 65 s once per process, done before the route.
- Async still uses an emulated asynchronous world (synchronous CARLA ticks paced at 20 Hz wall clock).
- Only route 146 tested; accuracy under merge/compile on other routes untested.

## Open
- Preprocessing (about 23 ms CPU: JPEG round trip, tiling) is now the largest single stage after the model; moving it to the GPU or a second process is untested.
- Text variants (V1) were not re-measured with the faster model.

## Update: default build and commentary (text) ablation
Default build (runners/simlingo/run_cfg.sh): action-only, merged LoRA, sdpa, layer-wise compile, warm-up 8, persistent worker. Text variant measured once with the same build (route 146, A6000):

| variant | mode | model ms mean/p50/p90/p99 | embed | prefill | decode | head | tokens | DS (RC) | plan age |
|---|---|---|---|---|---|---|---|---|---|
| action-only | sync | 34.7 / 33.0 / 40.0 / 42.8 | 20.0 | 0 | 0 | 14.5 | 0 | 100 (100) | n/a |
| action-only | async x3 | 36.4 to 38.3 mean | 20 | 0 | 0 | 16 | 0 | 100 / 100 / 100 | 123 ms |
| text | sync | 389.5 / 380.3 / 497.3 / 537.7 | 20.5 | 15.8 | 339.0 | 14.2 | 24.1 | 100 (100) | n/a |
| text + KV | sync | 411.5 / 388.9 / 535.9 / 621.5 | 20.1 | 21.8 | 352.0 | 17.5 | 24.0 | 100 (100) | n/a |
| text | async | 387.4 / 378.9 / 501.4 / 540.0 | 20.3 | 16.4 | 335.4 | 15.2 | 22.7 | 5.0 (24.3) | 653 ms |
| text + KV | async | 505.8 / 511.9 / 613.9 / 697.1 | 19.9 | 23.8 | 440.7 | 21.3 | 25.6 | 15.8 (28.8) | 831 ms |

Text decode is about 14 ms per token in this build (35 ms eager). KV cache gives no gain with layer-wise compile (dispatch bound; 175 s compile warm-up). Text is 11x slower than action-only and fails in the async world (one run each).
