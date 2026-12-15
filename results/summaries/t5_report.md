# T5 report: SimLingo feasibility

Built: env `claspr-simlingo` (py3.8.18, carla 0.9.15, torch 2.2.0+cu121, transformers 4.46.3, peft 0.13.2);
clone at third_party/simlingo (git-ignored, not committed); checkpoint and InternVL2-1B downloaded;
harness scripts in runners/simlingo/ (patch_evaluator.py, run_route.sh); proposal in docs/simlingo_integration.md.

Result: SimLingo drove one Bench2Drive route end to end against CARLA 0.9.15.

| Item | Value |
|---|---|
| Route | bench2drive_146 (24211), Town01, DynamicObjectCrossing_1, 132 m |
| Driving score | 100.0 (route completion 100, penalty 1.0, no collisions) |
| Steps | 367 at 20 Hz sim (18.4 s game, 390 s wall, ratio 0.047) |
| Model call per step | mean 987 ms, p50 962, p90 1260, p99 1510, max 1661 (A6000, bf16) |
| Preprocess per step | mean 28 ms, p50 22 ms (CPU) |
| GPU memory (peak torch alloc) | 2.1 GB |
| Disk used | ckpt 2.6 GB + InternVL2-1B 1.8 GB + env (several GB) |

Decisions: used the Bench2Drive evaluator patched to attach to the existing docker CARLA (port 2400) rather than the tarball; skipped flash-attn (no nvcc; runs without it); skipped optimiser shards of the checkpoint; AdditionalMaps not downloaded (Town01 needs none).
Anomalies: sim/wall 0.047 is expected (synchronous world waits for a 1 s model call); latency is no-KV-cache decode so it varies 0.5 to 1.7 s with text length; agent.destroy() raises a harmless config error after results are written; GPU lock queue wait was long (about 15 min).
Not done: per-stage split (prefill/decode/head), text output logging, SB/SC scenario runs (out of scope: proposal only).
Questions: (1) accept a synchronous-world evaluation for SimLingo, or free-running with stale plans? (2) allow a KV-cached decode variant? (3) licence check before sharing weights.

## Follow-up: sync vs async, text vs action-only vs KV cache (route bench2drive_146, Town01)

Model latency per plan on the A6000 (ms; sync = 1 run, async = 3 runs pooled; stage split embed/prefill/decode/head with CUDA sync):

| variant | mode | model mean/p50/p90/p99 | embed | prefill | decode | head | tokens |
|---|---|---|---|---|---|---|---|
| V1 text | sync | 979/959/1242/1501 | 37 | 39 | 864 | 39 | 24.5 |
| V1 text + KV | sync | 569/546/724/819 | 36 | 37 | 460 | 36 | 23.6 |
| V2 action-only | sync | 75/72/85/93 | 36 | 0 | 0 | 38 | 0 |
| V1 text | async | 947/930/1220/1354 | 86 | 56 | 766 | 39 | 21.7 |
| V1 text + KV | async | 656/639/859/946 | 71 | 58 | 491 | 36 | 20.6 |
| V2 action-only | async | 124/122/140/159 | 67 | 0 | 0 | 56 | 0 |

Closed loop (DS / route completion; async = emulated asynchronous world, 20 Hz wall-clock paced, latest-only plans, last control held):

| variant | sync | async rep1 / rep2 / rep3 | plan age at actuation (async, mean) |
|---|---|---|---|
| V1 text | 100 / 100 | 10.3 / 3.3 / 1.8 | 1.4 to 1.6 s (28 to 33 frames) |
| V1 text + KV | 100 / 100 | 16.8 / 30.5 / 18.7 | 1.0 to 1.1 s (20 to 23 frames) |
| V2 action-only | 100 / 100 | 57.6 / 66.7 / 18.7 | 0.25 s (5 frames) |

Flags: SL_LANG=0 skips text decode; SL_COT=0 uses prompt "Predict the waypoints." (use_cot=False); SL_KV=1 cached decode; SL_ASYNC=1 async mode. The repo's predict_language=False path is broken at inference (TypeError), not used.
34 ms source: LinkVLA paper (arXiv 2603.01441) Table 2, H20 GPU, one trajectory per frame, CoT cost omitted; not in the SimLingo paper/README. Gap: text decode explains 88% of our 979 ms; action-only leaves 75 vs 34 ms (about 2x, launch-bound eager PyTorch, unmerged LoRA, no FlashAttention, GPU/CPU; untested). Details in docs/simlingo_integration.md sections 9 to 12.
Anomalies: CARLA container 2400 died during the matrix (two runs timed out after 600 s; relaunched and re-ran rep 3); async model calls are slower than sync (GIL/CPU contention); async rep spread is large. Plan-age/stale emulation keeps CARLA in sync mode paced at wall clock.
Scripts: runners/simlingo/{patch_variants.py,run_matrix.sh,table.py,summarize.py}.
