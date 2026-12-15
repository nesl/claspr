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
