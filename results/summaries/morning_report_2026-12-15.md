# Morning report, 2026-12-15 (overnight run 20:33 to 02:45 PST; all tracks finished early)

Everything is on `main` (linear history except two merge commits made before the single-branch rule). Detailed per-track reports: `results/summaries/t1_report.md` to `t6_feasibility_notes.md`.

## 1. Status per track
- **T1 Class B (1a, 1b, 1c): done.** Time-based trigger, send policies, warm-up, pedestrian obstacle, NetWaggle-format delay line, collision metrics and frame dump are built. 1b re-run under the new trigger. The 120-run screen finished with 120 ok and 0 failed.
- **T2 Class A: done.** 5 reps each for cloud (YOLO11x) and edge (YOLO11l TensorRT FP16 on the A6000, TRT 10.3.0). The device tier is a TODO in `SA.yaml`.
- **T3 Class C: done (port), open question on leader behaviour.** 48 runs (3 reps each) of the Ch3 pipeline on CARLA 0.9.15. Mixed placements got only bring-up runs. No wifi/5g traces.
- **T4 FM rungs and offline profiling: partial.** All detector and VLM wrappers work and are profiled. Qwen2.5-VL-7B and Grounding DINO base were skipped (disk floor).
- **T5 SimLingo: done.** Drives a Bench2Drive route in its own harness (DS 100 sync). Sync, async and latency variants measured. Integration proposal written, nothing integrated.
- **T6 feasibility notes: done** (`t6_feasibility_notes.md`). AlpaSim dropped (needs driver R580+), Alpamayo no work, Epona skipped (disk).

## 2. Tables

### 1b: device YOLO11m padded to Orin samples, 40 mph, car, 10 fps, warm-up 10, 5 reps
| policy | trigger | e2e p50/p90 (ms) | dropped / sent | age at actuation (ms) | first det (m) | brake rx (m) | stop (m) |
|---|---|---|---|---|---|---|---|
| latest_only | time_window k=3 W=0.3 s | 73 / 74 | 58 / 72 | 180 | 85.7 | 77.5 | 60.1 |
| fifo_all | time_window | 102 / 162 | 10 / 105 | 191 | 90.6 | 83.3 | 64.0 |
| latest_only | frames_3 | 73 / 74 | 58 / 70 | 196 | 90.7 | 81.6 | 63.7 |

(First, pre-trigger-change run, frames_3: latest_only age 214 ms vs fifo_all 168 ms; see section 4.)

### 1c screen (audi.tt, latest_only, time_window, 5 reps; full table `screen_stage1.md`)
| obstacle, mph | config | first det (m) | brake rx (m) | stop (m) | e2e p50/p90 (ms) | collision rate |
|---|---|---|---|---|---|---|
| car 40 | device | 91.8 | 83.9 | 65.8 | 73 / 77 | 0 |
| car 40 | cloud/none | 99.3 | 92.9 | 75.1 | 32 / 36 | 0 |
| car 40 | cloud/wifi | 97.1 | 89.8 | 71.8 | 55 / 60 | 0 |
| car 40 | cloud/5g | 103.6 | 95.5 | 77.8 | 69 / 132 | 0 |
| car 60 | device | 88.3 | 76.5 | 34.2 | 73 / 78 | 0 |
| car 60 | cloud/none | 96.3 | 88.3 | 45.9 | 30 / 32 | 0 |
| car 60 | cloud/wifi | 94.3 | 83.5 | 41.1 | 53 / 57 | 0 |
| car 60 | cloud/5g | 86.5 | 74.2 | 33.0 | 67 / 135 | 0.2 |
| person 20 | device | 25.4 | 21.6 | 17.3 | 72 / 76 | 0 |
| person 20 | cloud/5g | 22.7 | 19.2 | 14.9 | 66 / 113 | 0 (1 unsafe stop) |
| person 40 | device | 24.4 | 16.8 | -0.7 | 73 / 76 | 0.8 |
| person 40 | cloud/none | 24.1 | 19.0 | 1.3 | 30 / 31 | 0.8 |
| person 40 | cloud/5g | 22.2 | 15.0 | -2.6 | 67 / 117 | 1.0 |
| person 60 | all configs | 22 to 24 | 10 to 16 | about -26 (passed obstacle) | | 1.0 |

Cloud detects cars earlier (97 to 105 m vs 88 to 94 m) and brakes 6 to 12 m earlier than the padded device in 8 of 9 speed x network cells. The exception is 60 mph over 5g. Pedestrians are detected at only 22 to 27 m with both models, so pedestrian runs cannot separate placements above 20 mph.

### Class A (Town02 road 12, 5 reps per tier, `class_a_results.md`)
| tier | first det (m) | confirmed (m) | speed MAE (m/s) | e2e mean (ms) |
|---|---|---|---|---|
| cloud YOLO11x .pt | 56.2 +/- 3.9 | 53.3 +/- 3.5 | 0.33 | 24.7 |
| edge YOLO11l TRT FP16 | 51.8 +/- 5.0 | 45.2 +/- 2.3 | 0.21 | 18.1 |
| device YOLO11n | TODO (needs Orin profiling) | | | |

Speed enforced to 10 m/s within 0.05 m/s mean. Speed error below 20 m is 1.1 (cloud) and 0.5 m/s (edge), from depth outliers. The thesis expectation of edge about 38 m is not reproduced: detection range is limited by target pixel size (about 6 px wide at 140 m).

### Class C (SORT+PID+YOLOv8x, 3 reps, `class_c_results.md`)
| leader | placement | settled bumper gap (m) | mean / max abs jerk (m/s^3) | perception error (m) | capture-to-actuation p50 (ms) |
|---|---|---|---|---|---|
| static | device/device (emulated) | 3.25 | 2.97 / 161 | -2.29 | 357 |
| static | cloud/cloud | 2.88 | 3.59 / 218 | -2.30 | 347 |
| moving 15 m/s | device/device (emulated) | 115.9 | 14.0 / 228 | -3.45 | 338 |
| moving 15 m/s | cloud/cloud | 118.9 | 12.7 / 210 | -2.41 | 246 |

Neither mode reproduces Ch3's steady 20 to 22 m centre-to-centre gap. The moving leader outruns the ego (target 10 m/s). MPC overshoots to contact on the static leader. The -2.3 m perception error matches Ch3's stored 2.26 to 2.44 m and is a rear-face vs centre geometric offset. sim/wall 0.997 to 0.999 in all runs.

### 4c offline profiling (A6000, batch 1, 800x600, screen2 frames of the 40 mph car runs; `profiling_rungs.md`)
| rung | total p50 / p99 (ms) | first-trigger dist cloud-run / device-run (m) |
|---|---|---|
| YOLO11m | 7.0 / 8.2 | 85.8 / 87.9 |
| YOLO11x | 11.9 / 16.3 | 90.8 / 93.0 |
| YOLO-World v8x | 13.5 / 14.4 | 142.9 / 133.5 |
| Grounding DINO tiny | 162.1 / 175.4 | 157.6 / 160.6 |
| DETR R50 | 54.3 / 59.7 | 79.6 / 84.5 |
| Qwen2.5-VL-3B decision | 174.0 / 208.4 | never |
| Qwen2.5-VL-3B grounding | 3085 / 3215 | 96.5 / 106.5 |

Qwen grounding: TTFT 151 ms plus decode about 2.9 s (about 212 tokens). Peak torch memory: YOLO11m 0.19 GB to Grounding DINO 1.8 GB; Qwen 3B uses about 13.8 GB in nvidia-smi at gpu_memory_utilization 0.30.

### SimLingo (route bench2drive_146, Town01, A6000)
| variant | model call per plan mean / p90, sync (ms) | async mean / p90 (ms) | sync DS | async DS (3 reps) | async plan age |
|---|---|---|---|---|---|
| V1 text | 979 / 1242 | 947 / 1220 | 100 | 10.3 / 3.3 / 1.8 | 1.4 to 1.6 s |
| V1 + KV cache | 569 / 724 | 656 / 859 | 100 | 16.8 / 30.5 / 18.7 | 1.0 to 1.1 s |
| V2 action-only | 75 / 85 | 124 / 140 | 100 | 57.6 / 66.7 / 18.7 | about 0.25 s |

The "34 ms/step" figure is from the LinkVLA paper (arXiv 2603.01441, Table 2): H20 GPU, one trajectory per frame, chain-of-thought cost omitted. It is not from the SimLingo paper. Our gap: text decode is 88% of 979 ms and KV cache recovers about 42%. The remaining 75 ms vs 34 ms (about 2x) is unmeasured (hypotheses: eager PyTorch launch overhead, unmerged LoRA, no FlashAttention-2, GPU).

## 3. Decisions made overnight (rationale in `docs/internal/overnight_log.md`, gitignored)
1. Worked on a branch first (brief conflict), then moved to `main` per your instruction; overnight branch deleted from the remote.
2. `claspr-core` = symlink to the existing env (saves 8 GB).
3. All GPU compute under `/tmp/claspr_a6000.lock`, per run.
4. Obstacle not destroyed on brake; collision = sensor event OR footprint overlap (CARLA raises no event for physics-off actors).
5. Time-window trigger (k=3, W=0.3 s on capture wall time) is the default; `frames_3` kept for Ch3 parity.
6. Class A geometry kept as proposed (Town02 road 12); no depth-outlier rejection; frames sent as BGR.
7. Class C: `stop_for_vehicles=True` (Ch3 params had False and the ego then drives into a static leader); added a static-leader mode; MPC short-spline IndexError handled as brake 0.5; vendored Ch3 modules.
8. T4 removed "output [] if none" from the Qwen grounding prompt (it answered [] on every frame); capped output at 256 tokens.
9. Skipped Qwen 7B, Grounding DINO base, and Epona because of the 40 GB disk floor.
10. Left the stray packages T2 installed in `~/.local/lib/python3.10` (no-delete rule).

## 4. Anomalies
- **latest_only vs fifo_all frame age (your item 3).** Under latest_only the newest frame waits at the client until the previous reply returns: 107 to 123 ms of the age, plus 72 ms service. fifo_all sends right after capture (69 ms hold) but frames queue at the server (queue wait p90 193 ms) and the reply is picked up late (35 ms). The original 214 vs 168 ms difference flipped to 180 vs 191 ms in a different set of 5 runs, so the structure is robust, the ordering is not. Detail: `policy_frame_age_explained.md`.
- **Time-window trigger delays braking under latest_only.** At about 7 fps send rate, three hits within 0.3 s need a closely spaced pair; brake received 77.5 m vs 81.6 m under frames_3 in 1b (about 4 m later). Over the whole screen no consistent effect (stop distance moved -9 to +3 m, similar to run-to-run spread).
- The ego speed gap versus the original Ch3 run, CLASPR first detection 5 to 6 m shorter than the original, and device e2e vs Ch3's stored 0.35 s are still unexplained (accepted for E0).
- Disk fell about 9 GB in one hour around 22:30 to 23:30 without an obvious cause from our tracks (flash `pylot2` container writable layer is 35 GB, not ours). Free space sat at 40 to 42 GB all night.
- Stray pip packages (numpy 2.2.6, sympy 1.14.0, onnxruntime-gpu 1.23.2) in `~/.local/lib/python3.10`; this breaks `claspr-det` unless run with `PYTHONNOUSERSITE=1`.
- T2's first TensorRT build ran on the 3090 Ti (ultralytics overrides `CUDA_VISIBLE_DEVICES` from `device=`), rebuilt on the A6000 with `device=1`.
- SimLingo async runs slower than sync (cause not isolated); CARLA 2400 died once mid-matrix and was relaunched.
- T4 frames end at about 68 m (brake stops capture), so no close-range distance bins; detection rates for DETR/YOLO11 are low overall.
- Merge conflicts in `docs/log_schema.md` (appended sections from several tracks) resolved keeping both sides.

## 5. Questions for you, ranked
1. Class C reference leader behaviour: 15 m/s moving (gap diverges; ego target is 10 m/s) or the apparent Ch3 behaviour (slow or static)? Settling it needs a CARLA 0.9.10.1 test.
2. Time-window trigger: keep W=0.3 s (brakes ~4 m later under latest_only) or loosen W / use a frame-count-aware window?
3. SimLingo default variant for placement experiments: action-only (about 100 ms with preprocessing) or commentary (about 1 s)? And do you want the LoRA-merge / torch.compile test and a pipelined-plan variant?
4. Disk: 40 GB free is the floor. Can we free space (old images, the flash `pylot2` 35 GB layer, 2.5 TB in root-only locations) to allow Qwen 7B, Grounding DINO base and Epona?
5. Pedestrian scenario cannot separate placements above 20 mph (detection range 22 to 27 m). Change speeds/geometry or drop it from the screen?
6. Class A geometry sign-off and whether to add outlier rejection to the near-range speed estimator.
7. Remove the stray packages in `~/.local/lib/python3.10`?
8. Class C: keep `stop_for_vehicles=True` as default? Add a gap controller later? Keep zlib frame compression (about 95 ms) for parity or move it off the critical path?
9. Licence check before sharing SimLingo weights or repo (nothing from the repo is committed).

## 6. Disk and GPU state
At 06:34 PST (no jobs running since 01:43, all CARLA containers removed): `/` 40 GB free of 3.7 TB (99% used); RTX 3090 Ti 207 MiB used of 24564; RTX A6000 11 MiB used of 49140; only the flash `pylot2` container is running (not ours, untouched). The branch worktrees `~/claspr-wt/t1..t5` and `~/claspr_hf` (9.7 GB), `~/claspr_models` (3.1 GB) and the conda envs `claspr-det`, `claspr-vlm`, `claspr-simlingo` (about 20 GB total) are ours and can be removed once the results are accepted.
