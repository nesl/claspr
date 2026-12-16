# Orin report

Access works (nesl@172.17.13.100 with flash's key). Everything below is measured on the real Jetson AGX Orin dev kit (L4T R36.5, JetPack 6.x, CUDA 12.6, TensorRT 10.3, power mode MAXN unchanged, GPU 1300.5 MHz). Details: docs/orin_bringup.md; tables: results/summaries/orin_profiling.md/.csv and orin_sb_device.md/.csv; latency samples: configs/latency/orin_*.txt (PROVENANCE.md).

## Offline profiling (same 248 frames as flash 4c, batch 1), total p50 / p95 / p99 in ms and Orin/flash p50 ratio

| rung | runtime | p50 / p95 / p99 | ratio |
|---|---|---|---|
| YOLO11n | TensorRT FP16 (engine built on Orin) | 7.9 / 8.9 / 9.1 | 1.4x |
| YOLO11m | TensorRT FP16 | 11.7 / 12.6 / 12.9 | 1.7x |
| YOLO11m | torch fp16 / fp32 | 29.2 / 28.0 | 4.2x / 4.0x |
| YOLO-World yolov8x-worldv2 | torch fp32 (x fits) | 44.0 / 45.5 / 45.6 | 3.3x |
| Grounding DINO tiny | HF fp32 | 590 / 594 / 598 | 3.6x |
| Qwen2.5-VL-3B decision | vLLM 0.20 bf16, no quantisation | 508 / 511 / 512 (TTFT 427 + decode 38) | 2.9x |
| Qwen2.5-VL-3B grounding | same | 10269 / 10275 / 10276 (TTFT 427 + decode 9800, 216 tokens) | 3.3x |
| SimLingo action-only (model call only) | torch 2.11 bf16 eager / merged LoRA + sdpa | 299 / 151 | 4.2x / 3.8x |

Power (rail sum, includes load phase) and GPU temperature: YOLO TRT 15 to 18 W and 46 C; YOLO-World 22 W / 53 C; GDINO, Qwen, SimLingo 30 to 41 W (max 43 to 53 W) / 54 to 62 C (max 65). Idle about 9.7 W / 42 C. No thermal throttling seen (GPU clock stayed 1300.5 MHz).

## Real Orin as the SB device tier (YOLO11m TRT on the Orin, CARLA + client on flash, 40 mph car, 5 reps)

| | real Orin TRT | padded emulation (72 ms) | cloud A6000 |
|---|---|---|---|
| e2e p50 (ms) | 33.2 | 72.8 | 31.9 |
| first detection / brake received / stop (m) | 94.3 / 90.0 / 72.0 | 91.8 / 83.9 / 65.8 | 99.3 / 92.9 / 75.1 |
| frames sent / dropped | 84 / 39 | 66 / 59 | 90 / 31 |

The Ch3 72 ms Orin samples are not reproduced by a TRT FP16 engine (about 18 ms server time without the 13 ms sleep); use configs/latency/orin_yolo11m_trt_server_time_ms.txt for device emulation. Other cells (60 mph car, 20 mph person, wifi, 5g) in orin_sb_device.md: no collision in 35 runs.

## Decisions, caveats, anomalies
* Orin root has only 2.3 GB free: no jetson-containers; the unmodified venv of another study (torch 2.11, vLLM 0.20) is used read-only with our pip --target libs; large weights are in RAM tmpfs that something else on the Orin wipes periodically (frames were moved to disk).
* GPU memory is not available from nvidia-smi on Jetson (torch peak and tegrastats RAM only). TRT engine sizes: n 8 MB, m 40 MB.
* Qwen grounding latency sample is 125 (not 200) frames (45 min per run on the Orin); SimLingo uses saved real model inputs (3 dumps) and excludes image preprocessing and torch.compile.
* Real SB runs were done without the A6000 lock (lead's instruction; inference on the Orin). e2e on these runs is model-based (clocks not synchronised); the client-clock trigger e2e (about 33 ms) agrees.
* YOLO11n TRT detections match flash on 88 % of boxes, YOLO11m TRT 96 % (FP16, static letterbox); torch and YOLO-World match 99 to 100 %.
* Not done: SimLingo closed-loop on the Orin, torch.compile on the Orin, jetson-containers images, TensorRT for YOLO-World / other rungs, Qwen quantisation (AWQ/GGUF) runs.
* Phantom-brake metric: not computed by me (run dirs contain the standard files, including frames for the 40 mph car none cell with --save-frames in results/real_screen/frames).

## Night addendum (12-15/16)

- Idle baseline (10 min, 1 s): 9.61 W rail sum; active power per rung in orin_idle_power.md.
- Class A device tier (yolo11n and yolo11m TRT FP16 built on the Orin at 480x640, JPEG over the real link, 5 reps each, label eq): columns device_yolo11n / device_yolo11m in class_a_results.md. YOLO11n first detection 36.9 m vs 54-57 m for cloud/edge (recall problem at range); YOLO11m 44.8 m.
- Qwen2.5-VL-3B decision cells on the real Orin (5 reps, rate-aware default trigger and the dnn_era 40 mph car cell): orin_qwen3b_cells.md. With about 525 ms per frame the brake fires in 2/5 (car 40 mph), 3/5 (car 60 mph), 0/5 (person 20/30 mph) runs; collisions 3-5/5 in every cell.

## Orphan tegrastats incident (12-15)

**What.** The persistent YOLO11m TRT service (runners/orin/service.py, port 10500) started one `tegrastats --interval 200` per client connection and ended it with `terminate()`, which did not kill it. About 105 orphaned tegrastats processes (about 60 writing run_0002/server.tegra, about 44 run_0003/server.tegra, 1 run_0004) were found at 23:05, writing 200 ms samples into the same files (1.6 GB + 0.6 GB) until the Orin root disk reached 100 %. Fixed: all killed, files truncated (first 2 MB kept), tegrastats now runs under `timeout -s KILL 1800` in its own process group that is SIGKILLed when the connection ends (<= 3 MB per connection; tested with 3 connections, 0 leftovers).

**When.** Not exactly reconstructible (start times of the killed processes were not logged). Evidence: the kept head of run_0002/server.tegra starts at 13:58:15 with 2-3 samples per second (i.e. orphans from the 13:58 service restart for the SD batch on); the orphan PIDs (2105470 to 2137766) span about 15:00 to 20:15 by PID rate; a connection storm of 57 connect/disconnects at 1 per second at 19:54:46-19:55:42 (run_0004 to run_0060 directories) came from a client probing the port. So orphans existed from about 14:00 and grew to about 105 by 20:15, i.e. during: the SD timed batches (14:03-14:31, up to a few orphans), the SD sweep (15:00-20:16, 34 always_device episodes), Class A device (15:26-16:04, uses its own sa_det_server, which had the same terminate() pattern but is restarted per run), the Qwen3B cells (16:10-18:06, qwen3b_decision service, same pattern but per-block restarts). cc/VLA blocks overlapping 15:00-23:05 also ran with the orphans present. The Orin FM runs of 12:15-13:57 and the profiling/idle numbers of the morning pre-date the leak.

**Measured effect.** (1) One tegrastats process costs 0.04 CPU-s per 10 s (0.4 % of one core, measured now): 105 orphans = about 0.4 core of 12 (about 3.5 % of the CPU) while sampling, GPU not used. (2) Latency drift, SD sweep: yolo11m@device_orin actual_ms p50 across the 17 wifi / 17 5g always_device episodes (15:25 to 20:13, orphan count rising): 91.1 to 90.4 ms (wifi, first 3 vs last 3 episodes, slope +0.18 ms/h) and 91.6 to 90.0 ms (5g, +0.01 ms/h); min-max 89.8-101.5 ms. Qwen3B decision server total p50: 525.3 ms in the FM runs before the leak (12:30) vs 524.8 (first 5) and 526.0 (last 5) of the 35 cells (523-533 ms range, 16:10-18:06). (3) Idle power: baseline 9.61 W (14:53, orphans of the SD service restart already running; note svc stop does not kill them) vs 9.63-9.72 W in the morning profiling captures (no orphans): within 0.1 W; VDD_CPU_CV 1.60 W idle vs 1.59-1.61 W in the SD episodes.

**Verdict: negligible.** No latency drift, no power offset above measurement noise, no cell needs to be repeated. Caveats: the exact orphan count over time was not recorded; the .tegra files of run_0002/run_0003 contained interleaved samples from several writers (means unaffected, sample counts and any time-window slicing of those two files are); the mean of the SD power proxy was computed from other run dirs' files (run_0001) that had a single writer. Safeguard in place; df / is 2.1 GB free.
