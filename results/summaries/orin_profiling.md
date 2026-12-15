# Jetson AGX Orin offline rung profiling (batch 1)

Orin: AGX Orin dev kit, L4T R36.5 (JetPack 6.x), CUDA 12.6, TensorRT 10.3.0.30, power mode MAXN (nvpmodel -q, unchanged), GPU 1300.5 MHz (devfreq min=max), CPU schedutil 2.2 GHz. Setup and runtimes: docs/orin_bringup.md. Flash reference = A6000 numbers of results/summaries/profiling_rungs.md (YOLO11n measured the same way for this comparison).
Same frames as flash 4c (screen2 cloud-none rep1 + device-none rep1, 40 mph car, 248 frames), 200-frame latency sample after 10 warm-up calls (Qwen grounding: 125 samples, stride 2, 3 warm-up; SimLingo: 100 calls on 3 saved real inputs, model call only).
Total = wall time of detect(): preprocess + model + postprocess (VLM: TTFT = prefill and decode of vLLM stepping). Runtimes: YOLO TRT = TensorRT FP16 engine built on the Orin (static 640); YOLO torch fp16/fp32; YOLO-World yolov8x-worldv2 fp32 (x fits and runs); GDINO tiny fp32; Qwen2.5-VL-3B vLLM 0.20 bf16, no quantisation (enforce_eager off; identical numbers with eager); SimLingo action-only bf16 (eager, LoRA unmerged = flash baseline 72 ms; merged + sdpa = flash 39.7 ms), no torch.compile.
GPU memory: nvidia-smi does not report on Jetson; gpu_mem_torch_peak_mb is torch allocation (TRT engines not included); tegrastats RAM used (unified memory, system-wide) is in the last table (loaded minus idle). VLM RAM delta about 16 to 19 GB.
Power is the sum of the tegrastats rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0; means include the model-load phase. Idle (10 s before each run): about 9.7 W, GPU 42 C.
Detection parity with flash on 248 frames (match = IoU>=0.5, same class, conf>0.3): YOLO11m torch fp32 99.4 %, fp16 99.4 %, TRT FP16 96.0 % (mean conf diff 0.06; static letterbox vs rectangular inference), YOLO11n TRT 88 %, YOLO-World 100 %, GDINO 96 %, Qwen decision same yes/no on 98 % of frames.
Raw per-rung files: results/summaries/orin_profiling/<rung>/. Latency samples: configs/latency/orin_*.txt (PROVENANCE.md).
# Jetson AGX Orin profiling (batch 1, same saved frames as flash 4c)


## Latency (ms) from the 200-frame sample after warm-up

| rung                           |   n_lat |   total_p50_ms |   total_p95_ms |   total_p99_ms |   pre_p50_ms |   model_p50_ms |   post_p50_ms |   prefill_ttft_p50_ms |   decode_p50_ms |   out_tokens_mean |   gpu_mem_torch_peak_mb |
|:-------------------------------|--------:|---------------:|---------------:|---------------:|-------------:|---------------:|--------------:|----------------------:|----------------:|------------------:|------------------------:|
| gdino_tiny                     |     200 |          590.0 |          593.8 |          598.5 |          8.4 |          579.1 |           2.2 |                 nan   |           nan   |             nan   |                  1762.3 |
| qwen3b_decision                |     200 |          508.3 |          511.1 |          512.0 |         42.5 |          nan   |         nan   |                 426.6 |            38.2 |               2.0 |                 15577.6 |
| qwen3b_grounding               |     125 |        10269.3 |        10274.6 |        10275.9 |         42.3 |          nan   |         nan   |                 426.6 |          9800.2 |             213.6 |                  7695.7 |
| yolo11m_pt16                   |     200 |           29.2 |           30.0 |           30.1 |          1.8 |           24.1 |           2.7 |                 nan   |           nan   |             nan   |                   109.0 |
| yolo11m_pt32                   |     200 |           28.0 |           28.6 |           28.8 |          1.9 |           22.9 |           2.6 |                 nan   |           nan   |             nan   |                   185.2 |
| yolo11m_trt                    |     200 |           11.7 |           12.6 |           12.9 |          2.0 |            6.1 |           3.0 |                 nan   |           nan   |             nan   |                    20.0 |
| yolo11n_pt16                   |     200 |           23.8 |           24.6 |           24.9 |          1.9 |           18.7 |           2.7 |                 nan   |           nan   |             nan   |                    50.6 |
| yolo11n_trt                    |     200 |            7.9 |            8.9 |            9.1 |          2.0 |            2.4 |           3.0 |                 nan   |           nan   |             nan   |                    20.0 |
| yoloworld_x                    |     200 |           44.0 |           45.5 |           45.6 |          1.9 |           40.2 |           1.3 |                 nan   |           nan   |             nan   |                   994.8 |
| simlingo_actiononly_base       |     100 |          299.3 |          299.8 |          299.8 |        nan   |          nan   |         nan   |                 nan   |           nan   |             nan   |                  2085.8 |
| simlingo_actiononly_merge_sdpa |     100 |          151.0 |          151.3 |          151.5 |        nan   |          nan   |         nan   |                 nan   |           nan   |             nan   |                  2018.7 |

## Flash (A6000) versus Orin, p50 ratio

| rung                           | flash_ref                 |   flash_total_p50_ms |   total_p50_ms |   ratio_p50_orin_over_flash |   flash_total_p95_ms |   total_p95_ms |
|:-------------------------------|:--------------------------|---------------------:|---------------:|----------------------------:|---------------------:|---------------:|
| gdino_tiny                     | gdino_tiny                |                162.1 |          590.0 |                         3.6 |                168.7 |          593.8 |
| qwen3b_decision                | qwen3b_decision           |                174.0 |          508.3 |                         2.9 |                192.7 |          511.1 |
| qwen3b_grounding               | qwen3b_grounding          |               3084.8 |        10269.3 |                         3.3 |               3202.0 |        10274.6 |
| yolo11m_pt16                   | yolo11m                   |                  7.0 |           29.2 |                         4.2 |                  7.2 |           30.0 |
| yolo11m_pt32                   | yolo11m                   |                  7.0 |           28.0 |                         4.0 |                  7.2 |           28.6 |
| yolo11m_trt                    | yolo11m                   |                  7.0 |           11.7 |                         1.7 |                  7.2 |           12.6 |
| yolo11n_pt16                   | yolo11n_pt32              |                  5.8 |           23.8 |                         4.1 |                  6.5 |           24.6 |
| yolo11n_trt                    | yolo11n_pt32              |                  5.8 |            7.9 |                         1.4 |                  6.5 |            8.9 |
| yoloworld_x                    | yoloworld                 |                 13.5 |           44.0 |                         3.3 |                 13.9 |           45.5 |
| simlingo_actiononly_base       | simlingo bench base       |                 72.1 |          299.3 |                         4.2 |                 72.5 |          299.8 |
| simlingo_actiononly_merge_sdpa | simlingo bench merge_sdpa |                 39.7 |          151.0 |                         3.8 |                 40.3 |          151.3 |

## Thermals, power, clocks during each timed run (tegrastats 200 ms; idle = 10 s before the run)

| rung                           |   gpu_temp_mean_c |   gpu_temp_max_c |   cpu_temp_mean_c |   cpu_temp_max_c |   power_sum_mean_w |   power_sum_max_w |   idle_power_sum_mean_w |   gr3d_mean_pct |   gpu_mhz |   ram_used_mean_mb |   ram_used_idle_mb |
|:-------------------------------|------------------:|-----------------:|------------------:|-----------------:|-------------------:|------------------:|------------------------:|----------------:|----------:|-------------------:|-------------------:|
| gdino_tiny                     |              57.5 |             62.3 |              58.0 |             62.4 |               39.5 |              43.0 |                     9.7 |            88.2 |    1300.5 |            13619.9 |            10328.2 |
| qwen3b_decision                |              60.2 |             67.2 |              61.8 |             66.9 |               39.4 |              53.5 |                     9.8 |            66.4 |    1300.5 |            26805.7 |            10336.6 |
| qwen3b_grounding               |              60.5 |             65.8 |              62.8 |             65.8 |               40.5 |              52.2 |                     9.7 |            93.3 |    1300.5 |            22225.8 |            10360.5 |
| yolo11m_pt16                   |              46.1 |             47.2 |              50.4 |             51.0 |               17.8 |              20.3 |                     9.7 |            21.3 |    1300.5 |            11414.5 |            10333.5 |
| yolo11m_pt32                   |              47.1 |             48.6 |              50.9 |             51.7 |               21.5 |              25.5 |                     9.7 |            32.5 |    1300.5 |            11413.4 |            10348.5 |
| yolo11m_trt                    |              46.5 |             47.9 |              50.8 |             51.2 |               17.5 |              20.7 |                     9.7 |            16.6 |    1300.5 |            11096.1 |            10327.8 |
| yolo11n_pt16                   |              45.4 |             45.9 |              50.3 |             51.1 |               13.4 |              14.8 |                     9.6 |             7.5 |    1300.5 |            11326.2 |            10327.5 |
| yolo11n_trt                    |              46.2 |             47.7 |              51.2 |             52.6 |               14.7 |              21.7 |                    12.9 |            13.7 |    1300.5 |            11791.7 |            12000.9 |
| yoloworld_x                    |              52.9 |             57.3 |              56.3 |             58.2 |               22.1 |              37.2 |                     9.7 |            29.6 |    1300.5 |            11981.3 |            10326.6 |
| simlingo_actiononly_base       |              54.1 |             60.4 |              56.0 |             59.8 |               33.0 |              46.3 |                   nan   |            63.1 |    1300.5 |              nan   |              nan   |
| simlingo_actiononly_merge_sdpa |              53.6 |             59.4 |              55.8 |             57.9 |               29.7 |              48.4 |                   nan   |            43.9 |    1300.5 |              nan   |              nan   |
