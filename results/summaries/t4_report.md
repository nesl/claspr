# T4 report: foundation-model rungs and offline profiling

## Built
- Envs: claspr-det (py3.10, torch 2.5.1+cu121, ultralytics 8.3.253, transformers 4.49, timm, CLIP; created with `PYTHONNOUSERSITE=1` required, since ~/.local site-packages conflict), claspr-vlm (conda clone of vllm_calib2, vllm 0.8.5, 8.1 GB; run in-process with VLLM_ENABLE_V1_MULTIPROCESSING=0).
- Weights: yolov8x-worldv2 (~/claspr_models), grounding-dino-tiny, detr-resnet-50, Qwen2.5-VL-3B-Instruct (HF_HOME=/home/pragya/claspr_hf).
- runners/fm/backends.py (registry: yolo11m, yolo11x, yoloworld, gdino_tiny, gdino_base, detr, qwen3b|7b_grounding|decision; detect(frame)->(dets, timing)), runners/fm/server.py (same wire protocol/CLI as model_server.py plus --trigger time_window|frames_3 --k --window-s; server_frames.csv adds preprocess_ms, model_ms, postprocess_ms, prefill_ms, decode_ms, out_tokens; trigger recorded in server_meta.json). Uses shared runners/trigger.py (time_window k=3, W=0.3 s on capture timestamp).
- Decision mode plugs in as one synthetic full-frame box (class car, conf 1.0, centre x = W/2 = 400, inside ROI 300-500) on 'yes'; 'no' = no detection.
- analysis/profiling/run_profile.py (one model per lock hold) and analyze.py; tests/test_fm_backends.py (CPU, synthetic frames). Server end-to-end checked on CPU with yolo11m on real frames (acks, brake after 3 windowed hits).
- Outputs: results/summaries/profiling_rungs.{md,csv}, results/summaries/profiling/*.png, raw per-frame data in results/summaries/profiling/raw/.

## Key numbers (A6000, batch 1, 800x600; total latency ms p50/p95/p99; screen2 frames, rerun)
| rung | total p50/p95/p99 | preprocess p50 | model p50 | GPU torch peak MB | det rate (visible) | first-trigger dist m (k=3, W=0.3 s) cloud/device | first det / 3 consecutive (cloud/device) |
|---|---|---|---|---|---|---|---|
| YOLO11m | 7.0/7.2/8.2 | 1.2 | 4.7 | 185 | 0.2 | 85.8/87.9 | 89.5/91.3 ; 89.5/91.3 |
| YOLO11x | 11.9/12.4/16.3 | 1.2 | 9.5 | 392 | 0.2 | 90.8/93.0 | 94.7/108.2 ; 94.7/96.3 |
| YOLO-World v8x | 13.5/13.9/14.4 | 1.2 | 11.3 | 994 | 0.4 | 142.9/133.5 | 146.6/136.9 ; same |
| Grounding DINO tiny | 162.1/168.7/175.4 | 32.3 | 129 | 1761 | 0.5 | 157.6/160.6 | 220.9/220.9 ; 160.2/163.9 |
| DETR R50 | 54.3/56.3/59.7 | 32.1 | 21.6 | 409 | 0.1 | 79.6/84.5 | 139.3/89.6 ; 82.4/69.2 |
| Qwen2.5-VL-3B decision | 174.0/192.7/208.4 | 8.2 | TTFT 151.4 + decode 12.4 (2 tokens) | 13.8 GB used (0.30 cfg) | about 0 | never (yes on a few frames only) | 75.6/84.5 ; never |
| Qwen2.5-VL-3B grounding | 3085/3202/3215 | 7.4 | TTFT 150.7 + decode 2929 (212 tokens) | same | 0.3 | 96.5/106.5 | 114.2/114.9 ; 100.2/109.9 |

Frames still stop at about 68 m (camera-to-obstacle 220.9 m at start to 67.6 m at the last frame), so there are no bins below about 65 m and no frames where the car is close. Weaker detectors (DETR, YOLO11) therefore show low overall detection rates; compare first-detection/first-trigger distances.

## Caveats and anomalies
- Profiled on T1 screen2 frames (rep1 cloud none and device none); they still stop at about 68 m.
- Qwen 3B grounding prompt originally included "output [] if none", which made it answer [] on every frame; removed. It hallucinated repeated boxes (256-token cap, mean 212 tokens, so about 3 s per frame). Decision prompt says no on almost everything, since the vehicle is tiny at these ranges; 3B grounding is slow (about 2.3 s) because of verbose output.
- DETR/Qwen preprocess is CPU-bound (HF image processor 33 ms).
- gpu_used for Qwen is dominated by vLLM preallocation (gpu_memory_utilization 0.30).
- Qwen2.5-VL-7B and Grounding DINO base: SKIPPED (7B needs 16.6 GB; only about 51 GB free vs the 40 GB floor).
- No servers were run under CARLA; only offline and CPU end-to-end checks.

## Unfinished / questions
1. Nothing pending on profiling; frames with the obstacle closer than 68 m would be needed for close-range accuracy.
2. Decide whether 7B is needed (needs about 17 GB disk).
3. Whether to cap Qwen grounding at fewer tokens or use a prompt with single-object output.
