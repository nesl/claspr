# T4 report: foundation-model rungs and offline profiling

## Built
- Envs: claspr-det (py3.10, torch 2.5.1+cu121, ultralytics 8.3.253, transformers 4.49, timm, CLIP; created with `PYTHONNOUSERSITE=1` required, since ~/.local site-packages conflict), claspr-vlm (conda clone of vllm_calib2, vllm 0.8.5, 8.1 GB; run in-process with VLLM_ENABLE_V1_MULTIPROCESSING=0).
- Weights: yolov8x-worldv2 (~/claspr_models), grounding-dino-tiny, detr-resnet-50, Qwen2.5-VL-3B-Instruct (HF_HOME=/home/pragya/claspr_hf).
- runners/fm/backends.py (registry: yolo11m, yolo11x, yoloworld, gdino_tiny, gdino_base, detr, qwen3b|7b_grounding|decision; detect(frame)->(dets, timing)), runners/fm/server.py (same wire protocol/CLI as model_server.py plus --trigger time_window|frames_3 --k --window-s; server_frames.csv adds preprocess_ms, model_ms, postprocess_ms, prefill_ms, decode_ms, out_tokens; trigger recorded in server_meta.json). Uses shared runners/trigger.py (time_window k=3, W=0.3 s on capture timestamp).
- Decision mode plugs in as one synthetic full-frame box (class car, conf 1.0, centre x = W/2 = 400, inside ROI 300-500) on 'yes'; 'no' = no detection.
- analysis/profiling/run_profile.py (one model per lock hold) and analyze.py; tests/test_fm_backends.py (CPU, synthetic frames). Server end-to-end checked on CPU with yolo11m on real frames (acks, brake after 3 windowed hits).
- Outputs: results/summaries/profiling_rungs.{md,csv}, results/summaries/profiling/*.png, raw per-frame data in results/summaries/profiling/raw/.

## Key numbers (A6000, batch 1, 800x600; total latency ms p50/p95/p99)
| rung | total p50/p95/p99 | preprocess p50 | model/TTFT+decode p50 | GPU torch peak MB | first-trigger dist (m) cloud/device |
|---|---|---|---|---|---|
| YOLO11m | 7.0/7.8/9.7 | 1.2 | 4.7 | 185 | 86.6/79.2 |
| YOLO11x | 11.9/12.3/12.5 | 1.2 | 9.5 | 392 | 91.9/89.4 |
| YOLO-World v8x | 13.5/13.9/14.2 | 1.2 | 11.3 | 994 | 135.7/128.3 |
| Grounding DINO tiny | 161.5/165.6/172.0 | 32.9 | 127.9 | 1761 | 173.1/178.9 |
| DETR R50 | 55.0/56.9/61.4 | 32.8 | 21.6 | 409 | nan/62.5 |
| Qwen2.5-VL-3B decision | 173.8/189.2/211.7 | 8.0 | TTFT 151.8 + decode 12.4 (2 tokens) | 13.8 GB used (0.30 cfg) | never (yes only at 1 frame) |
| Qwen2.5-VL-3B grounding | 2259/3246/3278 | 8.1 | TTFT 152.6 + decode 2092 (about 200 tokens) | same | 111.0/109.6 |

Detection rate on visible GT frames (IoU>=0.3, all frames, distances roughly 55-220 m): YOLO11m 0.18, YOLO11x 0.23, YOLO-World 0.41, GDINO-tiny 0.60, DETR 0.05, Qwen grounding 0.3, Qwen decision about 0.

## Caveats and anomalies
- Profiled on T1 screening frames (runs end at 60-70 m); rerun on the final rep1 frames is a single command (`profile_all.sh` equivalent: run_profile with --runs cloud=DIR device=DIR, then analyze).
- Qwen 3B grounding prompt originally included "output [] if none", which made it answer [] on every frame; removed. It hallucinated repeated boxes (up to 256-token cap, 16 truncated). Decision prompt says no on almost everything, since the vehicle is tiny at these ranges; 3B grounding is slow (about 2.3 s) because of verbose output.
- DETR/Qwen preprocess is CPU-bound (HF image processor 33 ms).
- gpu_used for Qwen is dominated by vLLM preallocation (gpu_memory_utilization 0.30).
- Qwen2.5-VL-7B and Grounding DINO base: SKIPPED (7B needs 16.6 GB; only about 51 GB free vs the 40 GB floor).
- No servers were run under CARLA; only offline and CPU end-to-end checks.

## Unfinished / questions
1. Rerun profiling on the final T1 rep1 frames when available (same commands, about 40 min under the lock for all rungs, mostly Qwen grounding).
2. Decide whether 7B is needed (needs about 17 GB disk).
3. Whether to cap Qwen grounding at fewer tokens or use a prompt with single-object output.
