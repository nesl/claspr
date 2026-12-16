# Server-time samples

`orin_yolo11m_server_time_ms.txt`: 90 values (ms), one per line. Source: Ch3
Class B results for YOLO11m on the Jetson AGX Orin (labelled `edge` in the
original folders), directory `carla_wrapper/test_edge_2/yolo11m_edge_*_latency_location_log.csv`.
Each value is `server_processing_time` of the brake-issuing row of one run (3 ego
vehicles x 20/40/60 mph x 10 reps, car obstacle). That field runs from frame
receipt (before unpickle) to just before the reply, so it includes the 13 ms
fixed sleep and the model call.

p10 70.3, p50 71.9, p90 75.9, p99 95.5, min 68.2, max 192.1 ms.

Use: `runners/model_server.py --pad-file` pads each processed frame's server time
up to a sample drawn from this list (seeded). Runs that use it are marked
`emulated: true` in `run_meta.json`. Real Orin measurements replace this later.

Only the brake-issuing frame's server time was logged in Ch3, so this is a
distribution over runs, not over frames.

## Real Orin measurements (2026-12-15, Jetson AGX Orin dev kit, L4T R36.5 / JetPack 6.x, MAXN, GPU 1300.5 MHz)

Files `orin_<rung>_ms.txt` (one value per line, ms). Source (except where stated): `runners/orin/profile_orin.py` on the Orin
(driver `runners/orin/run_one.sh`), batch 1, the same saved SB frames as the flash profiling
(cloud-none rep1 + device-none rep1, 40 mph car, screen2; 200 frames sampled evenly across both runs
after 10 warm-up calls). Raw data in `results/summaries/orin_profiling/` (see `docs/orin_bringup.md`).

What one value is: wall time of `backend.detect(frame)` for one 800x600 RGB frame already in memory,
CUDA-synchronised: preprocess (letterbox, host to device) + model + postprocess (NMS, boxes to python
floats). It does NOT include frame receipt/unpickle, the 13 ms fixed `server_extra_delay_ms` sleep, the
trigger logic or the reply. To use it where `model_server --pad-file` expects a whole server time
(receipt to reply, which includes the 13 ms sleep), add 13 ms plus about 1 to 2 ms for unpickle.
For VLM rungs the value is the whole request (prefill + decode). SimLingo files are the model call only
(no image preprocessing, which is about 22 ms on the A6000 CPU path).

| file | n | runtime / precision |
|---|---|---|
| `orin_yolo11m_trt_server_time_ms.txt` | 370 | REAL SERVER, 4 runs of `runners/orin/server_orin.py` (40 mph car, none, reps 1-4, first frame of each run dropped): per frame `total_ms - extra_ms` = t_start (frame decoded, after receive) to t_reply minus the 13 ms sleep; includes unpickle of the frame, ultralytics predict (TRT FP16 engine built on the Orin), box extraction, trigger update; excludes the 13 ms sleep and network. p50 18.4, p90 19.5, p99 20.5 ms. Add 13 ms for a with-sleep server time. |
| `orin_yolo11m_trt_ms.txt` | 200 | profiling harness (detect() only, same frames as flash): p50 11.7 ms; the server number above is higher by unpickle + box loop + trigger (about 7 ms) |
| `orin_yolo11n_trt_ms.txt` | 200 | same, YOLO11n |
| `orin_yolo11m_pt16_ms.txt`, `orin_yolo11m_pt32_ms.txt`, `orin_yolo11n_pt16_ms.txt` | 200 | PyTorch 2.11 fp16 / fp32 |
| `orin_yoloworld_x_ms.txt` | 200 | yolov8x-worldv2, PyTorch fp32 (ultralytics) |
| `orin_gdino_tiny_ms.txt` | 200 | HF transformers, fp32 |
| `orin_qwen3b_decision_ms.txt`, `orin_qwen3b_grounding_ms.txt` | 200 / 125 | Qwen2.5-VL-3B, vLLM 0.20, bf16, no quantisation |
| `orin_simlingo_actiononly_base_ms.txt`, `..._merge_sdpa_ms.txt` | 100 | SimLingo action-only, bf16, eager (base) / LoRA merged + sdpa |

`orin_yolo11m_server_time_ms.txt` (Ch3 samples, 72 ms) is unchanged. The real TensorRT FP16 number is far
lower (p50 about 12 ms without the sleep), so Ch3 Orin runs were either not TensorRT or ran a different
pipeline; do not mix the two files.

## Thor measurements (not yet available)

`thor_<rung>_ms.txt` (same format and meaning as `orin_<rung>_ms.txt`) are written by `deploy/thor/profile.sh` / `deploy/thor/make_summary.py` on a Jetson AGX Thor; none exist until the device is available. Engines are built on the Thor; the sidecar `.meta.json` records the TensorRT version. See `docs/thor_setup.md`.
