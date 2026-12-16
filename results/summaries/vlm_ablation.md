# VLM efficiency ablation (offline profiling, batch 1)

Tiers: `orin` = real Jetson AGX Orin (MAXN, unchanged; run 2026-12-15/16 night in lock-bounded blocks of at most 3 min); `a6000_edge` = the same cells on the A6000 (`analysis/vlm_ablation/run_a6000.sh`, priority 7, vLLM 0.8.5 enforce_eager, gpu_memory_utilization 0.45 (3B) / 0.70 (7B)), run 2026-12-16 05:45 to 06:47 and stopped at 06:30 (no new cell started after): 20 of the 63 queued cells finished, see the end of this file. Raw per-frame results are kept outside git (`/mnt/ssd/claspr/vlm_raw/orin`); the full table is `vlm_ablation.csv` (one row per tier x model x mode x pixels x roi x precision), plots in `vlm_ablation_figs/`.

## Protocol

* Frame sets (ground truth from the saved CARLA dumps, no new CARLA runs):
  * **sb** (248 frames): SB screen2 cloud-none rep1 + device-none rep1, 40 mph car, camera-to-lead distance 221 to 68 m (800x600). GT = projected box, IoU >= 0.3 = detection (VLM conf fixed 1.0), first-detection distance, FP/frame = target-class boxes with IoU < 0.1. Every frame contains the lead car, so a yes/no decision cannot expose an "always yes" model (no negative frames exist in this set: stated limitation).
  * **sc** (262 frames): the saved `video.mp4` of four SC runs (moving/static x cc/dd, sort_pid_yolov8x r0), 960x512, every 5th tick (5 fps); the 30-px HUD strip that prints the true gap is blacked out. GT = `bumper_gap` of `ticks.csv` (4 to 123 m). DNN-pipeline action label per frame from the logged control: `brake > 0.1` -> brake; `throttle > 0.4` (and no brake) -> accelerate; otherwise hold. In these runs the label is brake 220 / accelerate 42 / hold 0 (the ego car stops early), so the agreement numbers are dominated by "brake".
  * **sa** (130 frames): SA cloud rep1 `server_detections/*.jpg` (800x600), GT = `dist_surface` (8.8 to 137.9 m). 34 of the frames carry the YOLO overlay (green box + label) where YOLO detected; `mae_m_overlay / mae_m_no_overlay` separate them.
* Single pass per cell over all frames of its set (batch 1, `analysis/vlm_ablation/run_cell.py`); latency statistics (p50/p90/p95/p99) are taken from 200 evenly spaced calls of that pass (all calls if fewer) after 2 warm-up calls per block (the earlier protocol used a second pass; per-call latency here is constant to within a few percent, see p99/p50). The model is reloaded for every block (<= 3 min of Orin time per lock hold), results resume across blocks.
* Latency split: pre = image crop/resize + processor + tokenisation, prefill = time to first output token (TTFT), decode = rest, total = wall time of `detect()`. Qwen2.5-VL through vLLM 0.20 (enforce_eager, as in the earlier Orin rung runs, gpu_memory_utilization 0.30 for 3B, 0.35 for 7B AWQ); every other model through HF transformers 5.20 (`generate`, greedy, TTFT by a stopping-criteria hook). `ram_delta_mb` = system RAM used after load minus before (unified memory; for vLLM it is dominated by the pre-allocated KV-cache pool = gpu_memory_utilization, NOT by the weights; weights: 3B bf16 7.5 GB, 3B AWQ 3.2 GB, 7B AWQ 6.9 GB), `torch_peak_mb` = torch allocation peak.
* Boxes of resized/cropped inputs are mapped back to full-frame coordinates. Qwen2.5-VL: absolute pixels of the image given to the model (resized to a multiple of 28 by us); Qwen3-VL and InternVL: 0-1000 relative; SmolVLM: heuristic; Florence-2: `<loc>` tokens via the processor. NOTE: the earlier wrappers (`runners/fm/backends.py`) use Qwen boxes unscaled (800x600 -> 812x588, up to 2 % error); the ablation maps them exactly.
* Axes: model (Qwen2.5-VL 3B/7B, Qwen3-VL-2B, Florence-2 base/large (`florence-community` transformers port of the microsoft weights, because the microsoft remote code does not load on current transformers), InternVL3-1B-hf (InternVL2-1B is remote code only), SmolVLM-256M/500M, Moondream2 (A6000 only)); output mode; image tokens (max_pixels 480000 / 240000 / 120000 after the crop) and ROI; precision bf16 vs AWQ int4 (Qwen2.5-VL, vLLM; needs `compressed-tensors` + `loguru`, installed with `pip --target` in `~/claspr_vlm/pylibs`, 3 MB).
* ROI = fixed crop (200,85)-(600,285) of the 800x600 frame (`road`), optionally upscaled 2x (`road2x`, 800x400). Derivation: the union of all 248 screen2 GT boxes is x 378..429, y 176..194 (68 to 221 m); the crop is that union padded to a 400x200 window centred on it (>= 170 px lateral and >= 80 px vertical margin). It is tuned on the same scenario (straight road, lead car in lane), so it measures what a road-ahead prior can buy, not a generalising result. Output boxes are mapped back by offset + scale.

## Output policy (constrained decoding), prompts

Decision/perception modes use constrained decoding and a hard `max_tokens`: vLLM `GuidedDecodingParams`/`StructuredOutputsParams` (choice / regex); for transformers models a `prefix_allowed_tokens_fn` (token trie for the choices; digit/dot-token prefix check against `^\d{1,3}(\.\d?)?$`). Not available for Florence-2 and Moondream (no free-text head): N/A. Full grounding (up to 256 tokens, the existing prompt) is retired from control and kept only as the long-output reference (`grounding_long`).

| mode | constraint | max_tokens | prompt (user turn, one image) |
|---|---|---|---|
| sb_decision | choice {yes,no} | 2 | `Is there a car, truck, pedestrian or cyclist anywhere ahead on the road in front of the camera, even far away? Answer with exactly one word: yes or no.` |
| sc_perception | regex `^\d{1,3}(\.\d)?$` | 6 | `This is the forward-facing camera image of a car that is following a lead vehicle on the road ahead. Estimate the distance in metres from the camera to the rear of the lead vehicle. Answer with only the number of metres (at most one decimal), nothing else.` |
| sc_decision | choice {brake,hold,accelerate} | 2 | `This is the forward-facing camera image of a car that is following a lead vehicle on the road ahead. Choose the longitudinal action for the following car: brake if the lead vehicle is close or slowing down, hold if the gap is appropriate and the current speed should be kept, accelerate if the gap to the lead vehicle is large. Answer with exactly one word: brake, hold or accelerate.` |
| sa_perception | regex `^\d{1,3}(\.\d)?$` | 6 | `This is the forward-facing camera image of a car driving on a road. Estimate the distance in metres from the camera to the nearest vehicle ahead on the road. Answer with only the number of metres (at most one decimal), nothing else.` |
| grounding_compact | none (prompt only) | 24 | `Output only the bounding box of the closest car, truck, motorcycle, bicycle or person ahead as [x1,y1,x2,y2] in pixels.` (0-1000 variant for Qwen3-VL; InternVL: its native `<ref>` grounding prompt; Florence-2: `<CAPTION_TO_PHRASE_GROUNDING>car`, first box) |
| grounding_long | none | 256 | the existing `GROUNDING_PROMPT` (all five classes, JSON); Florence-2 `<OD>` |

No system prompt. The camera context is only what the prompt says (forward-facing camera; no FOV or mounting height is given). The numeric modes always return a number (the regex forbids "none"): when no lead vehicle exists the model is forced to guess; a live loop must gate it with a detector or the decision mode.
Compact grounding prompt v1 contained "Output [] if there is none"; Qwen answered `[]` for every frame (the failure already noted in `backends.py`), so it was dropped (v2) and the cells were re-run; v1 results are not used.

### How the outputs would plug into the control loops (design; not implemented in the live code)
* **SB decision**: `yes` = the existing synthetic full-frame box (centre inside the ROI 300-500) feeding the consecutive-hit / time-window trigger; `no` resets it. Unchanged (`QwenVLBackend(mode='decision')`), now with guided choice.
* **SC perception**: the returned metres replace the depth-box estimate of the gap (`perceived_dist` in `ticks.csv`, the input of the PID/MPC gap controller in `runners/sc/pipeline.py`); the frame capture time is the sample time, so the controller sees a delayed measurement exactly like the detector path.
* **SC decision**: direct actuation map brake -> brake 0.6, throttle 0; hold -> keep current speed (speed-hold throttle, brake 0); accelerate -> throttle ramp of +0.2 per control tick up to 0.6. Would be applied in place of the PID output in `runners/sc/pipeline.py`.
* **SA perception**: distance per frame; relative speed from successive estimates, `v_rel = (d_k - d_{k-1}) / (t_k - t_{k-1})` with the frame capture timestamps (smooth with a short moving average because the quantised 0.1 m estimates are noisy).

## Results per mode (key columns; all columns in vlm_ablation.csv)

Latencies in ms (Orin, batch 1): total p50/p90/p95/p99, pre = crop/resize/processor, prefill = TTFT, decode = rest; pixels = max pixels after the crop; `n` = frames scored (partial cells stopped early are marked in status).

### sb_decision, tier a6000_edge

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | det_rate | recall_60_100m | recall_100_140m | recall_140_180m | recall_180_225m | first_det_dist_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen25vl_3b | awq | 120000 | none | complete | 248 | 63.92 | 64.36 | 64.67 | 66.63 | 5.13 | 45.53 | 13.22 | 2.00 | 0.00 | 1808 | 0.06 | 0.26 | 0.00 | 0.00 | 0.00 | 74/77 |
| qwen25vl_3b | awq | 240000 | none | complete | 248 | 95.44 | 96.69 | 97.71 | 98.38 | 6.29 | 75.84 | 13.26 | 2.00 | 0.00 | 2266 | 0.03 | 0.15 | 0.00 | 0.00 | 0.00 | 74/75 |
| qwen25vl_3b | awq | 480000 | none | complete | 248 | 159 | 160 | 161 | 161 | 8.86 | 137 | 13.23 | 2.00 | 0.00 | 2288 | 0.04 | 0.17 | 0.00 | 0.00 | 0.00 | 76/85 |
| qwen25vl_3b | awq | 480000 | road | complete | 248 | 53.84 | 54.43 | 54.65 | 57.08 | 3.28 | 37.35 | 13.16 | 2.00 | 0.00 | 1897 | 0.06 | 0.23 | 0.04 | 0.02 | 0.00 | 147/100 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 248 | 153 | 154 | 155 | 155 | 9.27 | 131 | 13.00 | 2.00 | 0.00 | 2106 | 0.02 | 0.11 | 0.00 | 0.00 | 0.00 | 77/85 |
| qwen25vl_7b | awq | 480000 | none | complete | 248 | 213 | 215 | 216 | 216 | 8.73 | 193 | 11.73 | 2.00 | 0.00 | 2013 | 0.19 | 0.87 | 0.00 | 0.00 | 0.00 | 96/95 |
| qwen25vl_7b | bf16 | 480000 | none | complete | 248 | 209 | 211 | 212 | 213 | 9.05 | 175 | 24.66 | 2.00 | 0.00 | 1788 | 0.20 | 0.89 | 0.04 | 0.00 | 0.00 | 121/95 |


### sc_perception, tier a6000_edge

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | mae_m | bias_m | p90_abs_err_m | within20pct | mae_0_10m | mae_10_25m | mae_25_50m | mae_50_100m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen25vl_7b | bf16 | 480000 | none | complete | 262 | 291 | 311 | 312 | 314 | 9.11 | 179 | 97.92 | 5.49 | 0.00 | 1945 | 30.52 | 26.93 | 94.64 | 0.14 | 22.44 | 80.19 | 67.38 | 29.40 |


### grounding_compact, tier a6000_edge

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | det_rate | mean_iou | fp_per_frame | first_det_dist_m | recall_60_100m | recall_140_180m | recall_180_225m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen25vl_3b | awq | 120000 | none | complete | 248 | 255 | 345 | 347 | 349 | 5.08 | 44.27 | 206 | 17.79 | 0.00 | 1872 | 0.24 | 0.14 | 0.74 | 111/110 | 0.91 | 0.00 | 0.00 |
| qwen25vl_3b | awq | 240000 | none | complete | 248 | 297 | 374 | 375 | 376 | 6.01 | 74.41 | 216 | 18.67 | 0.00 | 2126 | 0.38 | 0.26 | 0.62 | 167/169 | 1.00 | 0.16 | 0.00 |
| qwen25vl_3b | awq | 480000 | none | complete | 248 | 361 | 437 | 438 | 440 | 8.33 | 138 | 215 | 19.46 | 0.00 | 1828 | 0.59 | 0.36 | 0.41 | 221/221 | 0.98 | 0.84 | 0.08 |
| qwen25vl_3b | awq | 480000 | road | complete | 248 | 334 | 337 | 338 | 340 | 3.25 | 36.83 | 294 | 21.86 | 0.00 | 1977 | 0.57 | 0.34 | 0.40 | 221/221 | 0.68 | 0.76 | 0.27 |
| qwen25vl_3b | awq | 480000 | road2x | complete | 248 | 335 | 412 | 414 | 420 | 5.94 | 92.57 | 235 | 20.87 | 0.00 | 1975 | 0.83 | 0.61 | 0.17 | 221/221 | 0.66 | 0.98 | 0.79 |
| qwen25vl_3b | bf16 | 120000 | none | complete | 248 | 237 | 259 | 261 | 333 | 5.09 | 45.59 | 186 | 16.73 | 0.00 | 2167 | 0.27 | 0.16 | 0.73 | 111/110 | 1.00 | 0.00 | 0.00 |
| qwen25vl_3b | bf16 | 240000 | none | complete | 248 | 290 | 328 | 364 | 368 | 6.34 | 73.00 | 211 | 18.10 | 0.00 | 1807 | 0.39 | 0.27 | 0.61 | 167/171 | 1.00 | 0.24 | 0.00 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 248 | 352 | 423 | 426 | 427 | 8.84 | 132 | 212 | 18.38 | 0.00 | 1937 | 0.61 | 0.38 | 0.39 | 221/188 | 1.00 | 0.88 | 0.08 |
| qwen25vl_3b | bf16 | 480000 | road | complete | 248 | 242 | 330 | 332 | 333 | 3.20 | 38.50 | 200 | 18.89 | 0.00 | 2045 | 0.69 | 0.44 | 0.29 | 221/221 | 1.00 | 0.90 | 0.33 |
| qwen25vl_3b | bf16 | 480000 | road2x | complete | 248 | 308 | 310 | 311 | 312 | 5.91 | 91.93 | 210 | 17.96 | 0.00 | 1560 | 0.94 | 0.69 | 0.06 | 221/221 | 1.00 | 1.00 | 0.86 |
| qwen25vl_7b | awq | 480000 | none | complete | 248 | 393 | 459 | 460 | 461 | 8.36 | 195 | 189 | 17.91 | 0.19 | 2215 | 0.37 | 0.24 | 0.42 | 170/215 | 0.58 | 0.46 | 0.02 |


### grounding_long, tier a6000_edge

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | det_rate | mean_iou | fp_per_frame | first_det_dist_m | recall_60_100m | recall_140_180m | recall_180_225m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen25vl_7b | bf16 | 480000 | none | complete | 248 | 6268 | 6274 | 6282 | 6319 | 8.24 | 179 | 6081 | 211 | 0.00 | 1808 | 0.67 | 0.45 | 3.65 | 221/221 | 0.98 | 0.82 | 0.37 |


### sb_decision, tier orin

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | det_rate | recall_60_100m | recall_100_140m | recall_140_180m | recall_180_225m | first_det_dist_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| internvl | bf16 | 480000 | none | complete | 248 | 736 | 753 | 757 | 764 | 43.05 | 634 | 57.02 | 2.00 | 0.00 | 513 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | nan/nan |
| qwen25vl_3b | awq | 120000 | none | complete | 248 | 189 | 189 | 189 | 190 | 13.93 | 173 | 1.90 | 2.00 | 0.00 | 18624 | 0.05 | 0.25 | 0.00 | 0.00 | 0.00 | 74/77 |
| qwen25vl_3b | awq | 240000 | none | complete | 248 | 245 | 246 | 246 | 262 | 17.84 | 220 | 6.35 | 2.00 | 0.00 | 18630 | 0.03 | 0.13 | 0.00 | 0.00 | 0.00 | 74/75 |
| qwen25vl_3b | awq | 240000 | road2x | complete | 248 | 241 | 242 | 242 | 242 | 15.50 | 216 | 9.20 | 2.00 | 0.00 | 16266 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | nan/nan |
| qwen25vl_3b | awq | 480000 | none | complete | 248 | 435 | 436 | 436 | 440 | 25.58 | 395 | 14.67 | 2.00 | 0.00 | 18418 | 0.04 | 0.17 | 0.00 | 0.00 | 0.00 | 76/85 |
| qwen25vl_3b | awq | 480000 | road | complete | 248 | 188 | 188 | 189 | 189 | 10.13 | 176 | 1.89 | 2.00 | 0.00 | 18627 | 0.06 | 0.23 | 0.04 | 0.02 | 0.00 | 147/100 |
| qwen25vl_3b | awq | 480000 | road2x | complete | 248 | 308 | 309 | 309 | 309 | 18.23 | 275 | 15.00 | 2.00 | 0.00 | 15969 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 139/nan |
| qwen25vl_3b | bf16 | 480000 | none | complete | 248 | 482 | 483 | 484 | 484 | 25.90 | 418 | 38.16 | 2.00 | 0.00 | 17479 | 0.03 | 0.13 | 0.00 | 0.00 | 0.00 | 76/85 |
| qwen25vl_3b | bf16 | 480000 | road | complete | 248 | 178 | 178 | 178 | 179 | 10.02 | 164 | 3.71 | 2.00 | 0.00 | 18812 | 0.01 | 0.04 | 0.00 | 0.00 | 0.00 | 76/69 |
| qwen25vl_3b | bf16 | 480000 | road2x | complete | 248 | 338 | 340 | 340 | 340 | 19.63 | 280 | 38.43 | 2.00 | 0.00 | 19267 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | nan/nan |
| qwen25vl_7b | awq | 240000 | none | complete | 248 | 362 | 363 | 363 | 363 | 17.53 | 315 | 29.49 | 2.00 | 0.00 | 21182 | 0.27 | 0.91 | 0.43 | 0.00 | 0.00 | 123/123 |
| qwen25vl_7b | awq | 480000 | none | complete | 248 | 640 | 641 | 641 | 643 | 25.28 | 586 | 28.80 | 2.00 | 0.00 | 21172 | 0.19 | 0.89 | 0.00 | 0.00 | 0.00 | 96/95 |
| qwen25vl_7b | awq | 480000 | road | complete | 248 | 203 | 204 | 204 | 204 | 9.94 | 163 | 29.57 | 2.00 | 0.00 | 20963 | 0.27 | 0.66 | 0.54 | 0.16 | 0.00 | 150/161 |
| qwen25vl_7b | awq | 480000 | road2x | complete | 248 | 463 | 463 | 463 | 463 | 18.59 | 414 | 29.39 | 2.00 | 0.00 | 21582 | 0.42 | 1.00 | 0.93 | 0.18 | 0.00 | 167/171 |
| qwen25vl_7b | bf16 | 480000 | none | N/A: failed 3 times |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| qwen3vl_2b | bf16 | 240000 | none | complete | 248 | 256 | 257 | 257 | 257 | 13.47 | 159 | 83.06 | 2.00 | 0.00 | 514 | 0.33 | 1.00 | 0.63 | 0.00 | 0.00 | 125/123 |
| qwen3vl_2b | bf16 | 480000 | none | complete | 248 | 315 | 317 | 317 | 318 | 17.59 | 216 | 80.36 | 2.00 | 0.00 | 515 | 0.35 | 1.00 | 0.76 | 0.00 | 0.00 | 134/130 |
| qwen3vl_2b | bf16 | 480000 | road | complete | 248 | 227 | 228 | 228 | 228 | 8.06 | 139 | 79.82 | 2.00 | 0.00 | 517 | 0.63 | 1.00 | 1.00 | 0.86 | 0.15 | 187/212 |
| qwen3vl_2b | bf16 | 480000 | road2x | complete | 248 | 265 | 266 | 267 | 267 | 12.93 | 172 | 80.50 | 2.00 | 0.00 | 509 | 0.84 | 1.00 | 1.00 | 0.88 | 0.67 | 221/221 |
| smolvlm_256m | bf16 | 480000 | none | complete | 248 | 523 | 525 | 544 | 564 | 222 | 235 | 65.29 | 2.00 | 0.00 | 435 | 0.17 | 0.72 | 0.04 | 0.02 | 0.00 | 155/137 |
| smolvlm_500m | bf16 | 480000 | none | complete | 248 | 534 | 535 | 535 | 536 | 227 | 239 | 67.41 | 2.00 | 0.00 | 436 | 0.48 | 1.00 | 0.46 | 0.08 | 0.41 | 221/221 |
| smolvlm_500m | bf16 | 480000 | road2x | complete | 248 | 421 | 421 | 422 | 422 | 164 | 188 | 67.80 | 2.00 | 0.00 | 439 | 0.92 | 1.00 | 1.00 | 1.00 | 0.80 | 221/221 |


### sc_perception, tier orin

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | mae_m | bias_m | p90_abs_err_m | within20pct | mae_0_10m | mae_10_25m | mae_25_50m | mae_50_100m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| internvl | bf16 | 480000 | none | complete | 262 | 865 | 873 | 877 | 953 | 596 | 162 | 107 | 3.00 | 0.00 | 512 | 31.14 | 0.68 | 83.50 | 0.08 | 24.49 | 7.64 | 9.53 | 50.47 |
| qwen25vl_3b | awq | 120000 | none | complete | 262 | 408 | 435 | 444 | 453 | 13.99 | 173 | 220 | 6.00 | 0.00 | 18633 | 76.77 | 73.43 | 95.71 | 0.14 | 95.09 | 80.19 | 69.64 | 27.65 |
| qwen25vl_3b | awq | 240000 | none | complete | 262 | 468 | 478 | 478 | 479 | 18.22 | 225 | 224 | 6.00 | 0.00 | 18637 | 76.77 | 73.43 | 95.71 | 0.14 | 95.09 | 80.19 | 69.64 | 27.65 |
| qwen25vl_3b | awq | 480000 | none | complete | 262 | 642 | 647 | 648 | 684 | 25.25 | 392 | 225 | 6.00 | 0.00 | 18639 | 76.87 | 73.54 | 95.71 | 0.14 | 95.09 | 80.19 | 70.38 | 27.65 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 262 | 667 | 668 | 668 | 669 | 26.06 | 421 | 220 | 6.00 | 0.00 | 17117 | 77.03 | 73.69 | 95.71 | 0.14 | 95.09 | 80.19 | 70.38 | 30.15 |
| qwen25vl_7b | awq | 480000 | none | complete | 262 | 795 | 801 | 802 | 823 | 25.29 | 589 | 181 | 5.33 | 0.00 | 21173 | 20.66 | 14.31 | 74.75 | 0.14 | 11.06 | 60.91 | 54.39 | 29.05 |
| qwen25vl_7b | bf16 | 480000 | none | N/A: bf16 7B weights (15.5 GB) do not fit the Orin RAM disk next to other users' data |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| qwen3vl_2b | bf16 | 480000 | none | complete | 262 | 1143 | 1166 | 1168 | 1188 | 593 | 221 | 329 | 5.00 | 0.00 | 521 | 22.87 | -16.33 | 97.48 | 0.01 | 5.17 | 9.21 | 19.39 | 61.81 |
| smolvlm_256m | bf16 | 480000 | none | complete | 262 | 904 | 993 | 993 | 995 | 424 | 236 | 247 | 5.21 | 0.00 | 435 | 61.98 | 28.08 | 107 | 0.00 | 49.89 | 80.19 | 67.00 | 61.76 |
| smolvlm_500m | bf16 | 480000 | none | complete | 262 | 945 | 989 | 1016 | 1045 | 426 | 242 | 278 | 5.01 | 0.00 | 440 | 26.69 | -11.69 | 97.10 | 0.00 | 6.46 | 45.13 | 31.06 | 61.85 |


### sc_decision, tier orin

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | action_agreement | agree_brake | agree_accelerate | pred_frac_hold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| internvl | bf16 | 480000 | none | complete | 262 | 242 | 242 | 242 | 243 | 22.11 | 164 | 55.63 | 2.00 | 0.00 | 504 | 0.00 | 0.00 | 0.00 | 1.00 |
| qwen25vl_3b | awq | 240000 | none | complete | 262 | 258 | 259 | 259 | 259 | 18.06 | 225 | 15.00 | 2.00 | 0.00 | 15923 | 0.00 | 0.00 | 0.00 | 1.00 |
| qwen25vl_3b | awq | 480000 | none | complete | 262 | 444 | 445 | 445 | 445 | 25.47 | 404 | 14.69 | 2.00 | 0.00 | 18615 | 0.00 | 0.00 | 0.00 | 1.00 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 262 | 488 | 489 | 489 | 489 | 26.14 | 424 | 38.18 | 2.00 | 0.00 | 17752 | 0.00 | 0.00 | 0.00 | 1.00 |
| qwen25vl_7b | awq | 480000 | none | complete | 262 | 670 | 670 | 673 | 674 | 25.46 | 616 | 28.72 | 2.00 | 0.00 | 21150 | 0.00 | 0.00 | 0.00 | 1.00 |
| qwen3vl_2b | bf16 | 240000 | none | complete | 262 | 253 | 254 | 254 | 254 | 13.87 | 158 | 81.18 | 2.00 | 0.00 | 511 | 0.74 | 0.88 | 0.00 | 0.11 |
| qwen3vl_2b | bf16 | 480000 | none | complete | 262 | 345 | 348 | 359 | 363 | 13.81 | 251 | 80.33 | 2.00 | 0.00 | 517 | 0.82 | 0.97 | 0.00 | 0.03 |
| smolvlm_256m | bf16 | 480000 | none | complete | 262 | 559 | 560 | 560 | 560 | 259 | 235 | 65.10 | 2.00 | 0.00 | 432 | 0.16 | 0.00 | 1.00 | 0.00 |


### sa_perception, tier orin

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | mae_m | bias_m | p90_abs_err_m | within20pct | mae_m_overlay | mae_m_no_overlay | mae_10_25m | mae_50_100m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| internvl | bf16 | 480000 | none | complete | 130 | 1360 | 1367 | 1373 | 1418 | 621 | 631 | 107 | 3.05 | 0.00 | 510 | 55.27 | -54.88 | 105 | 0.07 | 11.19 | 70.89 | 3.84 | 55.94 |
| qwen25vl_3b | awq | 240000 | none | complete | 130 | 448 | 449 | 449 | 449 | 17.69 | 216 | 214 | 5.89 | 0.00 | 15931 | 37.11 | 20.48 | 78.95 | 0.33 | 71.80 | 24.83 | 82.67 | 24.87 |
| qwen25vl_3b | awq | 480000 | none | complete | 130 | 642 | 643 | 643 | 669 | 25.11 | 395 | 222 | 5.68 | 0.00 | 18636 | 35.33 | 10.02 | 78.95 | 0.33 | 64.72 | 24.93 | 82.67 | 25.38 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 130 | 667 | 668 | 668 | 669 | 25.88 | 420 | 221 | 5.62 | 0.00 | 17793 | 34.77 | 7.58 | 78.95 | 0.33 | 62.49 | 24.96 | 82.67 | 25.38 |
| qwen25vl_7b | awq | 480000 | none | complete | 130 | 800 | 806 | 809 | 834 | 25.11 | 591 | 184 | 5.32 | 0.00 | 21169 | 39.57 | -20.55 | 105 | 0.25 | 25.10 | 44.70 | 21.27 | 29.48 |
| qwen3vl_2b | bf16 | 480000 | none | complete | 130 | 1134 | 1155 | 1161 | 1245 | 597 | 220 | 324 | 4.54 | 0.00 | 517 | 67.32 | -67.30 | 122 | 0.03 | 18.83 | 84.50 | 7.76 | 67.00 |
| smolvlm_256m | bf16 | 480000 | none | complete | 130 | 933 | 936 | 936 | 938 | 389 | 233 | 312 | 5.98 | 0.00 | 431 | 37.99 | 25.91 | 78.95 | 0.33 | 74.25 | 25.14 | 82.67 | 24.78 |


### grounding_compact, tier orin

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | det_rate | mean_iou | fp_per_frame | first_det_dist_m | recall_60_100m | recall_140_180m | recall_180_225m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| florence2_base | bf16 | 480000 | none | complete | 248 | 191 | 197 | 240 | 242 | 11.75 | 104 | 74.76 | 8.30 | 0.00 | 456 | 0.68 | 0.54 | 0.32 | 221/221 | 1.00 | 0.82 | 0.30 |
| florence2_base | bf16 | 480000 | road2x | complete | 248 | 189 | 190 | 190 | 190 | 14.27 | 103 | 71.93 | 8.00 | 0.00 | 459 | 1.00 | 0.80 | 0.00 | 221/221 | 1.00 | 1.00 | 1.00 |
| florence2_large | bf16 | 480000 | none | complete | 248 | 372 | 374 | 399 | 400 | 12.01 | 227 | 132 | 8.00 | 0.00 | 464 | 0.86 | 0.58 | 0.14 | 221/221 | 1.00 | 0.96 | 0.67 |
| florence2_large | bf16 | 480000 | road | complete | 248 | 364 | 365 | 366 | 367 | 9.63 | 225 | 129 | 8.00 | 0.00 | 479 | 1.00 | 0.72 | 0.00 | 221/221 | 1.00 | 1.00 | 1.00 |
| florence2_large | bf16 | 480000 | road2x | complete | 248 | 363 | 364 | 364 | 365 | 14.23 | 223 | 125 | 8.00 | 0.00 | 466 | 1.00 | 0.78 | 0.00 | 221/221 | 1.00 | 1.00 | 1.00 |
| internvl | bf16 | 480000 | none | complete | 248 | 1841 | 1844 | 1846 | 1848 | 33.46 | 622 | 1185 | 24.00 | 1.00 | 514 | 0.00 | 0.00 | 0.00 | nan/nan | 0.00 | 0.00 | 0.00 |
| qwen25vl_3b | awq | 120000 | none | complete | 248 | 1056 | 1393 | 1398 | 1402 | 13.43 | 174 | 869 | 17.86 | 0.00 | 16082 | 0.24 | 0.14 | 0.74 | 111/110 | 0.91 | 0.00 | 0.00 |
| qwen25vl_3b | awq | 240000 | none | complete | 248 | 1144 | 1414 | 1452 | 1454 | 17.36 | 217 | 909 | 18.68 | 0.00 | 18581 | 0.38 | 0.26 | 0.62 | 167/169 | 1.00 | 0.16 | 0.00 |
| qwen25vl_3b | awq | 480000 | none | complete | 248 | 1348 | 1626 | 1628 | 1630 | 24.55 | 390 | 934 | 19.50 | 0.00 | 16320 | 0.59 | 0.36 | 0.40 | 221/221 | 1.00 | 0.84 | 0.08 |
| qwen25vl_3b | awq | 480000 | road | complete | 248 | 1322 | 1394 | 1396 | 1397 | 9.65 | 165 | 1149 | 21.82 | 0.00 | 16335 | 0.58 | 0.35 | 0.40 | 221/221 | 0.70 | 0.78 | 0.27 |
| qwen25vl_3b | awq | 480000 | road2x | complete | 248 | 1212 | 1481 | 1483 | 1484 | 18.02 | 273 | 921 | 20.87 | 0.00 | 16345 | 0.83 | 0.61 | 0.17 | 221/221 | 0.68 | 0.98 | 0.79 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 248 | 1306 | 1567 | 1587 | 1590 | 25.15 | 412 | 868 | 18.46 | 0.00 | 18819 | 0.62 | 0.39 | 0.38 | 221/188 | 1.00 | 0.92 | 0.09 |
| qwen25vl_3b | bf16 | 480000 | road | complete | 248 | 983 | 1282 | 1292 | 1295 | 9.78 | 157 | 815 | 18.70 | 0.00 | 18819 | 0.68 | 0.43 | 0.30 | 221/221 | 0.98 | 0.86 | 0.33 |
| qwen25vl_3b | bf16 | 480000 | road2x | complete | 248 | 1166 | 1177 | 1178 | 1179 | 18.46 | 278 | 870 | 17.93 | 0.00 | 18811 | 0.94 | 0.69 | 0.06 | 221/221 | 1.00 | 1.00 | 0.84 |
| qwen25vl_7b | awq | 240000 | none | complete | 248 | 1056 | 1070 | 1071 | 1075 | 17.26 | 313 | 726 | 17.59 | 0.05 | 21188 | 0.42 | 0.21 | 0.48 | 187/188 | 0.75 | 0.50 | 0.06 |
| qwen25vl_7b | awq | 480000 | none | complete | 248 | 1366 | 1591 | 1593 | 1643 | 24.74 | 582 | 759 | 17.94 | 0.19 | 21331 | 0.37 | 0.23 | 0.42 | 170/215 | 0.55 | 0.50 | 0.02 |
| qwen25vl_7b | awq | 480000 | road | complete | 248 | 902 | 907 | 918 | 1122 | 9.67 | 161 | 731 | 17.93 | 0.00 | 21171 | 0.03 | 0.03 | 0.89 | 155/215 | 0.02 | 0.04 | 0.02 |
| qwen25vl_7b | awq | 480000 | road2x | complete | 248 | 1172 | 1390 | 1397 | 1399 | 17.94 | 412 | 741 | 19.44 | 0.00 | 21171 | 0.79 | 0.55 | 0.16 | 221/221 | 0.98 | 0.84 | 0.59 |
| qwen25vl_7b | bf16 | 480000 | none | N/A: bf16 7B weights (15.5 GB) do not fit the Orin RAM disk next to other users' data |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| qwen3vl_2b | bf16 | 120000 | none | complete | 248 | 1929 | 2034 | 2035 | 2038 | 10.83 | 139 | 1780 | 20.64 | 0.36 | 520 | 0.01 | 0.01 | 0.63 | 70/68 | 0.04 | 0.00 | 0.00 |
| qwen3vl_2b | bf16 | 240000 | none | complete | 248 | 1984 | 1988 | 1990 | 2054 | 13.27 | 157 | 1813 | 18.71 | 0.50 | 515 | 0.00 | 0.00 | 0.50 | nan/nan | 0.00 | 0.00 | 0.00 |
| qwen3vl_2b | bf16 | 480000 | none | complete | 248 | 2016 | 2126 | 2128 | 2131 | 15.66 | 217 | 1784 | 15.30 | 0.48 | 516 | 0.00 | 0.00 | 0.52 | nan/76 | 0.02 | 0.00 | 0.00 |
| qwen3vl_2b | bf16 | 480000 | road | complete | 248 | 1547 | 1969 | 2039 | 2043 | 7.89 | 141 | 1394 | 19.72 | 0.04 | 519 | 0.18 | 0.11 | 0.67 | 103/108 | 0.74 | 0.00 | 0.00 |
| qwen3vl_2b | bf16 | 480000 | road2x | complete | 248 | 1579 | 2007 | 2065 | 2071 | 12.73 | 173 | 1391 | 19.99 | 0.02 | 520 | 0.49 | 0.33 | 0.41 | 163/215 | 1.00 | 0.44 | 0.02 |
| smolvlm_256m | bf16 | 480000 | none | complete | 248 | 1685 | 1860 | 1870 | 1874 | 226 | 231 | 1225 | 21.48 | 0.00 | 437 | 0.00 | 0.00 | 1.00 | nan/nan | 0.00 | 0.00 | 0.00 |
| smolvlm_500m | bf16 | 480000 | none | complete | 248 | 1516 | 1781 | 1791 | 1796 | 234 | 238 | 1041 | 17.43 | 0.03 | 436 | 0.00 | 0.00 | 0.97 | nan/nan | 0.00 | 0.00 | 0.00 |


### grounding_long, tier orin

| model | precision | pixels | roi | status | n | total_p50_ms | total_p90_ms | total_p95_ms | total_p99_ms | pre_p50_ms | prefill_p50_ms | decode_p50_ms | out_tokens_mean | parse_fail_rate | ram_delta_mb | det_rate | mean_iou | fp_per_frame | first_det_dist_m | recall_60_100m | recall_140_180m | recall_180_225m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| florence2_base | bf16 | 480000 | none | complete | 248 | 415 | 647 | 726 | 728 | 11.87 | 102 | 300 | 28.27 | 0.00 | 463 | 0.00 | 0.00 | 0.00 | nan/nan | 0.00 | 0.00 | 0.00 |
| florence2_large | bf16 | 480000 | none | complete | 248 | 735 | 983 | 1089 | 1232 | 11.87 | 225 | 497 | 25.28 | 0.00 | 476 | 0.00 | 0.00 | 0.00 | nan/nan | 0.00 | 0.00 | 0.00 |
| qwen25vl_3b | awq | 480000 | none | complete | 66.00 | 9870 | 14282 | 14334 | 14400 | 24.40 | 388 | 9457 | 205 | 0.00 | 15989 | 0.52 | 0.25 | 4.23 | 221 |  | 1.00 | 0.35 |
| qwen25vl_3b | bf16 | 480000 | none | complete | 125 | 10263 | 10271 | 10272 | 10272 | 41.93 | 426 | 9799 | 214 | 0.01 |  | 0.25 | 0.17 | 4.76 | 105/108 | 1.00 | 0.00 | 0.00 |
| qwen3vl_2b | bf16 | 480000 | none | complete | 57.00 | 20055 | 21157 | 21193 | 21291 | 15.61 | 216 | 19823 | 228 | 0.00 | 521 | 0.00 | 0.00 | 6.28 | nan |  | 0.00 | 0.00 |


Pareto plots: `vlm_ablation_figs/pareto_<tier>.png` (one panel per mode, x = p90 latency, y = detection rate / yes-rate / share within 20 % of GT / action agreement; filled dark points are Pareto-optimal).

## Findings (Orin tier; numbers from the tables above)

1. **Output length is the latency.** On the Orin vLLM prefill of a 800x600 image (about 665 prompt tokens) costs about 390 to 420 ms for Qwen2.5-VL-3B (about 590 ms for 7B AWQ) and decode about 38 ms/token (bf16, guided) or 15 ms/token (AWQ, guided). The 2-token decision costs 435 to 506 ms, a 6-token distance about 640 to 670 ms, the 18 to 20 token compact box about 1.3 s, and the 210-token full grounding 10 s (bf16) to 16 s (AWQ, unguided decode is slower there). Full grounding is therefore two orders of magnitude from a 10 Hz loop and 10x the compact box; it stays only as the reference row (AWQ/Qwen3-VL long rows are partial: 66 / 57 frames).
2. **Constrained decoding is free accuracy-wise and removes parse failures** (0 % for the guided modes on every model that supports it; unconstrained compact boxes show 0 to 48 % parse failures for Qwen3-VL/InternVL, 19 % for 7B AWQ). Unconstrained vs guided sb_decision of Qwen2.5-VL-3B bf16 are identical in answers (yes-rate 0.03) and 4.9 % faster guided (482 vs 507 ms).
3. **The lead car is tiny (15 x 5 px at 221 m), so image tokens decide accuracy.** Full-frame decision yes-rate is 0.03 to 0.05 for Qwen2.5-VL-3B (bf16 and AWQ), 0.19 for 7B AWQ, 0.36 for Qwen3-VL-2B (0.00 InternVL3-1B; SmolVLM-500M 0.48, 0.92 at road2x, but with no negative frames this is probably "always yes"). Halving/quartering pixels costs little *for the decision* (it is already blind) but a lot for grounding (3B AWQ compact: det rate 0.59 -> 0.38 -> 0.24 at 480k/240k/120k pixels; prefill 390 -> 217 -> 174 ms). The ROI crop upscaled 2x (400x200 -> 800x400, 320k pixels, 41 % fewer pixels than the frame) gives the best accuracy per second: compact box det rate 0.94 (bf16) / 0.83 (AWQ) / 0.79 (7B AWQ), FP 0.06 / 0.16 / 0.16 per frame, p90 1.18 / 1.48 / 1.39 s, versus 0.62 / 0.59 / 0.37 full frame at 1.57 / 1.63 / 1.59 s; recall at 180 to 225 m 0.84 / 0.79 / 0.59 versus 0.09 / 0.08 / 0.02. The un-upscaled crop (`road`) cuts prefill to about 160 ms but keeps the lead car at 15 px (3B bf16 0.68, 7B AWQ 0.03): it is the pixel density, not the field of view. ROI caveat: tuned on this straight in-lane scenario; it is a prior, valid only while the leader stays inside the window (curves, lane changes, close range need a wider or dynamic ROI).
4. **AWQ int4 vs bf16 (Qwen2.5-VL-3B, vLLM 0.20, Orin).** Guided decode 14.7 vs 38.2 ms/token (2.6x faster), prefill 395 vs 418 ms (6 % faster), so decision 435 vs 482 ms (10 %) and RAM-resident weights 3.2 vs 7.5 GB; for 18 to 20 token unguided boxes AWQ is NOT faster end to end (p50 1.35 vs 1.31 s) and loses accuracy (road2x 0.83 vs 0.94; full frame 0.59 vs 0.62). 7B AWQ (6.9 GB) runs; 7B bf16 (15.5 GB) cannot be staged on the Orin (RAM disk shared with other users, 1.5 GB rootfs) and is left for the A6000. 7B AWQ is 1.5x slower than 3B AWQ in prefill (590 vs 395 ms) and is not clearly more accurate on grounding (0.37 vs 0.59 full frame) but better on the decision (0.19 vs 0.04) and the distance (MAE 20.7 vs 76.9 m).
5. **Small models.** Florence-2 is the efficiency outlier, and with the ROI it is near-perfect on this scenario: `road2x` gives det rate 1.00, mean IoU 0.80 (base) / 0.78 (large), FP 0.00, recall 1.00 at 180 to 225 m, at p50 189 ms (base) / 363 ms (large); `road` (no upscale) large: 1.00 / IoU 0.72 at 364 ms. Full frame: `<CAPTION_TO_PHRASE_GROUNDING>car` on the full frame gives det rate 0.86 (large) / 0.68 (base) at p90 374 / 197 ms (8 output tokens), first detection at the first frame (221 m), FP 0.14 / 0.32, recall 180 to 225 m 0.67 / 0.30. It is class-limited by construction (the phrase), needs no guided decoding, and `<OD>` (all classes) detects nothing useful here (labels like "building"; det 0.00). Qwen3-VL-2B exists, runs with transformers 5.20 on the Orin (4.2 GB peak, one process): sb_decision 0.36 yes-rate at 315 ms (0.84 with road2x at 265 ms), the best decision per millisecond; its compact box needs the crop (0.49 at road2x; 48 % parse failures full frame) and the long output is 20 s/frame (57 frames only). SmolVLM-256M/500M can answer yes/no and a number, but cannot ground: compact boxes never reach IoU 0.3 (det 0.00, FP 1.00/0.97 per frame, i.e. a box is emitted every frame at random places): the smallest SmolVLM that grounds at all is NONE of 256M/500M (SmolVLM2 not run on the Orin; queued for the A6000). InternVL3-1B-hf (native `<ref>/<box>` format) emits the echo of the phrase and truncates at 24 tokens (100 % parse failure at the compact budget) and says "no"/"hold" always: not usable. Moondream2 `detect()` works (verified on CPU, a tight box on a test frame) but needs remote code and 3.9 GB: A6000 only.
6. **Numeric distance is not usable for control** with any model here: within-20 % rate 0.00 to 0.14 on SC (gap 4 to 123 m, MAE 21 to 77 m), 0.03 to 0.33 on SA. Qwen2.5-VL-3B answers "100.0" for 261 of 262 SC frames (MAE 77 m, same for bf16/AWQ and all pixel budgets); 7B AWQ (MAE 20.7 m, bias +14 m) and Qwen3-VL-2B (22.9 m, bias -16 m) are the least bad, with p90 absolute error 75 to 97 m. In SA the 34 frames carrying the YOLO overlay have larger errors for the 3B (MAE 63 m with, 25 m without overlay), but overlay presence is confounded with distance, so no leak benefit can be read from it; use the per-bin columns of the csv. Latency of a 6-token answer is 640 to 1150 ms.
7. **SC decision**: the DNN-pipeline label is brake 84 % / accelerate 16 % (the ego car stops early in these runs), "always brake" would score 0.84. Qwen3-VL-2B reaches 0.82 (0.74 at 240k pixels) but predicts brake in 97 % of frames: it is the always-brake policy, not evidence of perception. Qwen2.5-VL (3B, 7B) and InternVL answer "hold" for every frame (agreement 0.00); SmolVLM-256M 0.16 (random). No evidence that a one-word VLM action can replace the PID/MPC; a decision benchmark needs frames with a balanced label set (new CARLA runs, out of scope).
8. Latency is very stable on the Orin (p99/p50 below 1.05 for 2- to 6-token answers; larger spread for unguided 20-token boxes, p90/p50 up to 1.25), so p90 is used as the Pareto abscissa. The block structure (model reload every <= 3 min) means every block starts cold; the 2 warm-up calls remove the first-call effect.

## Proposed variants for live SB/SC runs (at most three)

| # | variant | what / why | expected (Orin) | enable in run_experiment |
|---|---|---|---|---|
| 1 | **Qwen3-VL-2B sb_decision on the ROI crop** (`qwen3vl_2b`, sb_decision, `road2x`, 480000 px, bf16) | the cheapest decision that actually sees the far lead car: 4x faster than the current Qwen2.5-VL-3B decision at 21x the yes-rate on the far frames | p50/p90 265 / 266 ms; yes-rate 0.84 on visible frames, first detection at 221 m (3B decision: 506 ms, 0.03, first detection 80 m). Needs a negative-frame check for always-yes before trusting it | add `make_ablation_backend("qwen3vl_2b","sb_decision",480000,"road2x")` to `runners/fm/backends.make_backend` under a name such as `qwen3vl2b_decision_roi` (3 additive lines; `QwenVLBackend` untouched), same synthetic full-frame box semantics, HF transformers env (claspr-vlm on flash: transformers 4.57 has Qwen3-VL) |
| 2 | **Florence-2 phrase grounding on the ROI** (`florence2_base` or `florence2_large`, compact, `road2x`, bf16) | a real box output at VLM-service cost; best accuracy per ms overall, no guided decoding needed | base: p50/p90 189 / 190 ms, det 1.00, mean IoU 0.80, FP 0.00; large: 363 / 364 ms, 1.00, 0.78, 0.00; full frame large 372 / 374 ms, det 0.86, FP 0.14; base 191 / 197 ms, 0.68, FP 0.32 | same hook: `make_ablation_backend("florence2_base","compact",480000,"road2x")`; returns boxes (cls `car`, conf 1.0) so the existing ROI/trigger path applies; class-limited to the phrase `car`; ROI tuned on this scenario |
| 3 | **Qwen2.5-VL-3B compact box on the ROI** (`qwen25vl_3b`, compact, `road2x`, bf16) | the accurate Qwen option (a box with IoU, not a yes/no) when a Qwen model must be used (decision policy: Qwen for edge/cloud) | p50/p90 1166 / 1177 ms; det 0.94, mean IoU 0.68, FP 0.06, recall 180-225 m 0.84; at 7B AWQ 1172 / 1390 ms, 0.79 | same hook `make_ablation_backend("qwen25vl_3b","compact",480000,"road2x")`; vLLM path as the current wrapper; 1.2 s per frame means a 1 Hz class, not 10 Hz |

Not proposed: AWQ for boxes (no latency gain, accuracy loss), any numeric-distance or one-word action mode for control (no usable accuracy), full grounding (10 to 20 s/frame).

## What ran where / what is left

* Orin (real, tier `orin`): see the status column; cells with `N/A` are listed with the reason (7B bf16: weights do not fit; Florence/Moondream: no free-text answer head for the choice/number modes). Everything else listed in `queue_orin*.txt` ran; `qwen25vl_3b` AWQ and `qwen3vl_2b` long grounding are partial (66 / 57 frames, 16 to 25 s per frame).
* A6000 tier (`a6000_edge`): the runner was started at 05:45 on the idle A6000 and stopped starting cells at 06:30: **20 of 63 queued cells finished** (queue order: 3B/7B decision + compact cells, then 7B bf16, then the rest); 0 skipped by the 3-fail rule (first attempts failed for 3B bf16 and 7B bf16 only because of too small `gpu_memory_utilization` next to 4.5 GB held by another process, and for AWQ with compiled graphs (illegal memory access) so `QWEN_EAGER=1` was used; fixed in the script). Finished: 3B AWQ sb_decision (120k/240k/480k pixels, road), 3B bf16 sb_decision, 7B AWQ/bf16 sb_decision, 7B bf16 sc_perception, compact grounding 3B bf16 and AWQ at 120k/240k/480k/road/road2x, 7B AWQ compact, 7B bf16 grounding_long (complete, 248 frames). A6000 numbers: 3B decision 160 ms (AWQ) / 153 ms (bf16) p50, compact box on `road2x` 308 ms p50 (bf16, det 0.94, FP 0.06) / 335 ms (AWQ, 0.83), full-frame compact 352 ms (0.61); 7B bf16 sb_decision 209 ms (yes-rate 0.20), 7B bf16 distance MAE 30.5 m (within-20 % 0.14), 7B bf16 long grounding 6.3 s/frame, det 0.67, FP 3.65/frame. Detection rates are identical to the Orin ones (same weights, same frames); the Orin/A6000 latency ratio is 3 to 4x, as in the earlier rung profiling. Note: A6000 3B AWQ is not faster than bf16 either (compact 361 vs 352 ms).
* Left for the A6000 (43 cells, not run): everything else in `queue_a6000.txt` (sc_decision, sa_perception, sc_perception for the other models, Qwen3-VL-2B, SmolVLM/SmolVLM2, InternVL, Florence-2, Moondream2, remaining 7B bf16 sweeps, 3B bf16 long grounding). Resume with `bash analysis/vlm_ablation/run_a6000.sh` (finished cells are skipped; `STOP_HHMM` env var sets the stop time); then `python -m analysis.vlm_ablation.report --raw-orin /mnt/ssd/claspr/vlm_raw/orin --raw-a6000 results/vlm_ablation_raw/a6000_edge --out results/summaries`. Frame dirs: `/mnt/ssd/claspr/vlm_root/frames`.
* Limitations: no negative frames in the sb set; SC action labels are brake-dominated; SA frames partly carry the YOLO overlay; ROI tuned on the evaluation scenario; vLLM `ram_delta` reflects the KV-cache reservation; latency from a single pass (200 evenly spaced calls); Orin shared with other agents (CPU/GPU contention outside the lock was not measured, tegrastats not logged per block); no AI-controller closed-loop check.
* TODO (not now): Alpamayo with reasoning on/off as a flag of the backend (`reasoning=True/False`), same modes and table.
