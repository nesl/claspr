# H100 GPU2 (shared host) profiling results

All rows: CLASPR runners/profile.py on the 200 frame set (800x600, selection.csv order), 5 reps, warmup 20, unless noted.
The `device` column in every CSV says `edge_a6000` (hardcoded in the profiler); read it as H100 GPU2, shared host.
Rows before ~19:50 PT use the old profiler (no pre/model/post split); later rows use wip 3553d83 (split columns).
Timed processes from 19:28 PT were pinned with taskset to 4 cores of GPU2's NUMA node; earlier rows were not pinned.

Precision of each CSV (see `note` column): *_pt = PyTorch default precision (FP32) unless the name says fp16;
*_trt_fp16 / *_trt_fp32 = TensorRT 10.13.3.9 engines (ENGINES_MANIFEST.tsv lists engine path and sha256 for every TRT row).

Caveats
- VLA/WAM rows (simlingo, epona, alpamayo15): 20 frames x 1 rep, 2-3 warmup frames, time-limited. Alpamayo used processor files from Qwen3-VL-8B-Instruct because nvidia/Cosmos-Reason2-8B is gated. FastWorld was not run (no harness in the repo runners).
- yoloe26_trt_fp16_INVALID_ptfallback.csv: engines were not found, backend fell back to .pt; rerun is yoloe26_trt_fp16.csv. Not to be cited.
- Gemma 3 4B is named gemma4_e4b (repo backend name, local dir of google/gemma-3-4b-it). Qwen3.5 sizes 0.8B..35B-A3B and Qwen3-VL-32B (named qwen35_32b) ran through the repo vLLM backend (bf16, sb_decision, one-token answer).
- vLLM 0.31.0+cu129 on driver 570 (CUDA 12.8); torch 2.13.0+cu129. Detectors: torch 2.11.0+cu128, ultralytics 8.4.244, TensorRT 10.13.3.9.
- Output dumps (results/dumps): detections of the first timed pass; present only for rows run through scripts/prof_dump.py (RF-DETR TRT, R0, YOLOE TRT rerun, YOLO26 TRT FP16 dump pass, 35B/32B VLM passes, OV-DEIM s/l, YOLO-World s/l, GDINO tiny, YOLOE PT).
- Other tenants were active on GPUs 0, 1 and 3 and on CPU (load average 4 to 6 of 128 cores); GPU2 itself had no foreign process (every row status ok).

## Dump colour order and alignment (final)
- dump4_* files: frames fed in true BGR (cv2.imread order, no conversion), field color_order_fed in each JSON. All 200 frames kept (warmup_dropped recorded; dumps are untimed passes).
- Older ultralytics-family dumps (RGB fed as BGR) are in dumps_rgbasbgr/ and must not be used; non-default-warmup dumps from before are in dumps_misaligned_warmup/.
- YOLOE-26 TRT FP16: 0 detections with task=segment too (even conf=0.001); the FP16 engine is numerically broken. TRT FP32 and PT are fine. dump5_yoloe_seg_trt* repeats this with explicit task=segment.
- YOLOE timing rows already used task=segment (stem contains "seg").
