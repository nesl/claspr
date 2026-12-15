# PF report: Qwen2.5-VL-7B and Grounding DINO base profiling

Same protocol as T4 4c (see profiling_rungs.md): screen2 40 mph car frames, cloud none rep1 (123) + device none rep1 (125); 200-frame latency sample after 10 warm-ups; batch 1; one model per lock hold; Qwen same prompts, 256-token cap, max_pixels 480000; 7B at gpu_memory_utilization 0.55. Models downloaded to the SSD HF cache (Qwen 7B 16.6 GB, GDINO base).

## Results (ms; p90 added for all rungs, see profiling_rungs.csv)
| rung | total p50/p90/p95/p99 | preprocess p50 | TTFT p50 | decode p50 | out tokens | GPU used MB | load s | det rate | first-trigger k2/W0.5 (cloud/device) | k3/W0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B decision | 231.8/250.1/262.1/298.0 | 8.1 | 196.9 | 24.3 | 2 | 25887 | 51-54 | 0.2 | 94.7/93.0 m | 89.5/91.3 m |
| Qwen2.5-VL-7B grounding | 6310/6340/6351/6378 | 7.7 | 196.4 | 6104 | 210 | 25887 | 51 | 0.3 | 114.2/111.5 m | 112.3/109.9 m |
| Grounding DINO base | 219.5/223.1/225.2/235.9 | 32.2 | - | - | - | 2599 | - | 0.9 | 220.9/220.9 m | 220.9/220.9 m |
For comparison: Qwen 3B decision 174.0/184.7/192.7/208.4 (k2: 68.7/never), 3B grounding 3085/3192/3202/3215 (106.8/109.9), GDINO tiny 162.1/166.5/168.7/175.4 (185.0/162.2).

## Findings
- 7B is about 1.3x slower than 3B in decision mode (TTFT 197 vs 151 ms) and 2x in grounding (6.3 s per frame, nearly all decode at about 29 ms/token). Grounding quality: first detection 128.6/113.3 m vs 114.2/114.9 m for 3B; 7B decision says yes from about 95 m, while 3B decision is nearly never positive.
- GDINO base detects at the first frame (220.9 m) in both runs, with detection rate 0.9 and mean IoU 0.7 (tiny: 0.5 / 0.4), at 220 ms (+35% vs tiny). Since frames start at 220.9 m, its true first-detection distance is censored (could be farther).
- Frames still stop at about 68 m; no close-range frames, no false-positive/negative information on empty scenes beyond these runs (only the target obstacle is scored; false positives elsewhere are not penalised in the detection rate).

## Method and caveats
- GPU isolation: exclusive flock + nvidia-smi compute-app and uptime snapshots at start/end of each profile stored in raw jsons (`contaminated=false`, no foreign A6000 process). Earlier first-pass runs of gdino_base and qwen7b_decision (09:32-09:37) overlapped the SD dry run and were discarded; reported numbers are the reruns. Older rungs (YOLO, YOLO-World, GDINO tiny, DETR, Qwen 3B) ran under the lock without snapshots.
- CPU is not isolated (load average 8-9 of 24 cores: CARLA and other agents). CPU-bound stages (HF image processors about 32 ms, tokenization, Qwen preprocess about 8 ms) may be inflated; they are reported as separate preprocess columns.
- p90 recomputed for all rungs from the raw per-frame data (no reruns for old rungs).
- Files: results/summaries/profiling_rungs.md/.csv, results/summaries/profiling/*.png, raw per-frame data in results/summaries/profiling/raw/, code analysis/profiling/{run_profile,analyze}.py.

## Open items
None blocking. Ranked questions: (1) extend frames to closer ranges to measure close-range accuracy; (2) whether GDINO base's very early detections should be validated on empty-scene frames for false positives.

## Follow-up: GDINO base scoring check
Overlays of GT (red) vs detector (green) on frames at 221/150/100/70 m (results/summaries/profiling/overlay_*.png) show GDINO base's early detections are genuine: the car is about 15x4 px at 221 m and the box matches it (IoU about 0.7); no huge or off-target boxes, no prompt artefact. No scoring bug; no earlier numbers change (GDINO tiny 157.6/160.6 m and YOLO-World 142.9/133.5 m stand). New column false_pos_per_frame (target-class boxes, conf>0.3, IoU<0.1 vs GT): GDINO base 0.21, GDINO tiny 0.47, YOLO-World 0.00, DETR 0.17, YOLO11m 0.01, YOLO11x 0.00, Qwen 3B/7B grounding 4.8/4.6 (repeated and hallucinated boxes). The GDINO base first-detection distance is still limited by the first frame at 220.9 m.
