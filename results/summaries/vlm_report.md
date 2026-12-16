# vlm agent final report (VLM efficiency ablation)

Main deliverables: `results/summaries/vlm_ablation.md` (protocol, exact prompts, output policy, per-mode tables, findings, 3 proposed live variants, what is left), `vlm_ablation.csv` (79 rows, tier x model x mode x pixels x roi x precision), `vlm_ablation_figs/pareto_orin.png`.

## What ran where
* Tier `orin` (real AGX Orin, MAXN unchanged), ~75 cells in lock-bounded blocks (<= ~3 min per hold, 60 s gap, queue files `analysis/vlm_ablation/queue_orin*.txt`, driver `analysis/vlm_ablation/orin_blocks.py`, one cell = `run_cell.py`, resumable). Models: Qwen2.5-VL-3B (bf16, AWQ), 7B (AWQ), Qwen3-VL-2B (exists, runs), Florence-2 base/large (florence-community port), InternVL3-1B-hf, SmolVLM-256M/500M. Modes: sb_decision, sc_perception, sc_decision, sa_perception (guided decoding), grounding_compact, grounding_long (reference). Axes: pixels 480k/240k/120k, ROI `road`/`road2x`, bf16 vs AWQ. Earlier Orin Qwen-3B decision and long-grounding runs were ingested as the unconstrained references.
* Tier `a6000_edge`: NOT run. Ready: `bash analysis/vlm_ablation/run_a6000.sh` (priority 7 via `runners.a6000_sched`, resumable, queue `queue_a6000.txt`, 64 cells), then `python -m analysis.vlm_ablation.report --raw-orin /mnt/ssd/claspr/vlm_raw/orin --raw-a6000 results/vlm_ablation_raw/a6000_edge --out results/summaries`. Not executed on the A6000: expect small API fixes (claspr-vlm env: vLLM 0.8.5, transformers 4.57). Left for it: 7B bf16, Moondream2, SmolVLM2, bf16 pixel/ROI sweeps for 7B, long-grounding rows for the small models.
* Raw per-frame data (outside git): `/mnt/ssd/claspr/vlm_raw/orin` (copy of the Orin results); Orin working dirs `~/claspr_vlm` and `/dev/shm/claspr_vlm` (volatile).

## Key results
* Compact box on the road ROI upscaled 2x: Qwen2.5-VL-3B bf16 det 0.94 at 1.18 s p90 (full frame 0.62 at 1.57 s); Florence-2-base det 1.00, IoU 0.80, FP 0 at 190 ms; Florence-2-large full frame 0.86 at 374 ms.
* Decision: Qwen3-VL-2B road2x yes-rate 0.84 at 266 ms vs Qwen2.5-VL-3B full frame 0.03 at 507 ms (the far lead car is 15 px). AWQ cuts guided decode 2.6x (14.7 vs 38.2 ms/token), decision latency 10 %, but is not faster for 20-token boxes and is less accurate.
* Numeric distance (MAE 21 to 77 m, within-20 % <= 0.14 on SC) and one-word actions (agreement = always-brake or always-hold) are not usable for control with any model tried. SmolVLM-256M/500M and InternVL3-1B cannot ground at all.
* Full grounding (210 tokens): 10 s (bf16) to 16 s (AWQ) per frame on the Orin; retired from control, kept as the reference.

## Decisions, anomalies, failures (also in docs/internal/overnight_log.md, tag [vlm])
* 7B bf16 cannot be staged on the Orin (15.5 GB weights, shared RAM disk, 1.5 GB rootfs): N/A, left for the A6000. AWQ needed `compressed-tensors` + `loguru` (pip --target in my own dir, 3 MB).
* The Orin root disk hit 100 % around 22:00 because of the `server.tegra` logs of the persistent yolo11m_trt service (not mine); lead notified, my temp/caches/results were moved to /dev/shm; three cells that failed on memory/disk were re-run. Orin RAM was also tight at times (other jobs): two cells skipped after 3 failures and re-queued later.
* Compact prompt v1 ("output [] if none") made Qwen answer `[]` always: prompt v2, cells re-run; v1 results discarded. Long-grounding rows for Qwen3-VL and 3B AWQ are partial (57 / 66 frames, stopped by decision at 16 to 25 s per frame).
* Limitations: no negative frames in the SB set (always-yes undetectable); SC action labels brake-dominated (no "hold"); SA frames partly carry the YOLO overlay; ROI tuned on the evaluation scenario; no tegrastats per block; no live-code changes (the proposed variants need a 3-line hook in `runners/fm/backends.make_backend`, described in the md).
* Not done: Alpamayo reasoning flag (TODO only), closed-loop live runs.
