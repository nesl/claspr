# Orin idle power baseline and active power per rung

Idle baseline: 10 min of tegrastats at 1 s (597 samples, 14:53-15:03 on 12-15), MAXN, GPU 1300 MHz, nothing of ours running (our YOLO service stopped; the Orin lock held by this run). Other processes seen (ps): only system kernel threads/daemons plus one `python` of the Orin user (about 1 % CPU, 2 % RAM, started at the beginning of the window, not ours: the cc agent's idle detector server); GR3D 0 % (max 10 %). Temperatures (mean): GPU 42.8 C, CPU 47.7 C, tj 47.7 C (max tj 48.3 C). Raw: results/orin_idle/idle.tegra, ps_before.txt, ps_after.txt; stats csv: orin_idle_power.csv.

| rail (mW) | mean | p50 | p95 | max |
|---|---|---|---|---|
| VDD_GPU_SOC | 4771.7 | 4769.0 | 4769.0 | 5961.0 |
| VDD_CPU_CV | 1601.1 | 1589.0 | 1590.0 | 3179.0 |
| VIN_SYS_5V0 | 3240.1 | 3235.0 | 3235.0 | 3848.0 |
| sum of the three (module-level estimate used in all Orin power numbers) | 9612.9 | 9593.0 | 9596.0 | 11796.0 |

Note: the rails update slowly in tegrastats, so p50 and p95 of the idle rails are nearly equal (quantised readings); the sum is the quantity used everywhere (VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0; VIN_SYS_5V0 is the 5 V system rail, not the whole-board input, so absolute watts are a proxy).

## Active power per rung = mean rail sum during the run minus idle (9.61 W)

Profiling runs (back-to-back inference on the Orin, 200 timed calls per rung, runners/orin/profile_orin.py; their own idle capture was 9.6-9.7 W, consistent with this baseline):

| rung | rail sum mean (W) | active (W) | GR3D mean (%) | server total p50 (ms) |
|---|---|---|---|---|
| gdino_tiny | 39.5 | 29.9 | 88 | 590 |
| qwen3b_decision | 39.4 | 29.8 | 66 | 508 |
| qwen3b_grounding | 40.5 | 30.9 | 93 | 10269 |
| yolo11m_pt16 | 17.8 | 8.2 | 21 | 29 |
| yolo11m_pt32 | 21.5 | 11.9 | 32 | 28 |
| yolo11m_trt | 17.5 | 7.9 | 17 | 12 |
| yolo11n_pt16 | 13.4 | 3.8 | 8 | 24 |
| yolo11n_trt | 14.7 | 5.1 | 14 | 8 |
| yoloworld_x | 22.1 | 12.5 | 30 | 44 |
| simlingo_actiononly_base | 33.0 | 23.4 | 63 | 299 |
| simlingo_actiononly_merge_sdpa | 29.7 | 20.1 | 44 | 151 |

SD timed batches (sd agent, per-episode window means of the Orin service `server.tegra`, results/SD/orin_tegra/orin_power.csv, rails summed):

| policy | rail sum mean (W) | active (W) |
|---|---|---|
| always_device (YOLO11m TRT service, 10 fps stream; 9 episodes) | 11.9 | 2.3 |
| arbiter (Orin used only in EMERGENCY, about 15 % of frames; near-critical, 6 episodes) | 10.1 | 0.5 |

Reading: the continuous-inference rungs draw 4-30 W above idle (Grounding DINO and the VLMs about 30 W, YOLO11m TRT about 8 W), whereas a 10 fps YOLO11m stream that the service only works on for 31 ms per frame draws 2.3 W above idle; the arbiter saves 1.8 W (about 80 %) of that by not using the Orin outside EMERGENCY. The SD windows include the idle service between frames and between episodes, so these are relative-energy numbers.
