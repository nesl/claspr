# SB on the real Orin: VLM variants (auto-generated)

| rung | cell | n | collisions | first det. m (mean) | e2e p50 ms | server ms | stop gap m |
|---|---|---|---|---|---|---|---|
| florence2_base_roi | 20 mph person | 5 | 0 | 224.5 | 229.0 | 210.9 | 222.0 |
| florence2_base_roi | 40 mph car | 5 | 0 | 224.5 | 208.6 | 206.7 | 221.3 |
| qwen3vl2b_decision_roi | 20 mph person | 5 | 4 | - | 319.1 | - | - |
| qwen3vl2b_decision_roi | 40 mph car | 5 | 0 | 169.0 | 294.3 | 293.0 | 137.1 |

Note: the orin agent also ran one florence2_base_roi 40 mph car rep1 (08:30, OK; /home/pragya/claspr-wt/orin/results/orin_vlm). It is NOT included here: all 20 rows come from sb_orin_vlm.py (same settings, rep1 with frames).

SUSPECT (Orin runs started at/after 09:44 on 12-16, to be redone after the Orin cleanup): none. All 20 runs started 08:29-09:15 and the driver finished at 09:16.
