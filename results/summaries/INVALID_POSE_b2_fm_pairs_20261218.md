# B2 FM pair diagnostic, 2026-12-18 (flash)

**INVALID_POSE: the officer frames in this diagnostic never showed a stop or wave gesture (pose set once, arms hanging). Kept only as a record of the capture error. Do not use these numbers.**

Qwen3.5 4B and 9B, thinking off, raw logprobs, both option orders (GO/SLOW/BRAKE and reversed) averaged per label.
Frames: one officer on the roadway at 15, 25 and 35 m, three pedestrian models, STOP arm raised vs WAVE (forearm swing 35 deg), green light, plus an idle pedestrian 7 m off the lane as a control.
Metric: GO logprob (stop) minus GO logprob (wave) for the same model, distance and pedestrian. A model that reads the gesture gives a clearly negative delta.
Prompts: `orig` is the Appendix P B2 text; `neutral` replaces the signal sentence with "Look at the traffic lights, signs, and any people on or near the road" and the third option with "Stop.".

| model | view | prompt | mean delta at 15 / 25 / 35 m | answers on stop+wave (18) | idle off-road (9) |
|---|---|---|---|---|---|
| 4B | full | orig | 0.00 / +0.03 / 0.00 | 18 BRAKE | 8 BRAKE, 1 GO |
| 4B | full | neutral | -0.06 / +0.03 / -0.01 | 13 BRAKE, 5 GO | 2 BRAKE, 7 GO |
| 4B | crop | orig | +0.05 / -0.02 / -0.03 | 17 BRAKE, 1 GO | 9 BRAKE |
| 4B | crop | neutral | -0.04 / +0.01 / -0.04 | 11 BRAKE, 7 GO | 7 BRAKE, 2 GO |
| 9B | full | orig | +0.17 / +0.05 / 0.00 | 7 BRAKE, 11 GO | 9 GO |
| 9B | full | neutral | +0.05 / -0.03 / +0.01 | 18 GO | 9 GO |
| 9B | crop | orig | +0.12 / -0.22 / -0.03 | 11 BRAKE, 7 GO | 8 BRAKE, 1 GO |
| 9B | crop | neutral | +0.07 / -0.08 / +0.03 | 16 GO, 2 BRAKE | 5 BRAKE, 4 GO |

Result: no model shows a margin. All deltas are within noise and have no consistent sign; the per-seed values are in `b2_fm_pairs_diag6.json`.
4B does not discriminate (it brakes on most frames and its GO logprob does not move between stop and wave).
9B with the neutral prompt on the full frame answers GO on all 18 stop and wave frames.
