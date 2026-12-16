# CLASPR settled decisions

Short dated entries, newest first: decision / reason / evidence. Everything here is final unless explicitly reopened by the user. A wrong conclusion is never edited silently: it gets a WITHDRAWN entry (date, what was wrong, what replaces it). Working proposals and open items live in `docs/decision_log.md`.

## 2026-12-15 D-021 Freeze date
- Decision: freeze experiments Dec 20; Jan 4 advisor review.
- Reason: thesis timeline (IROS 2027 deadline Mar 1; final arbiter sweep Fri Dec 18 night, scope freeze Thu Dec 17).
- Evidence: docs/plan.md.

## 2026-12-14 D-012 Real-device tier
- Decision: the device tier is the real Orin (TensorRT engines built per device); the Ch3 72 ms padding is retired; Thor is added from the advisor's unit; DGX Spark is not needed.
- Reason: real device timings; padded emulation was wrong (real YOLO11m TRT server time is about 18 ms).
- Evidence: results/summaries/orin_*.md.

## 2026-12-14 D-008 Trigger default
- Decision: default trigger time_window_rate (k=2, W = max(0.5 s, 1.2*(k-1)*p90 interval)); fixed W=0.5 s stays as the named condition dnn_era.
- Reason: GDINO tiny on the Orin collided 3/3 with fixed W and 0/3 with the rate-aware window.
- Evidence: results/summaries/orin_fm_rate.md.

## 2026-12-13 D-003 Scope
- Decision: extend the open-loop/closed-loop taxonomy (Classes A/B/C) to DNN -> VLM -> VLA -> WAM; no latency-hiding mechanisms.
- Reason: closes the thesis arc (advisor, Dec 12).
- Evidence: n/a.

## 2026-12-13 D-002 Venue
- Decision: IROS 2027 (Mar 1) instead of RA-L.
- Reason: recognizable venue for the thesis; deadline after the defense. Consequence: no rebuttal, the paper must be complete at submission.
- Evidence: n/a.
