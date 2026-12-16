# Phantom rule A under the rate-aware trigger: artefact or real? (agent ph, 2026-12-16)

**Verdict: RULE ARTEFACT (a GT-box bug), not real false-positive triggering, for YOLO-World; for GDINO tiny it is partly real, but the rate-aware trigger did not create the false positives.**

Cause: runs made after the dnn_era batch log the obstacle in `client_events.json["obstacle"]`, and `analysis/phantom.py::_obstacle_bbox` prefers that log over `configs/obstacle_bbox.json`. CARLA reports the walker bounding-box location as (0,0,0) (actor origin at the feet), so the logged walker box centre is 0.93 m too low. The projected GT box sits 10-24 px below the pedestrian (at 45 m: GT y 191-222, pedestrian y 181-199) and IoU with the correct detection is 0.13-0.18 (< 0.3), so rule A flags a correct detection as "no GT match". The dnn_era (`fm1`) runs have no logged obstacle, so they used the config box (centre z = extent z = 0.93, validated against YOLO person boxes, see the note in the config), which is why they looked clean. It is a logging-source difference, not a trigger difference. Car runs are unaffected (logged and config boxes are identical).

## Hand labels (rep 1, all 12 person cells, rate, A6000)

All 12 rep-1 rate runs have annotated server frames in `server_detections/` (detections drawn in green by the server, hit frames only for the saved ones), so no CARLA re-run was needed. The last (second, firing) frame is never saved (the server breaks out of its loop before writing it), so the firing frame itself is judged from its logged box, which was identical (+-2 px) to the box on the preceding k=2-window frame that is saved, except where noted. Each run has exactly one firing event (the run ends at the brake), so "first 5 / last 5 events" became all positive frames of the run (2 for YOLO-World, 2 to 5 for GDINO); 24 of the 36 positive frames were viewed (the 12 firing frames are the unsaved ones). Cyan = corrected GT box.

| run (rep 1) | firing frames | hand label of firing frames | rule A logged bbox (default) | rule A corrected bbox | IoU logged -> corrected |
|---|---|---|---|---|---|
| yoloworld edge 20 | 224,225 | person at the pedestrian, true (2 of 2) | phantom (2 unmatched) | not phantom (0) | 0.17 -> 0.46 |
| yoloworld edge 30 | 157,158 | true (2 of 2) | phantom | not phantom | 0.14 -> 0.44 |
| yoloworld cloud wifi 20 | 223,225 | true (2 of 2) | phantom | not phantom | 0.16 -> 0.47 |
| yoloworld cloud wifi 30 | 151,153 | true (2 of 2) | phantom | not phantom | 0.13 -> 0.49 |
| yoloworld cloud 5g 20 | 222,223 | true (2 of 2) | phantom | not phantom | 0.15 -> 0.44 |
| yoloworld cloud 5g 30 | 154,155 | true (2 of 2) | phantom | not phantom | 0.17 -> 0.46 |
| gdino edge 20 | 96,98 | FP: motorcycle then car box at the same spot on the sidewalk planter, x 442-459 (2 of 2 FP) | phantom | phantom | 0 -> 0 |
| gdino edge 30 | 49,51 | FP: motorcycle on the far right sidewalk, x 450-468 (2 of 2 FP) | phantom | phantom | 0 -> 0 |
| gdino cloud wifi 20 | 99,100 | person at the pedestrian, true (2 of 2) | phantom | not phantom | 0.11 -> 0.46 |
| gdino cloud 5g 20 | 91,92 | true (2 of 2) | phantom | not phantom | 0.10 -> 0.45 |
| gdino cloud wifi 30 | 20,21 | FP: car box on the far left sidewalk (f20 seen); f21 person box x 323-336 is on the left side, 70 px from the pedestrian, frame not saved, FP inferred from its box (2 of 2 FP) | phantom | phantom | 0 -> 0 |
| gdino cloud 5g 30 | 13,14 | FP: motorcycle on the building front at the right, 204 m (2 of 2 FP) | phantom | phantom | 0 -> 0 |

Counts, 12 runs: hand label says 8 runs fully true detections, 4 runs fully false positive (all gdino, 30 mph x3 and edge 20 x1... precisely: gdino edge 20, edge 30, cloud wifi 30, cloud 5g 30), 0 mixed. Rule A (logged bbox) flags 12/12 as phantom (disagrees with the hand label on 8 runs, 16 firing frames). Rule A with the corrected bbox flags 4/12, the same 4 runs as the hand label, frame for frame (0 disagreements). Ambiguous firing frames: none. (Non-firing positives: gdino also has early positives at 170-215 m on sidewalk figures/patches: bicycle, car, motorcycle, "person" next to a pole; those are not the pedestrian, 1 or 2 judged ambiguous (f14 wifi 20, f39 wifi 20: dark vertical figure at the sidewalk edge, maybe a pole or bystander) but none was a firing frame.)

Does the matched frame differ from the firing frame? No: for YOLO-World both firing frames are the same pedestrian 0.1 to 0.2 s apart. The k=2 firing set contains the first and second positive; rate-aware only changes the window, which did not matter here (2 positives total in the whole run, both firing).

Images (crops 240x110 px of the 800x600 frame, upscaled 3x; green = server detections as drawn at run time, cyan = corrected GT): `results/summaries/phantom_rate5/<cell>.jpg`, e.g. `edge_a6000_yoloworld_20mph_person_none_.jpg` (true detection, GT misaligned in the old rule), `edge_a6000_gdino_tiny_20mph_person_none_.jpg` (FP motorcycle/person boxes on sidewalks), `cloud_shared_a6000_gdino_tiny_30mph_person_5g_.jpg` (FP motorcycle). 544 KB in total.

## All runs (not only rep 1): rule A, logged versus corrected bbox

`python -m analysis.phantom_rate5` (also `results/summaries/phantom_rate5.csv`). Cells: SB person, 20 and 30 mph, rate = `_rate` runs (n=5), dnn_era = `_fm1` runs (n=3). "A" = runs flagged phantom of braked; unmatched = firing frames without a GT match / firing frames.

| rung | mph | placement | cond | braked | A logged | A corrected | unmatched logged | unmatched corrected |
|---|---|---|---|---|---|---|---|---|
| yoloworld | 20 | edge | dnn_era | 3 | 1 | 1 | 2/6 | 2/6 |
| yoloworld | 20 | edge | rate | 5 | 5 | 1 | 10/10 | 2/10 |
| yoloworld | 20 | cloud-wifi | dnn_era | 3 | 1 | 1 | 2/6 | 2/6 |
| yoloworld | 20 | cloud-wifi | rate | 5 | 5 | 0 | 10/10 | 0/10 |
| yoloworld | 20 | cloud-5g | dnn_era | 3 | 1 | 1 | 2/6 | 2/6 |
| yoloworld | 20 | cloud-5g | rate | 5 | 5 | 0 | 10/10 | 0/10 |
| yoloworld | 30 | edge | dnn_era | 3 | 0 | 0 | 0/6 | 0/6 |
| yoloworld | 30 | edge | rate | 5 | 5 | 0 | 10/10 | 0/10 |
| yoloworld | 30 | cloud-wifi | dnn_era | 3 | 0 | 0 | 0/6 | 0/6 |
| yoloworld | 30 | cloud-wifi | rate | 5 | 5 | 0 | 10/10 | 0/10 |
| yoloworld | 30 | cloud-5g | dnn_era | 3 | 0 | 0 | 0/6 | 0/6 |
| yoloworld | 30 | cloud-5g | rate | 5 | 5 | 0 | 10/10 | 0/10 |
| gdino_tiny | 20 | edge | dnn_era | 3 | 1 | 1 | 2/6 | 2/6 |
| gdino_tiny | 20 | edge | rate | 5 | 5 | 5 | 10/10 | 10/10 |
| gdino_tiny | 20 | cloud-wifi | dnn_era | 3 | 3 | 3 | 5/6 | 5/6 |
| gdino_tiny | 20 | cloud-wifi | rate | 5 | 5 | 2 | 10/10 | 4/10 |
| gdino_tiny | 20 | cloud-5g | dnn_era | 3 | 1 | 1 | 2/6 | 2/6 |
| gdino_tiny | 20 | cloud-5g | rate | 5 | 5 | 3 | 10/10 | 6/10 |
| gdino_tiny | 30 | edge | dnn_era | 3 | 2 | 2 | 4/6 | 4/6 |
| gdino_tiny | 30 | edge | rate | 5 | 5 | 3 | 10/10 | 6/10 |
| gdino_tiny | 30 | cloud-wifi | dnn_era | 3 | 3 | 3 | 6/6 | 6/6 |
| gdino_tiny | 30 | cloud-wifi | rate | 5 | 5 | 4 | 10/10 | 8/10 |
| gdino_tiny | 30 | cloud-5g | dnn_era | 3 | 2 | 2 | 4/6 | 4/6 |
| gdino_tiny | 30 | cloud-5g | rate | 5 | 5 | 1 | 10/10 | 2/10 |

Pooled over the 6 cells per rung: YOLO-World rate 30/30 -> 1/30, dnn_era 3/18 -> 3/18 (unchanged). GDINO tiny rate 30/30 -> 18/30, dnn_era 12/18 -> 12/18 (unchanged). With the corrected box the two triggers give the same picture: YOLO-World phantom rate about 5 to 15 %, GDINO tiny about 60 to 70 %. The earlier statement "rate-aware fires on false positives in 5/5 runs" does not hold for YOLO-World; the earlier report line "GDINO tiny phantom brakes are detector false positives; the rate-aware trigger does not help" stands (hand-verified on 4 of the 12 rep-1 runs; the other rep-1 GDINO runs are true).

## Corrected rule (option, defaults unchanged)

`analysis/phantom.py`: `_obstacle_bbox(d, meta, bbox="logged")`, `run_frames(d, scn=None, bbox="logged")`, `run_phantom(d, bbox="logged")`. `bbox="config"` always takes the box from `configs/obstacle_bbox.json` (walker centre z = extent z = 0.93 m, validated against detector boxes), ignoring the logged walker (0,0,0). Rule A itself (no GT match, IoU >= 0.3) is unchanged. The trigger is untouched. Proposal for the lead: make `bbox="config"` the default (or, in `_obstacle_bbox`, ignore a logged walker whose bb_loc is all zeros), then regenerate `sb_paper_cells`, `phantom_brake`, orin/SB_long phantom columns (any run since the logged obstacle was introduced is affected for person; cars are not). Old phantom_brake.md rows for person cells made from rate runs, and `sb_paper_cells.csv` phantom_A for person, are overstated until then.

Remaining caveats: (1) the corrected GT box is still taller than the YOLO-World box (about 32 px versus 19 px at 45 m), so IoU is 0.44-0.52, a margin of about 0.15 over the 0.3 threshold; at 20 mph the person is about 7x32 px at brake time. (2) one YOLO-World rate run (edge 20) and the dnn_era 20 mph runs still have 2 unmatched firing frames, unlooked at; they are outside the rep-1 sample. (3) The firing frame image itself is not saved by the server; I judged it from the preceding saved frame and the logged box.

## Candidate decision-log rows (lead to add)

- PROPOSED / H / M: phantom.py default walker box: ignore logged walker bb_loc (0,0,0), use configs/obstacle_bbox.json (centre z 0.93), regenerate all person phantom numbers. Why: logged box 0.93 m too low, IoU 0.13-0.18 on correct detections. Evidence: results/summaries/phantom_rate5.md.
- PROPOSED / H / M: the "5/5 phantom under rate-aware" is a rule artefact for YOLO-World (30/30 -> 1/30 corrected), partly real for GDINO tiny (30/30 -> 18/30; dnn_era 12/18 unchanged); no trigger change warranted.
