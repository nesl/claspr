# Appendix: Orin 640x640 engine runs (not in the main tables)

The main Class C v3 tables use the 544x960 YOLO11m TensorRT FP16 engine for all Orin runs. This folder documents the earlier static 640x640 engine, which produced the dd vs dc discrepancy (dd/none gap RMS 53.6 m vs dc/none 4.7 m).

`orin640_runs.csv`: the two first (dev) runs and a 3-rep repeat of dd and dc (none network, PID, same code, CARLA on GPU0, Orin detector on a second service port).

Verdict: one-off. The dd failure did not reproduce (repeat dd RMS 4.5 / 4.5 / 4.7 m, dc 3.9 / 3.7 / 4.8 m; perception error mean -0.04 to +0.36 m). With the 640 engine the 30 px leader is detected in only about 60% of frames (219-260 of 325), against about 82% (265-270 of 325) with the 960 engine on the same saved frames; the 640 engine also yields occasional false positives (a motorcycle box far from the leader, up to +25 m perception error). In the first dd run a dropout burst longer than the controller's 1 s hold made the ego brake to a stop at t=13.5 s; the leader then left the 640 engine's range and was never re-detected (0 detections after 20 s), which gives the 53.6 m RMS and +4.6 m mean perception error from far-range outliers. The first dc run had the same detection rate in the first 12 s (58% vs 59%) but happened not to hit a burst longer than 1 s.

Frame replay (same JPEG bytes through both engines): the 640 engine returns identical boxes on repeat (60/60 frames), so the service is deterministic; the dd and dc runs call the identical detector client, thresholds (conf 0.1, classes 1,2,3,5,6,7) and depth lookup, and runners/sc has no placement-specific branch.
