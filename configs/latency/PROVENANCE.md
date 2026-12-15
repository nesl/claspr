# Server-time samples

`orin_yolo11m_server_time_ms.txt`: 90 values (ms), one per line. Source: Ch3
Class B results for YOLO11m on the Jetson AGX Orin (labelled `edge` in the
original folders), directory `carla_wrapper/test_edge_2/yolo11m_edge_*_latency_location_log.csv`.
Each value is `server_processing_time` of the brake-issuing row of one run (3 ego
vehicles x 20/40/60 mph x 10 reps, car obstacle). That field runs from frame
receipt (before unpickle) to just before the reply, so it includes the 13 ms
fixed sleep and the model call.

p10 70.3, p50 71.9, p90 75.9, p99 95.5, min 68.2, max 192.1 ms.

Use: `runners/model_server.py --pad-file` pads each processed frame's server time
up to a sample drawn from this list (seeded). Runs that use it are marked
`emulated: true` in `run_meta.json`. Real Orin measurements replace this later.

Only the brake-issuing frame's server time was logged in Ch3, so this is a
distribution over runs, not over frames.
