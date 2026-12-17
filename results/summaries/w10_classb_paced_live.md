# Class B live check with the control loop paced at 10 Hz

Setup: 40 mph audi.tt, static car obstacle, network none, camera 10 fps, send policy latest_only, warm-up 10, trigger time_window_rate (SB.yaml defaults). New option `--control-hz 10`: one controller step per 0.1 s; default 0 is the old unpaced loop. Cloud: yolo11x on the A6000, run_experiment (as xcheck_B). Device: yolo11m TensorRT on the real Orin through `runners.orin.run_experiment_orin` with `--skip-rtt-probe` (no ping). Seeds 1001 to 1003, CARLA 0.9.15 on its own container. Raw runs: SSD `w10/B_live`, manifest `w10/manifest.sha256`.

Brake-received-to-stop = brake received distance minus stop distance (m). n = 3 per row unless stated, mean (sd, population).

| condition | loop | n | first detection m | brake received m | stop m | brake received to stop m | e2e ms | server ms |
|---|---|---|---|---|---|---|---|---|
| cloud yolo11x, A6000 | paced 10 Hz | 3 | 99.7 (4.1) | 94.5 (3.7) | 60.9 (3.9) | **33.5 (0.3)** | 96.0 (0.5) | 30.1 (2.0) |
| device yolo11m, real Orin | paced 10 Hz | 3 | 96.4 (3.5) | 91.4 (3.7) | 58.2 (3.5) | **33.2 (0.2)** | 95.8 (0.9) | 31.1 (0.1) |
| cloud yolo11x | paced 20 Hz (exploratory) | 1 | 94.9 | 92.0 | 60.4 | 31.6 | 43.5 | 32.2 |
| cloud yolo11x | paced 30 Hz (exploratory) | 1 | 111.5 | 108.3 | 80.5 | 27.8 | 60.8 | 34.8 |
| cloud, unpaced (stored, xcheck_B_40mph_car.md) | unpaced | 5 | 108.5 | 93.8 | 73.7 | 20.1 | 60 | 30.3 |
| device, A6000 padded to Orin times (stored) | unpaced | 5 | 94.4 | 62.2 | 42.9 | 19.3 | 843 | 72.8 |
| Ch3 stored cloud / device | n/a | 10 | 116.1 / 97.8 | 95.7 / 73.0 | 68.4 / 46.4 | 27.3 / 26.6 | | |

Findings
- Verified: the unpaced loop gives 19 to 20 m (stored, n=5 each). That value is a loop artefact: the brake ramp (0.05 per step, target decel 7 m/s^2) advances once per iteration, so the faster the loop, the sooner full brake is reached.
- Verified: pacing at exactly 10 Hz gives 33.2 to 33.5 m (n=3 per placement), NOT the stored Ch3 27.3 / 26.6 m. 10 Hz overshoots Ch3 by about 6 m.
- Exploratory (n=1 each, not for citing): 20 Hz gives 31.6 m, 30 Hz gives 27.8 m. Inferred: the Ch3 value of about 27 m corresponds to a loop of about 30 Hz, not to the 10 fps camera rate. The brake-controller decision is therefore not settled by 10 fps alone.
- Side effect of pacing, verified: frames are sent from the same loop, so each send waits up to 100 ms. Cloud e2e rises from 60 to 96 ms. The paced runs are not equivalent to the stored cloud numbers in latency.
- The real-Orin device (31 ms, TensorRT) is not the Ch3 Orin (73 ms, padded in the stored xcheck): device and cloud first detection are within 3.3 m, so the device-minus-cloud ordering of Ch3 is not reproduced by this device.

Replay comparison (W5 `analysis.replay_eval`, recorded mode, braking curve `configs/braking_curve.csv`, these 6 runs): replay minus live
- gap at brake receipt: cloud -1.9, -3.0, -3.0 m; device -5.5, -3.8, -6.3 m.
- stop gap: cloud +12.1, +11.3, +11.0 m; device +8.7, +10.1, +7.6 m (replay too far).
Cause (inferred from the numbers): the replay braking curve gives 19.2 to 19.7 m braking distance (built from unpaced runs), live paced braking took 33 m. The replay therefore matches the unpaced loop, not the paced one, and needs a braking curve measured with the chosen loop rate.
