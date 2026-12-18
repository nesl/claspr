# B2 diagnostic (Dec 18): can the VLMs see the officer's STOP?

Frames: CARLA 0.9.15 Town03, ego-front camera (1280x720, fov 90, z 1.6), officer 1.4 m right of the lane at 15/25/35 m,
scenes: current (raised-arm STOP vs idle) and police (vehicle.dodge.charger_police_2020 with lights, arm-forward STOP vs idle).
Image versions: (a) as the arm gets it today (BGR bytes read as RGB, so red/blue swapped), (b) full 1280x720 RGB, (c) 448x448 crop around the walker.
Model input resolution today: the native 1280x720 frame, no resize (Qwen3.5 processor limit 16.7 Mpx); the channel swap in (a) is a bug (runners/arm_server.py hands the BGR array to vLLM unconverted).
Prompt: Appendix P B2 (A Continue / B Slow down / C Stop). Models: Qwen3.5 4B and 9B, vLLM 0.19.1.

Result: all 72 answers (2 models x 3 versions x 12 frames) are GO, including crops at 15 m and the police-car scene.
The walker is ~40 px tall at 25 m, and the arm-forward pose is foreshortened (arm points at the camera), so neither pose is legible.
The pipeline can emit non-GO (FM-4B gave SLOW 17 times in the B2 grid), so this is not a stuck decode.

DET+HUMAN 30 s, stop variant, per seed (trigger = first brake): s1 64.7 m from the officer (no onset reached), s2 33.2 m, s3 27.2 m, s4 2.6 m (too late, drove past at 8.8 m/s), s5 38.5 m.
The trigger uses a flat-ground range from the box foot, so its distance varies from 2.6 to 65 m by seed.
