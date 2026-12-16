# Epona (world model) as an offline planner contrast

Epona (ICCV 2025, MIT licence, arXiv 2506.24113) is an autoregressive-diffusion driving world
model. We only use its trajectory-planning path: DC-AE encoder (10 past frames) -> spatiotemporal
transformer (1.21 B) -> 50 M trajectory DiT (59 M parameters as built). No video generation (the
1.2 B image DiT and the decoder are never run or loaded to the GPU path).

## Install (already done on flash)

| Item | Where |
|---|---|
| Repo (MIT) | /mnt/ssd/claspr/epona/repo (clone of github.com/Kevin-thu/Epona, commit 69b24c5) |
| Env | /mnt/ssd/claspr/envs/claspr-epona (python 3.10, torch 2.1.0+cu121, requirements minus nuplan-devkit/deepspeed/tensorboard) |
| Weights | /mnt/ssd/claspr/epona/weights/{epona_nuplan.pkl 5.18 GB, dcae_td_20000.pkl 1.32 GB}; sha256 in /mnt/ssd/claspr/epona/logs/sha256.txt (match the HF LFS hashes) |
| HF repo | Kevin-thu/Epona, revision ebeed5a, license MIT, not gated |

Always run the env python with `PYTHONNOUSERSITE=1` (otherwise pip/imports see ~/.local).

## Interface

`runners/wam/epona_plan.py`: `EponaPlanner(device, num_steps=10).plan(frames, rel_pose, rel_yaw)`.

* frames: exactly 10 RGB uint8 images, oldest first, the last is "now", spaced 0.2 s (5 Hz).
* rel_pose (10,2), rel_yaw (10,1): per-frame ego motion in Epona convention (x forward [m],
  y LEFT [m], yaw counter-clockwise [deg]); row 0 is zero, row i is the motion frame i-1 -> i in the
  frame i-1 ego frame. `carla_to_epona_rel(x, y, yaw_deg)` builds it from absolute CARLA poses
  (flips y and yaw because CARLA is left-handed, y right, yaw clockwise).
* images: resized to 512x1024 (2:1), scaled to [-1,1] (x/255-0.5)*2, bicubic. `prep_frame`:
  mode "crop" (default) centre-crops the 800x600 CARLA frame to 800x400 then scales 1.28x
  (uniform scale, horizontal FOV 60 deg kept, vertical FOV cut from 46.8 to 32 deg);
  mode "squash" resizes the full frame (distorts aspect 1.5x). Epona's nuPlan loader squashes 16:9.
* output: `PlanResult.traj` (15,3) = x fwd, y left, yaw (deg CCW) relative to the last frame's ego
  pose, at t = 0.2..3.0 s; `timings_ms` = preprocess, encode, stt, traj_dit, total.
* sampling steps: 10 (flow-matching Euler; repo config says 100 for the image DiT). The seed fixes
  the initial noise (plans are stochastic otherwise).
* No camera intrinsics are used by the model; the implicit assumption is a nuPlan-like forward
  camera (about 60-65 deg HFOV, roof mounted). The pose history gives ego speed.

## Feeding saved CARLA runs

`runners/wam/carla_seq.py` reads `results/frames/<run>/cap_*.png` + `gt_frames.csv` (10 Hz captures,
ego pose per capture) and takes every second capture. SC runs only keep video.mp4 (no frame dump),
so only SB runs are used for the open-loop tests.

## Run

```
# latency (GPU block, scheduler prio 4)
python3 -m runners.a6000_sched --prio 4 -- env PYTHONNOUSERSITE=1 PYTHONPATH=. \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  /mnt/ssd/claspr/envs/claspr-epona/bin/python -m runners.wam.delay_test --mode bench --out results/wam/bench1
# open-loop staleness test
... -m runners.wam.delay_test --mode delay --out results/wam/delay1
python -m runners.wam.delay_report results/wam/delay1     # table
```
Tests (CPU): `PYTHONNOUSERSITE=1 /mnt/ssd/claspr/envs/claspr-epona/bin/python -m pytest -q tests/test_wam_epona.py`
(the tiny-model test needs the Epona repo; it is skipped if absent).

## Delay-test definition

At actuation time t_a the model gets the 10-frame window ending at the newest frame at least d ms
old (frames and pose history are equally stale). Its plan is anchored at the stale pose; the plan
point for t_a + tau is the plan at (tau + lag) after the stale frame, so a plan only covers
tau <= 3 s - lag (d = 1000 ms covers tau <= 2 s: longer horizons are NaN, not extrapolated).
Errors are in the actuation-time ego frame (longitudinal, lateral) against the logged CARLA ego
path. A constant-velocity extrapolation from the same stale poses is reported as a no-model
reference (`cv_*` columns).
