# WAM track: Epona planning-only on saved CARLA frames

Status 2026-12-15 evening: install, interface, latency and a first open-loop staleness test are
done (all on the A6000 via the scheduler at priority 4, GPU index 1, each block under 2 minutes).
The SimLingo side-by-side is NOT done (its open-loop interface is not in the repo yet, see end).

## 1. Install

| Item | Value |
|---|---|
| Repo | /mnt/ssd/claspr/epona/repo (Kevin-thu/Epona, commit 69b24c5, MIT) |
| Env | /mnt/ssd/claspr/envs/claspr-epona, python 3.10, torch 2.1.0+cu121 (flash driver 550 / CUDA 12.4: works). Run with `PYTHONNOUSERSITE=1` |
| Weights | HF Kevin-thu/Epona (rev ebeed5a, not gated, MIT): epona_nuplan.pkl 5,183,675,556 B (sha256 49a3f228...), dcae_td_20000.pkl 1,324,577,898 B (sha256 aa3bda2d...); hashes equal the HF LFS hashes. Also available, not fetched: epona_nuplan+nusc.pkl, epona_nuplan+china.pkl (5.2 GB each) |
| Parameters (as built) | STT 1.21 B, trajectory DiT 59 M, DC-AE 324 M (encoder 123 M); the 1.2 B image DiT is not loaded |
| Disk | about 7 GB weights + env on /mnt/ssd; nothing new on / except pip temp |

Incident (logged in overnight_log): the first pip install in the new env saw the user site
~/.local (python3.10) and uninstalled torch 2.14.1, torchvision 0.29.2, triton 3.8.0 from there. I
killed pip and reinstalled exactly those versions with `/usr/bin/python3.10 -m pip install --user
--no-deps` within about 10 minutes; all later installs used PYTHONNOUSERSITE=1. If anything using
the system python3.10 torch misbehaved around 19:00-19:15, that is why.

## 2. Interface (details in docs/wam_epona.md)

Planning-only path: 10 frames -> DC-AE encoder -> spatiotemporal transformer (last frame feature) ->
trajectory DiT (10 flow steps, Euler) -> 15 waypoints (x fwd, y left, yaw ccw deg) at 0.2..3.0 s in
the last frame's ego frame. Frames at 5 Hz (stride 2 on our 10 Hz captures), 512x1024, [-1,1].
Per-frame relative pose history (x, y, yaw) is a model input but, see ablation, hardly used.
`runners/wam/epona_plan.py` (EponaPlanner, CARLA<->Epona frame conversion), `carla_seq.py`
(saved-run loader, scoring, constant-velocity baseline), `delay_test.py` (bench/delay/ablate),
`delay_report.py`. CPU tests: tests/test_wam_epona.py (6 pass: conversions, preprocessing, scoring,
tiny random-weight model shape check).

## 3. Planning latency (A6000, bf16 autocast, 10 steps, 5 sequences x 20 windows = 100 plans)

| Variant | encode | STT | traj DiT | preprocess (CPU) | total p50 | total p90 | first call |
|---|---|---|---|---|---|---|---|
| all 10 frames encoded per plan | 608 ms | 198 ms | 19 ms | 85 ms | 911 ms | 917 ms | 1831 ms |
| streaming (latent cache, 1 new frame per plan) | 66 ms | 194 ms | 19 ms | 7 ms | 286 ms | 287 ms | 1044 ms |

GPU memory: 6.1 GiB weights, peak allocated 10.0 GiB (reserved 11.4 GiB, 10 frames) on the A6000.
The paper's "0.05 s planning" is the trajectory DiT alone; the whole planning path (frames in) is
0.29 s (streaming) to 0.91 s (cold window) here. The two dominant costs are the 1.2 B
spatiotemporal transformer (about 195 ms, 10 frames x 512 tokens) and the VAE encoder. Spread is
small (p90 within 1 percent of p50): the GPU was exclusively held. The bench is a latency
number only (the `crop` mode was used; the choice of preprocessing does not change timings).
A STT KV-cache over frames is not implemented, so 195 ms is the floor of this path.

## 4. Open-loop staleness test (n = 5 SB sequences, 76 actuation times each d)

Sequences: SB 40 mph car, none/5g, screen1/2 reps 1, plus device_emul screen2; 800x600 FOV 60
frames, ego from rest to 17-18 m/s and braking at the end. These are the same scene repeated, so
the 5 sequences are NOT independent samples (effectively one route, one obstacle); n=76 actuation
points per d come from windows 0.5 s apart inside them. Medians with IQR; metrics in
results/summaries/wam/*.csv; definition in docs/wam_epona.md. Epona with full-frame resize
("squash", the better preprocessing, chosen after a d=0 check of three preprocessings: see below):

| d ms | ADE@1s | ADE@2s | FDE@1s | FDE@2s | paired delta FDE@1s vs d=0 | CV baseline paired delta FDE@1s |
|---|---|---|---|---|---|---|
| 0 | 2.67 | 5.26 | 4.38 | 10.17 | 0 | 0 |
| 100 | 3.44 | 6.37 | 5.13 | 11.11 | +0.53 | +0.08 |
| 250 | 4.16 | 7.13 | 5.81 | 12.23 | +1.31 | +0.24 |
| 500 | 5.46 | 8.37 | 8.22 | 14.57 | +3.22 | +0.28 |
| 1000 | 7.91 | n/a | 11.07 | n/a | +5.71 | +0.52 |

At d=0, FDE@3s = 15.7 m (median), almost all longitudinal (lat 1.25 m): the plan is too short.
d>=100 ms cannot be scored at 3 s (the stale plan covers 3 s - d after actuation); d=1000 ms
only up to tau=2 s: those cells are NaN, never extrapolated.
A constant-velocity extrapolation from the same stale poses (no model, no images) has
FDE@1s 0.53 m, FDE@3s 3.05 m at d=0. Epona is far worse than that trivial baseline on these
sequences, so the delay comparison is dominated by the domain gap, not by delay tolerance.

Preprocessing check at d=0 (n=76): FDE@3s squash 15.7 m, centre crop with top offset 0: 19.1 m,
centre crop (offset 100): 21.8 m. Ablation (19 windows): predicted forward distance at 3 s
(true median 49.6 m): real inputs 28.7 m; pose history zeroed 20.1 m; pose history doubled
26.9 m; black images 1.9 m. So the plan is driven by the image (the model infers speed from
the scene) and only weakly by the pose history: it underestimates our ego speed by about 40 percent
(CARLA 40 mph straight road with a distant parked car, a launch from rest), and
the staleness error is mostly this bias times a longer look-ahead (error grows with d because a
stale plan is read at tau+d), not an intrinsic loss from delay.

Answer to the question (world-model tolerance to delay): not supported. In these 5 sequences
(one scene) Epona's error grows by about 0.5 m (100 ms) to 5.7 m (1 s) in FDE@1s versus 0.1 to
0.5 m for a constant-velocity planner, and its absolute error is far above the baseline already
at d=0. Nothing here shows the world model tolerating delay better; the test is mostly sensitive
to the domain gap and to the plan being anchored in the stale frame (no delay compensation).

## 5. Caveats

* Epona was trained on nuPlan (real, 5 Hz, roof camera, about 64 deg HFOV) (+ nuScenes/China for
  other checkpoints); we feed CARLA renders from an 800x600 FOV 60 camera mounted 2.5 m ahead at
  1.8 m, pitch -10, ego a CARLA Audi TT. Resize: squash 800x600 to 1024x512 (as the nuPlan loader
  squashes 16:9); a centre crop to 2:1 keeps the aspect but cuts vertical FOV and was worse.
* No camera intrinsics enter the model; no route/goal input exists in this path (the model plans
  from what it sees).
* A single route, parked obstacle ahead, ego launching from rest: not representative of nuPlan
  traffic; no lateral dynamics (lat error is not informative).
* Plans are stochastic (flow-matching noise): a fixed seed per call, one sample per window.
* Pose history uses CARLA ground truth (not odometry noise).
* SC runs: only video.mp4 and frames.csv exist (no frame dump); not used.

## 6. Not done / state

* SimLingo comparison on the same sequences: runners/simlingo has no open-loop call yet (only
  evaluator patches); SimLingo also expects a 1024x512 FOV 110 camera and route target points, so
  it cannot take these 800x600 FOV 60 frames without a re-render or a documented resize. Not
  attempted; to do if the vla agent exposes a model-call function.
* Interleaved GPU-resident repeats / more sequences (other speeds: only 40 mph frames were saved).
* Raw plans: results/wam/*/plans.npz (git-ignored, in the wam worktree).

Reproduce: see docs/wam_epona.md.
