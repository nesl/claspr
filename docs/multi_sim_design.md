# Design note: adding AlpaSim and NAVSIM to CADET

Status: draft for review. Docs only. Nothing was installed, downloaded or run on a GPU for this note.
Date: 2026-12-16. Facts about the two simulators come from their public pages, read on this date. Anything not confirmed is marked UNVERIFIED.

## 1. Summary

- Both simulators fit CADET if each one stays in its own container and talks to CADET only through a small adapter. CADET itself is pinned to Python 3.8 and a CARLA 0.9.10 client, and both simulators need a much newer stack. In-process adapters are not an option.
- NAVSIM is the cheap one. It is a replay benchmark, not a simulator that runs a world. It matches CADET's existing `dataset` source. Do it first.
- AlpaSim is the real closed-loop simulator. The clean seam is its driver gRPC service. A CADET "driver proxy" sits there and sends frames over the shaped link to the policy. The hard part is time: AlpaSim's simulated clock does not run while CADET waits for the link, so link delay has to be fed back as simulated planner delay.
- Memory is the main constraint on our hardware. Alpamayo 2 Edge (peak 12 GiB reported) fits the 3090 Ti. Alpamayo 1.5 plus the renderer on one 48 GB card is tight. Alpamayo 2 Super (72 GiB peak reported) needs the H100.
- First milestone: NAVSIM `warmup_two_stage` with a trivial agent through CADET (about 1.2 GB of sensor data), then one AlpaSim scene with Alpamayo 2 Edge reached through the proxy.

## 2. What CADET looks like today (main, commit 9e1191a, 2026-11-05)

Which copy is the base: the public main branch is the newest line. The local demo checkout (commit 29393533, 2026-11-03) lacks the `dataset` and `live` sources and `cadet/analysis`, so it is older than main, though newer than the 2026-10-29 snapshot. Use main as the base and clone fresh.

The pieces that matter for a simulator:

- **Source interface** (`cadet/core/source.py`): `open`, `next_frame`, `close`, `metadata`, plus optional `prepare`, `await_scene`, `exhausted`. A `Frame` is an image plus a meta dict. Sources are chosen by `source.kind` in the config (`carla`, `replay`, `synthetic`, `live`, `dataset`), built in `cadet/sources/__init__.py`, and typed in a discriminated union in `cadet/config/schema.py`.
- **Simulator lifecycle** (`cadet/sim/containers.py`, `scenario_launcher.py`): `SimSide` with `start`, `wait_ready`, `start_scenario`, `stop`, `status`. It starts a run-scoped container on a private docker network, so simulator control traffic never crosses a shaped link. Containers carry the `cadet-` name prefix so crash recovery can sweep them. This is the model for any new simulator.
- **Roles** (`cadet/roles`): the client pulls frames from the source and sends them to the server over the transport. The server runs the pipeline stages. A stage is `process(msg) -> msg` (`cadet/pipeline/stage.py`), registered by name. Messages carry frame id, simulator time, wall time and a stamp at every stage entry and exit.
- **Gate on features** (`cadet/config/implemented.py`): a config option the code cannot run is refused. `source.kind` is a whitelist and `source.sync_mode` accepts only `True`. A new simulator adds its kind there.
- **Existing precedent for a model-evaluation source**: `cadet/sources/dataset.py` replays samples that carry ground truth in the frame meta. NAVSIM follows this pattern.
- **Constraint**: the CADET image is Python 3.8 with pinned numpy, torch 2.4.1 and a CARLA 0.9.10 client (`requirements.txt`).

Gaps the two simulators expose:

1. A frame is one image. Both simulators need several cameras, a history of frames, ego motion and a text or route command. `Frame.meta` can carry them, but the wire codec must be checked for payload size and multi-image messages.
2. The client loop is pull-based and assumes the source never waits on the reply. A closed-loop simulator waits for the action before it advances.
3. Simulated time and wall time are separate fields in `Message`, which helps, but nothing feeds measured latency back into the simulator.

## 3. NAVSIM

### What it is
A data-driven, non-reactive planning benchmark (NeurIPS 2024 datasets track). The agent sees recorded sensor data and returns a short trajectory. The score is computed from the trajectory and the recorded scene. Current line is v2 (main branch; v2.2 on 2025-04-28 was the 2025 challenge devkit; last changelog entry 2025-09-29). v1 and the `navtest` leaderboard are on the `v1.1` branch. v2 adds the Extended PDM Score and a two-stage "pseudo-simulation" (CoRL 2025).

### How it runs
Plain Python, no simulator process. A conda environment from `environment.yml`, five environment variables for data roots, and a runner that loads scenes, calls the agent, caches map and metric data, and scores. No container is shipped (UNVERIFIED: the Python version in `environment.yml` was not read; check before choosing the base image).

### How a policy plugs in
Subclass `AbstractAgent`: `name()`, `initialize()`, `get_sensor_config()`, `compute_trajectory(AgentInput) -> Trajectory`. Learning agents instead give feature builders and `forward()` returning `[B, T, 3]` (x, y, heading). The planner is called once per observation and keeps no state between calls, which maps directly onto a CADET request and reply.

### Inputs and rates
- Eight cameras, a merged lidar from five sensors, ego status (pose, velocity, acceleration) and a discrete command (left, straight, right).
- History is 2 s at 2 Hz (4 frames). Logs are downsampled to 2 Hz.
- Output trajectory is scored over 4 s at 10 Hz (interpolated if the agent differs).

### Closed loop and async
Not closed loop. Stage 1 uses the real observation, one planner call, then a 4 s rollout of that trajectory with a kinematic bicycle model and LQR, reactive IDM background vehicles, logged pedestrians. Stage 2 uses pre-rendered synthetic observations (Gaussian splatting, built offline around the expert endpoint). About 12 per scene on average, so about 13 planner calls per scenario. Final score is stage 1 score times a distance-weighted stage 2 score. Async does not apply, and the planner never feeds back to the world between calls.

Consequence for CADET: network delay changes nothing in the score unless we choose to model it. Any latency study needs an explicit rule, for example evaluating the agent on an observation that is `delay` old, or counting a missed deadline as a stale or default trajectory. This is a decision for the user (section 9).

### Adapter proposal
- New source `kind: navsim` (a second dataset-style source): walks a split, emits one frame per call carrying `AgentInput` pieces in `meta` (camera arrays, lidar optional and off by default, ego status, command, scene token, stage and synthetic-view id).
- New server stage `impl: navsim_agent`: loads a NAVSIM agent by class name and returns a `Trajectory`. Runs in a NAVSIM image, so the whole server role for this app is one image.
- Scoring is not done in the run. The run writes trajectories keyed by token. A separate post-run step calls NAVSIM's metric code, and the result is added to the run's task-level numbers next to the latency numbers.
- The source needs the metric cache and synthetic frames for two-stage splits, so it must only enumerate them. It must not reimplement them.

### Resources
- Compute: planner inference only. A light agent (Transfuser class) is small. Memory depends on the agent.
- Data sizes (NAVSIM splits page): navtrain 14 GB logs plus 445 GB sensors (300 GB without history); navtest 983 MB plus 223 GB; navhard_two_stage 892 MB plus 31 GB; warmup_two_stage 27 MB plus 1.2 GB; private_test_hard_two_stage 14 MB plus 11 GB; OpenScene trainval over 2000 GB, test 217 GB, mini 151 GB. Maps are extra and their size was not stated.
- No raw data in git. Datasets go on the SSD per the SOP.

### Licence
- Code: Apache 2.0.
- Data: inherits nuPlan and OpenScene terms. OpenScene is CC BY-NC-SA 4.0 plus the nuPlan non-commercial licence. Fine for research, no commercial use, share-alike on derived data. Read the nuPlan terms before the download.
- Model weights: per agent. Baseline checkpoints are published by the NAVSIM authors.

## 4. AlpaSim

### What it is
NVIDIA's open research simulator for closed-loop testing of end-to-end driving policies (NVlabs/alpasim, Apache 2.0, last push 2026-12-15). Latest tagged release: v2026.12 (2026-12-10). The changelog mostly describes dated "public syncs" (4 Dec, 27 Nov, 11 Aug 2026 and earlier). Scenes are neural reconstructions of real drives. The default renderer is NuRec 26.10 and needs driver R580 or newer. Video-model renderers (OmniDreams, Cosmos3 Sim-Auto) exist as options.

### How it runs
One container per service, started by a wizard (`alpasim_wizard`): `runtime` (central, drives the loop, logs), `renderer`, `controller` (vehicle model and trajectory-tracking MPC), `physics`, `driver` (the policy), optional `trafficsim`, and `eval` (outside the loop, computes metrics from logs). Services talk gRPC (protos under `src/grpc/alpasim_grpc/v0`: egodriver, sensorsim, controller, physics, traffic, runtime, video_model, logging). Single machine runs use docker compose with `topology=1gpu`. Cluster runs use SLURM. Services may sit on different machines if the runtime knows their addresses and the filesystem mounts hold the files. Host tooling needs CUDA 12.8 or newer, the container toolkit, `uv` 0.9.17 or newer and a Rust toolchain.

### How a policy plugs in
The driver is a gRPC server (`EgodriverService`). The runtime sends a drive session, then `DriveRequest` messages with camera images, ego trajectory history, route and navigation text, and ground truth where enabled. The driver answers with either a trajectory in the rig frame or timed actuation commands (front wheel angle and longitudinal acceleration). The driver must cover the interval between calls plus planner delay, or the runtime raises an error. Built-in drivers: Alpamayo 1, Alpamayo 1.5, Alpamayo 2 Edge, Alpamayo 2 (Super), VaVAM, and a provisional Transfuser. The exact base class for a custom driver is in `src/driver/README.md` and `docs/PLUGIN_SYSTEM.md`, which I did not fully read (UNVERIFIED).

### Inputs and rates
- Camera count, resolution and rate are configurable (`cameras=...` presets; 1cam_1080 exists). Alpamayo runs reject images under 320x576.
- Alpamayo 2 Edge example: six cameras, 22 sampled images over 2 s, 20 ego poses, turn text; output 64 poses at 10 Hz.
- Alpamayo 1.5 model card: four cameras, 4 frames each at 10 Hz, ego history 16 waypoints, output 64 waypoints (6.4 s) at 10 Hz.
- Scenes are about 20 s long. The 26.10 scene set has 7 cameras.

### Closed loop and async
Closed loop is the point. Since 2026-03-10 the runtime loop is event based rather than a fixed sequential step, and evaluation runs in its own thread (2026-04-03). Planner delay is modeled. Whether the runtime can also be driven with the simulated clock held while an outside system adds wall-clock delay is UNVERIFIED. Read `docs/DESIGN.md` and the runtime proto before building.

### Adapter proposal
Put CADET at the driver seam.
1. A `driver proxy` container implements `EgodriverService`. For each `DriveRequest` it builds a CADET `Frame` (all cameras, history, ego poses, command in `meta`), sends it through the CADET client role over the shaped link, waits for the server role to return a trajectory, and answers the runtime.
2. The server role runs the real policy in its own container on the node the experiment names (device, edge or cloud). A stage `impl: alpamayo_policy` wraps the model, or wraps the stock AlpaSim driver unchanged so we measure the same code the benchmark uses.
3. Time handling is the core design point. Measured link plus compute latency is added to the simulated clock as planner delay, so the world moves on while the answer travels. If that is not possible, the fallback is wall-clock-coupled stepping, and the run is slower than real time but still correct.
4. A `source.kind: alpasim` config block holds the wizard topology, driver name, scene list, camera preset and the GPU index per service. `SimSide` gets an AlpaSim variant that starts the wizard services on the plumbing network, in the same lifecycle as the CARLA one.
5. Metrics: AlpaSim's own eval gives task numbers (collisions, off road, progress). CADET gives link and stage latency. The run record joins them by scene and step.

The proxy is the only new code on the AlpaSim side. The client role loop changes: the source must become reply-driven (the simulator asks, CADET answers) instead of free running, because the simulator is the clock. This is a new client loop mode, off by default.

### GPU memory and compute
Reported numbers, mixed in quality:

| Item | Reported need |
|---|---|
| Alpamayo 2 Edge | tested on H100 80 GB; model card recommends at least 16 GB; measured peak 12.06 GiB (22 images, BF16, batch 1, 6 candidates) |
| Alpamayo 1.5 (10B class) | model card: at least 24 GB; AlpaSim tutorial: about 40 GB; about 60 GB with classifier-free guidance |
| Alpamayo 2 Super (34B) | tested on H100 80 GB; measured peak 72,115 MiB |
| NuRec renderer | no figure given |
| OmniDreams renderer | about 48 GB with VaVAM, about 96 GB with Alpamayo 1.5 |

Placement for our hardware (the tier names are from the project's own layout):

- 3090 Ti 24 GB: Alpamayo 2 Edge alone fits. Good place for the policy in an edge or device-proxy role.
- A6000 48 GB: Alpamayo 1.5 BF16 fits with the 40 GB tutorial figure but leaves about 8 GB. Run the renderer on a different card, or place the driver here and the renderer on the 3090 Ti. Do not put both on one card until a measurement says it fits.
- H100 on the other host: Alpamayo 2 Super, and any video-model renderer comparison (OmniDreams with Alpamayo 1.5 at 96 GB is beyond 80 GB, so skip it).
- Renderer memory is the unknown that decides all this. First task of milestone 2 is to measure it.

### Data
- Scenes: dataset `PhysicalAI-Autonomous-Vehicles-NuRec` on the model hub. Main branch (26.10): 1,601 scenes, 1.81 TB, about 1.1 GB each (my division, not published). Branch 26.04: 1,607 scenes, about 2.9 TB, 6 cameras. A small sample set is also in the repo through large-file storage. For this project use a short list of scenes, not the full set.
- Scenes are gated: the dataset licence must be accepted and a read token set.

### Licences and gating
- Code: Apache 2.0.
- Scene data: NVIDIA Autonomous Vehicle Dataset License Agreement. It limits use to internal AV and automated driving development and expires 12 months after download. Whether academic research fits "internal development" needs a decision from the user. Do not redistribute scenes or derived renders.
- Alpamayo weights: OpenMDW-1.1; code Apache 2.0. Gating is inconsistent in the sources. The AlpaSim tutorial says Alpamayo 1.5 needs licence acceptance for both the 1.5 model and a Cosmos-Reason2-8B model; the Alpamayo 1.5 model card page did not show gating. Edge and Super pages did not say. Treat as gated until a download test says otherwise.

### What exists publicly (verified)
- Alpamayo 1.5 10B (BF16, card dated 2026-03-19, about 11B parameters in the file metadata).
- Alpamayo 2 Super, 34B by the description (36B in file metadata), model card dated 2026-08-04.
- Alpamayo 2 Edge, 2B class (about 3B in file metadata, BF16), model card dated 2026-11-10, AlpaSim driver added 2026-11-27.
So both Alpamayo 2 variants are public, and both have AlpaSim drivers.

## 5. Where each fits in CADET

| Question | NAVSIM | AlpaSim |
|---|---|---|
| Source kind | `navsim`, dataset style | `alpasim`, reply driven, with `SimSide` variant |
| Who is the clock | CADET (replay) | the simulator |
| Policy call | one request per observation | one request per control step |
| Loop | open loop, two-stage pseudo closed loop | closed loop |
| Latency affects score | only by an explicit rule | yes, through planner delay |
| Image | one NAVSIM image | AlpaSim stack, driver proxy plus policy image |
| New CADET code | source, stage, scoring step | proxy, source, `SimSide`, reply-driven loop, delay feedback |

## 6. Integration order

1. Shared groundwork (small): multi-image and multi-array `Frame.meta` on the wire, and a size check on the codec. Add the new kinds to `implemented.py` only when the matching code lands.
2. NAVSIM source and agent stage, with a constant-velocity agent and the `warmup_two_stage` split. Compare the CADET score with the devkit's own score on the same scenes: they must agree.
3. NAVSIM with a real learned agent on a GPU node, then a delay rule if the user wants one.
4. AlpaSim stock tutorial run, unchanged, on one scene with Alpamayo 2 Edge. Record renderer and driver memory.
5. Driver proxy with zero network shaping. Must reproduce step 4 results within noise.
6. Add the shaped link and the delay feedback. Then the policy on a second node.
7. Larger models (Alpamayo 1.5 on the A6000, Super on the H100).

## 7. Risks

- Stack mismatch: both simulators need newer Python and CUDA than the CADET image. Mitigation: separate images, gRPC and the CADET transport between them. Do not touch the pinned CARLA environment.
- Simulated clock versus wall clock (section 4). If the runtime cannot be held, closed-loop latency results are invalid. Check this before any proxy code.
- Renderer memory unknown, so the placement above may change.
- Licence on scene data (12 month expiry, internal use wording) and possible gating on model weights can block a download on a given day.
- Trajectory conventions: NAVSIM outputs x, y, heading at its own horizon and rate. AlpaSim policies output rig-frame poses with rotation matrices at 10 Hz. A converter is easy to get subtly wrong. Test it on a known trajectory.
- Payload size: six to eight camera images per step through CADET's transport may dominate the link measurement. The codec choice (raw, JPEG) becomes part of the experiment and must be recorded in the run meta.
- Repo is moving fast: AlpaSim publishes dated syncs roughly every few weeks, so pin a tag (v2026.12) and record it.
- Support for a pinned older NAVSIM line: v2.2 or the `v1.1` branch must be chosen up front, because splits and metrics differ.

## 8. Minimum first milestone

M1 (about 2 days of work): NAVSIM through CADET.
- `kind: navsim`, stage `navsim_agent`, constant-velocity agent, `warmup_two_stage` split (about 1.2 GB sensors plus maps).
- Pass: CADET run produces trajectories whose NAVSIM score equals the devkit's score on the same scenes, plus a per-frame latency table through one shaped link.

M2 (about 3 days, after M1): AlpaSim stock run with Alpamayo 2 Edge on one scene on the 3090 Ti, with measured memory per service, then the proxy with no shaping.
- Pass: proxy run matches the stock run's trajectory within numeric noise, and a deadline miss is recorded when the link is made too slow.

These are my estimates, not measurements.

## 9. Open questions for the user

1. "World-action models" for NAVSIM: which models are meant? The design above takes any `AbstractAgent`. If the target models are not in NAVSIM's agent format, an adapter is needed per model.
2. Should network delay change the NAVSIM score? If yes, which rule: stale observation, deadline miss with default trajectory, or only report latency beside the score.
3. Is academic research covered by the scene data licence ("internal AV development", 12 month expiry)? Who accepts it, and on which account?
4. Which scene count and which Alpamayo variants are the target? This sets disk (about 1.1 GB per scene) and whether the H100 host is needed.
5. Is it acceptable for the AlpaSim runtime clock to be held while CADET delays are added, and is slower than real time acceptable for the first runs?
6. May the proxy wrap the stock AlpaSim drivers unchanged (preferred), or should CADET host its own copy of the policy code?
7. Alpamayo 1.5 gating: has the A6000 copy been obtained under an account that accepted both licences, and does it carry the Cosmos-Reason2-8B dependency?

## 10. Sources (public pages read for this note)

- AlpaSim README, design, tutorial, onboarding, driver README, changelog and releases (NVlabs/alpasim on GitHub).
- NAVSIM README, agents, install and splits docs (autonomousvision/navsim on GitHub), and the pseudo-simulation paper (arXiv 2506.04218).
- Model cards for Alpamayo 1.5 10B, Alpamayo 2 Edge, Alpamayo 2 Super and the NuRec dataset card on the model hub.
- OpenScene dataset card for its licence.
