# Feasibility notes: AlpaSim, Alpamayo 1, Epona

| Item | VRAM / disk | Runs on flash? | CARLA 0.9.15 compatibility | Setup effort |
|---|---|---|---|---|
| Alpamayo 1 (10B VLA) | >=24 GB VRAM; ~22 GB weights | Yes, on the A6000 (49 GB). The 3090 Ti is borderline (OOM risk) | No native link; needs a custom bridge | 1-2 days |
| AlpaSim (default NuRec renderer) | Not stated; docs say 48 GB (OmniDreams+VaVAM) / 96 GB (+Alpamayo 1.5) for the optional renderer; disk not stated | Unlikely: needs driver R580+ and CUDA 12.8+ (flash has 550 / 12.4) | None; replaces CARLA with its own sim | 3-7 days, high risk; likely H100 box |
| Epona (2.5B world model) | Runs on one 4090 (24 GB); weight size not listed; NuPlan data is large | Yes (3090 Ti or A6000) | Indirect only (see below) | 1-3 days to run; research-grade to adapt |

## Alpamayo 1
- What it is: ~10B-parameter vision-language-action model producing a trajectory plus a Chain-of-Causation reasoning trace. Inputs are multi-camera video and egomotion history, with no route or navigation input. Output is 6.4 s at 10 Hz (64 waypoints). Source: https://github.com/NVlabs/alpamayo
- Requirements: NVIDIA GPU with >=24 GB VRAM (examples: 3090, 4090, A5000, H100), Linux only, Python 3.12, `uv sync`, no CUDA version specified. Weights are ~22 GB. Source: same README.
- Gating and licence: HF access requests are needed for both the weights and the Physical AI AV dataset. Code is Apache-2.0 and weights are OpenMDW-1.1. Source: same README; https://www.nvidia.com/en-us/solutions/autonomous-vehicles/alpamayo/llm-info/
- Status: the README says the repo is no longer actively developed and points to Alpamayo 1.5 (March 2026) and the Alpamayo Recipes repo.
- Latency: not published (unverified). With a 10B model plus diffusion expert, expect well under 10 Hz. Measure it before committing.
- CARLA fit: write a bridge that renders N CARLA RGB cameras (the model was trained on NVIDIA's rig, so a camera-layout and domain gap is likely), keeps an egomotion history, and converts waypoints to throttle/brake with a PID. The reasoning trace is useful as a log. Re-planning at a few Hz is slow for emergency braking, so treat it as a planner under a fast safety controller. The CARLA fit is my assessment, not documented.

## AlpaSim
- What it is: open microservice (gRPC) closed-loop AV simulator with driver, controller, physics, trafficsim, eval and pluggable renderer services. Apache-2.0. Supported policies include Alpamayo-R1, Alpamayo 1.5, VaVAM and Transfuser. Source: https://raw.githubusercontent.com/NVlabs/alpasim/main/README.md
- Requirements: Docker + Compose + NVIDIA Container Toolkit (flash has these), `uv` >= 0.9.17, a Rust toolchain, driver R580 or newer, CUDA 12.8 or newer. Scenes (NuRec) come from the gated HF dataset `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`. Source: https://raw.githubusercontent.com/NVlabs/alpasim/main/docs/ONBOARDING.md
- Blocker on flash: driver 550.163.01 is below R580. Upgrading means a host driver change (kernel 6.8 is fine in principle, unverified), which affects other users. Container CUDA 12.8 still needs the host driver. Hence "H100 box".
- CARLA fit: neither page mentions CARLA. AlpaSim uses neural reconstructions of real logged scenes, not CARLA maps. An emergency-braking or car-following scenario would need a recorded scene that contains the lead-vehicle behaviour, or custom scene authoring (not documented in what I read). It is an alternative simulator, not a CARLA plugin. Disk and minimum GPU figures are not stated in the sources I could read.

## Epona
- What it is: ICCV 2025 autoregressive-diffusion world model (2.5B: 1.3B spatiotemporal transformer, 1.2B next-frame DiT, 50M trajectory DiT). It predicts the next frame from 10 past frames and ego actions (dtheta, dx, dy), and also plans trajectories (3 s horizon). Sources: https://arxiv.org/html/2506.24113v1 ; https://github.com/Kevin-thu/Epona
- Requirements: Python 3.10 (conda), torch >=2.1 cu121 (compatible with flash's CUDA 12.4 driver), all inference scripts reported to run on a single 4090. MIT licence. Weights on HF `Kevin-thu/Epona` (no gating mentioned, size not listed). Training data are NuPlan and nuScenes. Training used 48 A100 for ~2 weeks, so training and fine-tuning are not feasible on flash.
- Latency (4090): trajectory planning ~0.05 s at 10 sampling steps (about 20 Hz, no video), ~0.3 s DiT at 100 steps. One 512x1024 frame ~0.3 s (10 steps) to ~2 s (100 steps). Source: arXiv above.
- CARLA fit: it is a generative model, not a simulator. Possible uses: (a) front-camera-only planner fed CARLA frames plus ego poses, with the domain gap from real nuPlan footage a major risk; (b) a world-model comparison for predicted futures. Run on the 3090 Ti, leaving the A6000 for CARLA. `test_demo.py` accepts custom data. The fit is my assessment, not documented.

## Recommendation
Epona is cheapest to try. Alpamayo 1 is feasible on the A6000 but a CARLA bridge is the real work, and its latency should be measured first. AlpaSim should go to the H100 box (driver R580 or newer) and is unlikely to serve a CARLA-based experiment. Main risks: CARLA-to-real-camera domain gap, model latency against braking time scales, HF gating delays, and unstated disk requirements (the ~54 GB usable on flash is tight with 22 GB of weights plus datasets).
