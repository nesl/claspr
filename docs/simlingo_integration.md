# SimLingo as an end-to-end agent in CLASPR: integration proposal

Status: proposal. Nothing here is integrated. The bring-up numbers come from running the
unmodified SimLingo evaluation harness (plus a timing print) against a CARLA 0.9.15 server.

## 1. What SimLingo is

SimLingo (Renz et al., CVPR 2025; github.com/RenzKa/simlingo) is a vision-language-action model
for closed-loop driving. The released checkpoint (`RenzKa/simlingo`, `epoch=013`) is built on
InternVL2-1B (InternViT vision encoder plus Qwen2-0.5B language model with LoRA); 647 M parameters
in total, 17.6 M trainable LoRA parameters. Dependencies pinned by the repo: Python 3.8.18,
torch 2.2.0, transformers 4.46.3, peft 0.13.2, CARLA 0.9.15. This is the same CARLA and Python
version as CLASPR, so no second simulator build is required. FlashAttention-2 is optional: the
model runs without it ("FlashAttention2 is not installed" is printed, nothing breaks); no nvcc is
needed.

## 2. Inputs and outputs of the agent

Inputs per control step:

| Input | Detail |
|---|---|
| Camera | One RGB camera, 1024x512, fov 110, mounted at (-1.5, 0, 2.0) m relative to the ego. The bottom 30% of the image is cropped (`4.8/16`), the frame is JPEG round-tripped to match the training data, then split by InternVL dynamic tiling into at most 2 tiles of 448x448 plus a thumbnail. Single frame, no history (`T=1`). |
| Navigation | The next two route target points in ego coordinates (from the leaderboard global plan, converted with a GPS/compass fused by an unscented Kalman filter). Alternative `command` mode feeds a text high-level command ("follow the road", "go left at the next intersection in 12 meters"). |
| Language prompt | Text built by the agent: `Current speed: <v> m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. What should the ego do next?`. Optional user instruction or `<SAFETY>` prefix flags exist in the code (interactive path, unused by default). |
| Ego state | Speedometer (m/s), GPS and IMU compass (for the filter and target-point transform). |

Outputs of the model call: 20 route waypoints (the geometric path, ego frame), a set of speed
waypoints (temporal waypoints at 0.25 s spacing), and a generated text string (a short chain-of-thought
description, up to 100 tokens, decoded greedily).

The model does not output actuator commands. The harness converts them (`control_pid`): desired
speed is the distance between two speed waypoints times 2; brake is set when desired speed is below
0.4 m/s or speed/desired speed exceeds 1.1; throttle is a PID on (desired - current speed), clipped
to [0, 1]; steering is a lateral controller that tracks the route waypoints. The result is a
`carla.VehicleControl(steer, throttle, brake)`.

For CLASPR the useful cut point is therefore: model call returns (route waypoints, speed waypoints,
text); a thin controller object (CPU, microseconds) turns them into `VehicleControl`. The controller
and the Kalman filter must stay on the vehicle side for any placement (they need the latest ego
state); only the model call is placed.

## 3. Control rate and execution model

SimLingo's harness runs the CARLA world synchronously at 20 Hz (fixed delta 0.05 s). The agent is
called every world tick and runs the full model every tick, so the intended control rate is 20 Hz and
the model is not real-time on this hardware (see section 7): the simulator is paced by the agent
and the sim/wall ratio is about 0.05. This is a property of the harness (the world waits for
the agent) and is the main mismatch with CLASPR, whose SB client keeps the world running while frames
are in flight.

Note that the language decode in the released code uses no KV cache (`greedy_sample` re-runs the
whole sequence for every new token), so latency grows with the number of generated tokens. A cached
decode would be a straightforward optimisation but changes the measured latency, so it should be a
labelled variant, not the default.

## 4. Latency measurement points

Proposed stages (all timestamps on the vehicle clock, CUDA-synchronised where the model is local):

1. `t_capture`: CARLA camera frame timestamp (sensor callback).
2. `t_pre`: preprocessing done (crop, JPEG round trip, tiling, normalisation, tokenisation, prompt
   assembly): measured here as `tick_ms` (about 18 to 33 ms, CPU).
3. `t_prefill_end`: vision encoder plus embedding of the prompt and image tokens, and the first
   LLM forward over the full sequence.
4. `t_decode_end`: end of the greedy text decode (N tokens).
5. `t_head`: final forward with the driving query tokens, output heads give waypoints.
6. `t_act`: `VehicleControl` applied.

In the released code, steps 3 to 5 are one `model(...)` call without separate hooks. To split
preprocess / prefill / decode / head, add CUDA-event timers inside `DrivingModel.forward` (a
wrapper subclass, not an edit of the repo). The bring-up measured only the sum of 3 to 5
(`model_ms`) and `tick_ms`.

## 5. Placement and the delay line

CLASPR's placements (device, edge, cloud) map to where the model call executes; the network delay line
wraps the model call exactly as it wraps YOLO today:

```
vehicle process (CARLA client, filter, controller)        placed process (model server)
  camera frame + state  ---- uplink delay line ---->       preprocess + model
  VehicleControl        <--- downlink delay line ---       waypoints + speed waypoints (+ text)
```

Uplink payload: the cropped camera frame (JPEG, about 50 to 150 kB at 1024x512), the prompt string,
target points and speed (bytes). Preprocessing can run on either side; running it on the server
reduces uplink bytes only if the frame is sent as JPEG, which the model wants anyway. Downlink payload:
about 40 floats plus the text (under 1 kB). The model output is waypoints, so the vehicle can run the
controller locally on the returned path at the actuation tick; this also allows the same
"stale plan" treatment as for SB (apply the last plan until the next one arrives).

Device placement needs a TensorRT/ONNX or at least a bf16 PyTorch build on the target SoC; at 647 M
parameters with a non-cached autoregressive decode it is expected to be far from real-time on an Orin.
Device emulation should therefore follow the existing scheme (pad the server time with a measured
Orin latency table), and this table has to be measured on the target hardware.

## 6. Changes needed in the CLASPR client

| Area | Needed change |
|---|---|
| World mode | The SB client is asynchronous (world free-running). SimLingo was trained and evaluated with a synchronous 20 Hz world. Two options: (a) run SimLingo in synchronous mode and add the measured model-plus-network latency to the world clock (slow-down factor logged as sim/wall ratio), as the SC client does; (b) free-running world with a latest-only send policy, where the vehicle applies the previous plan while a new frame is in flight. (a) is the faithful evaluation; (b) is what CLASPR measures for SB. Both should be offered, with the mode recorded in the log. |
| Sensors | One RGB camera with SimLingo's geometry (1024x512, fov 110, pose above), plus GPS, IMU, speedometer. The SB camera (fixed pose and resolution) is not reusable as is. Multi-camera is not needed (the config lists extra cameras but `num_cameras = [0]`). |
| Route spec | A leaderboard-style global plan (waypoint list with road options) is required to produce target points. SB and SC define a straight drive; a route file with the spawn and goal (a short XML or an in-code list) and the agent's route planner (`RoutePlanner`) would be reused. |
| Scenarios | SB: ego drives straight at fixed speed towards a hazard; SimLingo needs to be told nothing but the route and speed; the safety response (brake) is produced by the model itself through the speed waypoints. The braking latency metric is unchanged. SC: the leader is a normal vehicle in front of the ego; gap keeping must emerge from the model, there is no target-gap input. The language prompt could carry a gap instruction, but the released model was not trained for that: expect poor gap tracking and report it as a limitation, not a bug. |
| Control | Reuse SimLingo's `control_pid` unchanged (do not substitute the CLASPR PID), so that the placement experiment measures the model, not the controller. |
| Logging | Extend the log schema with `stage_ms` columns (preprocess, prefill, decode, head), `n_tokens`, `model_variant`. |
| Process model | The model server must be started once (model load takes tens of seconds, not timed separately here) and kept alive across runs; the first step takes about 1.1 s even after load (CUDA kernel warm-up). Exclude warm-up from timing as for YOLO. |

## 7. Measured numbers (bring-up)

See section 9. Headline: the model call takes about 1 s per step (p50 962 ms) on an RTX A6000 with
the GPU lock held, peak allocated GPU memory is 2.1 GB (torch, bf16), preprocessing is about 22 ms
(p50) on CPU, and the simulator-to-wall ratio was 0.047.

## 8. Risks and open questions

1. Real-time: about 1 s per control step at a nominal 20 Hz is a 20x gap. All "latency" experiments with
   this model are dominated by compute, not network. A KV-cached decode, a shorter text budget, or
   disabling the chain-of-thought (`use_cot=False` makes the prompt "Predict the waypoints", which
   the checkpoint was also trained on) would cut compute. This is a research question: what is the
   accuracy cost of each?
2. Evaluation fidelity: the model was trained against a synchronous world; adding latency in a
   free-running world is out of distribution (stale plan, ego motion between capture and actuation).
   The delay-line experiment should state which mode it uses.
3. Weights and licence: weights are on Hugging Face (about 2.6 GB for the inference file, plus
   InternVL2-1B 1.8 GB). Licences of the repository and dataset need a check before any
   redistribution; nothing from the repo is committed here.
4. SB and SC are not in the Bench2Drive scenario set. Closest Bench2Drive analogues
   (DynamicObjectCrossing for SB, ParkedObstacle or Accident for avoidance; no leader-follower with a
   speed profile) are not equivalent. A SimLingo run on the SB scenario is an out-of-distribution test
   of the model, which is itself a finding but must not be confused with the benchmark score.
5. Town coverage: the CARLA docker image has the default towns; routes in Town12/13/15 need the
   AdditionalMaps package (not downloaded here). SB/SC use Town01 and run as is.
6. The evaluator in the repo starts its own CARLA server; it needs a two-line patch to attach to an
   existing one (see `runners/simlingo/patch_evaluator.py`). The patch and a timing print are
   applied to a local clone, never committed to the repo.
7. Version pins: numpy 1.23 and torch 2.2 match claspr-core; a separate env (`claspr-simlingo`)
   was nonetheless used because transformers 4.46.3 and peft 0.13.2 differ from other tracks.

## 9. Bring-up record

Setup: CARLA 0.9.15 (docker image carlasim/carla:0.9.15) on the RTX 3090 Ti, port 2400, model on
the RTX A6000. Harness: the repository's Bench2Drive leaderboard evaluator and `LingoAgent`
(`team_code/agent_simlingo.py`), unmodified except for two patches (attach to an existing server;
CUDA-synchronised timing print), applied by `runners/simlingo/patch_evaluator.py`; launch with
`runners/simlingo/run_route.sh <route.xml> <out_dir>`.

| Item | Value |
|---|---|
| Route | Bench2Drive `bench2drive_146` (route 24211), Town01, scenario DynamicObjectCrossing_1, 132 m |
| Result | Completed, driving score 100.0, route completion 100, infraction penalty 1.0; no collisions. `min_speed_infractions` listed 15 entries (speed relative to surrounding traffic, no penalty applied) |
| Steps | 367 control steps, 18.4 s of game time, 390 s of system time (sim/wall ratio 0.047) |
| Model call (`model_ms`, 366 steps, first excluded) | mean 987 ms, p50 962, p90 1260, p99 1510, min 540, max 1661 (the first step was 1092 ms) |
| Preprocess (`tick_ms`) | mean 28 ms, p50 22, p90 40, p99 98 |
| GPU memory | peak torch allocation 2099 MiB (bf16 weights plus activations; allocator reserve not measured) |
| Agent output | Per-step text from the model was not logged in this run; the agent printed only the harness status lines |
| Broken | `agent.destroy()` raises `Missing key encoder` (omegaconf) at the end of the route because the released config has no `data_module.encoder`. It happens after the results are written and does not affect the score; ignore or patch in a wrapper. The evaluator tries to launch its own CARLA server unless patched. `agents` (CARLA PythonAPI) is not in the pip wheel; it was copied from the docker image to `~/claspr_models/carla_pyapi/agents` and put on `PYTHONPATH`. |

The wide spread of `model_ms` (540 to 1661 ms) follows the length of the generated text: the decode
re-runs the full sequence for every token without a KV cache.

Downloads: checkpoint file `pytorch_model.pt` 2.57 GB (the optimiser shards, 3.9 GB, were skipped) in
`~/claspr_models/simlingo_hf/`, InternVL2-1B 1.8 GB in `~/claspr_hf`, env `claspr-simlingo` (torch
2.2.0+cu121 and the repo pins except deepspeed training pieces, wandb, azure, notebook tools were
left out). flash-attn was not built (no nvcc); the model runs without it.
