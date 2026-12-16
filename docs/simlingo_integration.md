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

See sections 9 to 15. Default variant is action-only. Headline: action-only 34.7 ms with merged LoRA, sdpa and torch.compile (75.9 ms eager); earlier: model call about 1 s per step with commentary (0.57 s with KV cache, 75 ms action-only) on an RTX A6000, peak 2.1 GB GPU memory, preprocessing about 22 ms on CPU.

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

## 10. Latency gap: about 1 s measured versus 34 ms reported

### 10.1 Where the 34 ms comes from

- The SimLingo paper (arXiv 2503.09594) and project page contain no inference-time number. The paper
  says that adding a VLM "increases the inference latency", that dropping the commentary (chain of
  thought) is an option "especially when inference speed is important", and reports Bench2Drive driving
  score 84.41 without and 85.07 with commentary. Hardware named in the paper is for training only
  (8x A100 80 GB). The repository README has no timing either.
- The 34 ms figure appears in the LinkVLA paper (arXiv 2603.01441, CVPR 2026), Table 2: "Latency is the
  average inference time per step, measured on H20 GPU", defined as "the average inference time to
  generate one compact trajectory per frame", with the statement "We omit the computational cost of the
  Chain-of-Thought (CoT) process". SimLingo is listed there as the fastest baseline at 34 ms with DS 85.07.
  The paper does not report precision, batch size, KV cache, compilation or camera and token counts for
  that row, and it is not stated how the number was measured for SimLingo (reproduced or estimated).
  This is a third-party number for a different GPU (H20), with the text generation excluded.
- Other third-party measurements of the same model, found by search and not re-verified by us (read as
  pointers only): about 1.4 to 1.5 s per frame with the language branch on A100-class GPUs (RT-VLA,
  BLUE), about 0.3 s on an H100 (latent-steering paper), and about 41 ms for the action-only
  SimLingo-BASE (RT-VLA). These bracket our numbers: roughly 1 s with commentary, tens of ms without.

### 10.2 Our measured breakdown (RTX A6000, bf16, batch 1, one 1024x512 camera)

Same route, same checkpoint. `model_ms` is the whole model call, CUDA-synchronised, preprocessing
(`tick_ms`, CPU: JPEG round trip, tiling, tokenisation, about 22 ms median) is separate. Stages:
embed = InternViT encoding of 3 tiles of 448x448 (2 tiles plus thumbnail, 256 tokens each) and prompt
embedding; prefill = first LLM forward over the full prompt and generation of the first token; decode =
remaining text tokens; head = final LLM forward with the driving queries and the output heads.

| variant | reps | n plans | model_ms mean/p50/p90/p99 | embed | prefill | decode | head | tokens mean | tick_ms p50 |
|---|---|---|---|---|---|---|---|---|---|
| sync_v1 | 1 | 371 | 979/959/1242/1501 | 37 | 39 | 864 | 39 | 24.5 | 20 |
| sync_v1kv | 1 | 436 | 569/546/724/819 | 36 | 37 | 460 | 36 | 23.6 | 20 |
| sync_v2 | 1 | 359 | 75/72/85/93 | 36 | 0 | 0 | 38 | 0.0 | 21 |

(one synchronous run per variant, route bench2drive_146; all three: DS 100, route completion 100, no infractions. V1 = text on, V2 = action-only, KV = cached decode; the V2 KV variant is identical to V2 because nothing is decoded.)

Reading of the table (synchronous runs, which are the cleanest timing):

| Factor | Effect on our number | Share of the 979 ms baseline |
|---|---|---|
| Text generation without KV cache (about 24 tokens, each a full re-run over about 800 tokens, about 35 ms per token) | decode 864 ms | 88 % |
| Prefill pass for the first token (not needed when no text is generated, the head pass reads the same prompt) | 38 ms | 4 % |
| KV-cached decode (variant V1+KV): about 20 ms per token instead of about 35 ms | 979 to 570 ms (decode 460 ms) | recovers 42 % of the total, text still dominates |
| Action-only (variant V2: no text, prompt "Predict the waypoints."): embed 36 ms plus head 38 ms | 75 ms | the 30x gap closes to 2.2x |
| Remaining gap 75 ms to 34 ms | not measured | see below |

Driving quality on this route is unchanged between the three synchronous variants (DS 100 each); the
single route does not tell whether accuracy differs elsewhere (the paper reports 84.41 versus 85.07 DS on
Bench2Drive without and with commentary).

### 10.3 What explains the rest (hypotheses, not measured)

1. The 34 ms row excludes text generation: that alone accounts for 904 ms of our 979 ms. This is the
   dominant explanation and is directly measured above (variant V2).
2. Remaining 75 ms against 34 ms (resolved in sections 14 and 15: merged LoRA, sdpa attention and torch.compile reach 34.7 ms on the same GPU). Original hypothesis: at batch 1 a 0.6 B model is launch-bound, not FLOP-bound: our
   run is eager PyTorch with unmerged LoRA adapters (extra kernels in every linear layer), HF attention
   without FlashAttention-2 (not installed), a 300 M-parameter ViT on 3 tiles, and a CPU that also runs
   CARLA clients. A different GPU (H20) with a faster host CPU, merged LoRA, FlashAttention-2, CUDA
   graphs or torch.compile can plausibly reach 2x. We did not test these; a LoRA merge and a compile
   test are the next cheap experiments.
3. Scope of the number: 34 ms is "one trajectory per frame" for the model only. Our end-to-end
   action-only step is about 75 ms model plus about 22 ms preprocessing plus the controller; the
   sensor-to-actuation latency is larger still.
4. Not accounted for by the reports: CPU contention. In the asynchronous runs the same model call is
   slower than in the synchronous runs (embed 70 to 90 ms versus 37 ms, action-only model 124 ms versus
   75 ms) because the world tick, sensor callbacks, JPEG and the model thread compete for the GIL and CPU
   cores of this machine.

So: roughly 29x gap = about 26x from the text decode (88 % of time, removable or reducible 1.7x with a KV
cache), and about 2x from engineering and hardware that we could not isolate. The 34 ms figure is therefore
a model-only, action-only number; for a CLASPR experiment with the default commentary prompt, the value to
use is about 1 s on an A6000 (about 0.57 s with a KV cache), and about 0.1 s end to end for the action-only
variant.

## 11. Closed-loop behaviour with stale plans (deployment mode)

Modes: SYNC = world waits for the agent (accuracy upper bound). ASYNC = the world is stepped at a fixed
20 Hz paced to the wall clock (sim/wall ratio 0.97 to 0.99 in the runs below), the agent runs the model
in a worker thread on the latest frame (latest-only: a new plan starts only when the previous one
finished) and the vehicle applies the last finished control until a new one arrives. This is an emulation
of an asynchronous world: CARLA is kept in synchronous mode so that the scenario and sensor machinery
of the benchmark stay valid, but its ticks are issued at the real-time 20 Hz rate and never wait for the
agent. Plan age at actuation is the wall time between the capture of the frame the plan was computed from
and the moment the control is applied. Variants: V1 = commentary on (baseline), V2 = action-only, KV =
cached decode. Flags: `SL_LANG=0` skips the text decode, `SL_COT=0` switches the prompt to the
action-only prompt (config `use_cot=False`), `SL_KV=1` enables the cached decode, `SL_ASYNC=1` selects the
asynchronous mode; all are applied by `runners/simlingo/patch_variants.py` to the local clone (not
committed upstream or here). The repository's own `predict_language=False` branch raises a TypeError at
inference (`split_outputs_by_adaptor`), so it was not used.

A| variant | reps | n plans | model_ms mean/p50/p90/p99 | embed | prefill | decode | head | tokens mean | tick_ms p50 |
|---|---|---|---|---|---|---|---|---|---|
| sync_v1 | 1 | 371 | 979/959/1242/1501 | 37 | 39 | 864 | 39 | 24.5 | 20 |
| sync_v1kv | 1 | 436 | 569/546/724/819 | 36 | 37 | 460 | 36 | 23.6 | 20 |
| sync_v2 | 1 | 359 | 75/72/85/93 | 36 | 0 | 0 | 38 | 0.0 | 21 |

(one synchronous run per variant, route bench2drive_146; all three: DS 100, route completion 100, no infractions. V1 = text on, V2 = action-only, KV = cached decode; the V2 KV variant is identical to V2 because nothing is decoded.)

## 12. Reproduction

```
python runners/simlingo/patch_evaluator.py third_party/simlingo   # attach to an existing CARLA server
python runners/simlingo/patch_variants.py  third_party/simlingo   # timers, flags, async mode
flock -x /tmp/claspr_a6000.lock runners/simlingo/run_matrix.sh <out_dir> <rep> sync_v1 sync_v2 sync_v1kv async_v1 async_v2 async_v1kv
python runners/simlingo/table.py <out_dir>
```

## 13. Why the model call was slower in the asynchronous harness

Earlier measurement: action-only model call 75 ms synchronous versus 124 to 190 ms asynchronous (text
variant: 947 versus 979 ms). All numbers below are on the RTX A6000, route 146, action-only (V2) unless
noted. `cpu_ms` is the thread CPU time of the model call, `wall_ms` its wall time.

In-situ accounting (`CLASPR_CPU`, `CLASPR_MAIN`, `CLASPR_THREADS` lines):

| run | model wall ms | model thread CPU ms | note |
|---|---|---|---|
| sync | 75.9 | 75.7 | wall = CPU: the call is CPU-launch-bound and never waits |
| async, new thread per plan | 190.1 | 93.5 | half of the wall time is waiting; CPU time also +18 ms |
| async, one persistent worker thread | 77.4 | 75.8 | back to the sync value |

The main thread of the harness uses only about 4 ms of CPU per 50 ms tick (CARLA client threads about
10 ms per second each), so GIL contention from the harness is small in situ.

Isolation experiments on a real saved input (`runners/simlingo/bench_hook.py`, in-process, no
CARLA-side change; model call mean ms):

| experiment | model call ms |
|---|---|
| back to back, idle host | 70 (embed 36, head 34) |
| 50 ms or 500 ms idle gap between calls (GPU clock 1800 to 1890 MHz, power 114 to 222 W, P-state 2 throughout) | 71 to 72 (no effect) |
| background Python thread, 5 ms of GIL work per 50 ms tick | 72 (+2) |
| background Python thread, 15 ms per tick | 84 (+14); 98 under higher host load |
| background Python thread, 30 ms per tick (host load 8) | 108 |
| same 15 or 30 ms load in a separate process | 77 and 76 (no effect) |
| torch intra-op threads 1/4/8, GIL switch interval 0.5 ms, model pinned to 2 cores, background load pinned to its own core | 79 to 84, unchanged versus the unpinned 84 |
| a brand-new OS thread for every call (what the harness did) | 200 (versus 77 when the same non-main thread is reused) |
| first CUDA ops in a brand-new thread | cuDNN convolution handle creation 30 to 52 ms on every new thread; cuBLAS 0.1 ms; sdpa 0.2 ms; first model call 91 to 111 ms versus 72 ms on the second call |

Attribution: (1) creating a new thread per plan is the dominant cause, +115 ms in situ (190 versus 76 ms)
and +123 ms in the microbenchmark (200 versus 77 ms); the identified part is the per-thread cuDNN handle
creation (30 to 52 ms each time), the remainder was not decomposed further (per-thread library state;
it vanishes with a persistent worker). (2) GIL contention by Python work in the same process is real but
secondary: +14 ms at 15 ms per tick in the microbenchmark, and it does not appear in the real harness
(persistent worker 77.4 ms versus sync 75.9 ms, +2 %); a separate process removes it entirely, which is
how CLASPR's model server runs anyway. (3) Not factors: GPU clocks or power state during idle waits,
torch thread count, GIL switch interval, CPU affinity, CUDA stream synchronisation (the model call is
synchronised in all variants). Pinned memory was not tested (inputs are produced on the GPU side of the
call and are about 4 MB). The text variant hid the same effect: its async decode produced about 3 fewer
tokens (21.7 versus 24.5), which is worth about -105 ms and offsets the +120 ms thread cost.

Consequence for closed loop (action-only, async, 20 Hz paced world, latest-only plans):

| worker | model ms | plan age at actuation, mean (frames) | DS per rep |
|---|---|---|---|
| new thread per plan (earlier runs) | 124 to 190 | 250 to 345 ms (5 to 7) | 57.6 / 66.7 / 18.7 and 33.6 |
| persistent thread | 77 | 168 ms (2.7) | 100 / 100 / 100 |
| persistent thread + fast model (section 14) | 36 | 123 ms (2.5) | 100 / 100 / 100 |

The earlier conclusion that the action-only agent fails in an asynchronous world was therefore partly a
harness artefact (thread creation). With a persistent worker the same agent drives the route with
DS 100 at plan ages of about 170 ms. The fixed per-plan cost that remains in the age is the CPU
preprocessing (about 23 ms), waiting for the next 50 ms frame, and the model.

## 14. Faster action-only model call (merge, sdpa, compile)

Patches in `runners/simlingo/` (applied to the local clone, not committed there): `SL_MERGE=1` merges the
LoRA adapters (peft `merge_and_unload`), `SL_SDPA=1` replaces the naive matmul-softmax attention of the
InternViT blocks (used because flash-attn is not installed) with `scaled_dot_product_attention` and
switches the Qwen2 layers from the eager to the sdpa attention class, `SL_COMPILE=vit+layers` applies
`torch.compile` to the vision tower and to each decoder layer (the whole-model compile fails under the
transformers version here because of its sdpa mask check), `SL_WARMUP=n` runs n model calls before the
route (compile takes about 45 to 65 s once). Synchronous closed loop on route 146, one run each; all five
variants score DS 100.

| run | model_ms mean | p50 | p90 | p99 | embed | head | tick (CPU) | DS | n |
|---|---|---|---|---|---|---|---|---|---|
| baseline (eager, LoRA unmerged) | 75.9 | 71.9 | 86.7 | 100.5 | 36.0 | 39.8 | 28.3 | 100 | 355 |
| + LoRA merged | 60.0 | 58.4 | 63.4 | 71.6 | 36.4 | 23.5 | 27.7 | 100 | 361 |
| sdpa attention only | 54.8 | 51.9 | 65.8 | 73.1 | 22.4 | 32.2 | 22.6 | 100 | 333 |
| merged + compile (vit, whole LLM) | 47.4 | 47.3 | 48.6 | 55.1 | 31.1 | 16.2 | 28.3 | 100 | 372 |
| merged + compile reduce-overhead | 47.0 | 46.1 | 47.4 | 48.2 | 30.7 | 16.1 | 23.1 | 100 | 409 |
| merged + sdpa + compile (vit, LLM layers) | 34.7 | 33.0 | 40.0 | 42.8 | 20.0 | 14.5 | 23.7 | 100 | 361 |

Stage profile (CUDA-synchronised, same input, ms):

| configuration | total | embed | head | ViT + projector | LLM forward |
|---|---|---|---|---|---|
| baseline | 73.4 | 36.8 | 36.4 | 35.2 | 35.9 |
| LoRA merged | 59.0 | 37.2 | 21.7 | 35.5 | 21.2 |
| sdpa only | 54.0 | 23.1 | 30.8 | 21.4 | 30.3 |
| merged + sdpa | 39.2 | 23.3 | 15.9 | 21.6 | 15.4 |
| merged + compile (ViT, whole LLM) | 48.9 | 32.2 | 16.5 | 30.6 | 16.0 |
| merged + sdpa + compile (ViT, layers) | 34.4 | 20.7 | 13.6 | 19.2 | 13.1 |

The Python glue around the two blocks (placeholder replacement, adaptors) costs about 2 ms.

Correctness: on three saved inputs (steps 60, 120, 180 of a baseline run) the largest absolute difference
of the output waypoints against the unmodified bf16 model:

| variant | speed waypoints, max abs diff (output range 8.6 to 24.9) | route waypoints, max abs diff (range 19.0) |
|---|---|---|
| sdpa only (no merge) | 0.09 to 0.36 | 0.03 to 0.04 |
| LoRA merged | 0.13 to 1.31 (the large value is a far speed waypoint at step 180) | 0.01 to 0.03 |
| merged + compile | 0.13 to 1.16 | 0.01 to 0.02 |
| merged + sdpa + compile | 0.13 to 1.00 | 0.02 to 0.03 |

The differences are bf16 rounding level; the merge adds some on the far speed waypoints, the controller
uses the near ones. Closed-loop DS is 100 for every variant.

Result: the model call of the action-only path goes from 75.9 ms (p99 100) to 34.7 ms (p99 43), a 2.2x
speed-up, with about 16 ms of it from merging LoRA, about 14 ms (vision tower, 35 to 21 ms) plus 6 ms (LLM) from
sdpa attention, and about 5 ms from compilation. CUDA graphs (reduce-overhead) gave no gain
(47.0 versus 47.4 ms), so launch overhead of the compiled graphs is not the bottleneck. In the async
harness with a persistent worker the call is 36.4 ms, plans are 123 ms old at actuation, and three reps
score DS 100.

## 15. How much of the 34 ms gap is explained

| step | model call, ms (A6000) | explained by |
|---|---|---|
| baseline with commentary | 979 | text decode 864 ms (88 %) |
| action-only | 75.9 | skipping the text (section 10) |
| + LoRA merge | 60.0 | 16 ms: unmerged adapters add two small matmuls to every linear layer |
| + sdpa attention | 54.8 (unmerged) / 39 (merged) | 14 ms in the ViT (the naive attention materialises 3 x 16 x 1025 x 1025 scores per layer) and 6 ms in the LLM |
| + torch.compile (vit + LLM layers) | 34.7 | fused kernels, another 4 to 5 ms |
| literature (LinkVLA Table 2, H20 GPU) | 34 | action-only, one trajectory per frame, CoT cost omitted |

With the same engineering (no flash-attn, which is not installed here, but sdpa, merged LoRA, compile) the
A6000 reaches 34.7 ms, so the whole remaining 2.2x between our action-only 75.9 ms and the reported 34 ms is
accounted for by software (unmerged LoRA, naive vision attention, eager execution) rather than by the GPU
class; the 34 ms figure is plausible for an optimised action-only model-only call. What stays outside
that number in our pipeline is the CPU preprocessing (JPEG round trip, tiling: about 23 ms), the
controller, the delay line and the frame phase: end-to-end plan age at actuation is about 120 ms.

## 16. Default build and the commentary (text) ablation

Default configuration of `runners/simlingo/run_cfg.sh`: action-only prompt, merged LoRA, sdpa attention,
layer-wise `torch.compile`, warm-up of 8 calls, persistent worker thread (used in asynchronous mode).
Variables passed on the command line override it (`SL_LANG=1 SL_COT=1` text variant, `SL_KV=1` cached
decode, `SL_ASYNC=1` paced asynchronous world, `SL_MERGE=0 SL_SDPA=0 SL_COMPILE=` eager baseline).

The text (commentary) variant measured once with the same build, route 146, A6000. Stages in ms; tokens
are generated text tokens (embed = vision tower plus prompt embedding, prefill = first LLM pass and first
token, decode = remaining tokens, head = driving-query pass):

| variant | mode | model ms mean / p50 / p90 / p99 | embed | prefill | decode | head | tokens | DS (route completion) | plan age at actuation |
|---|---|---|---|---|---|---|---|---|---|
| action-only (default) | sync | 34.7 / 33.0 / 40.0 / 42.8 | 20.0 | 0 | 0 | 14.5 | 0 | 100 (100) | n/a |
| action-only (default) | async, 3 reps | 36.4 to 38.3 mean | 20 | 0 | 0 | 16 | 0 | 100 / 100 / 100 | 123 ms (2.5 frames) |
| text | sync | 389.5 / 380.3 / 497.3 / 537.7 | 20.5 | 15.8 | 339.0 | 14.2 | 24.1 | 100 (100) | n/a |
| text + KV cache | sync | 411.5 / 388.9 / 535.9 / 621.5 | 20.1 | 21.8 | 352.0 | 17.5 | 24.0 | 100 (100) | n/a |
| text | async, persistent worker | 387.4 / 378.9 / 501.4 / 540.0 | 20.3 | 16.4 | 335.4 | 15.2 | 22.7 | 5.0 (24.3) | 653 ms (10.6 frames) |
| text + KV cache | async, persistent worker | 505.8 / 511.9 / 613.9 / 697.1 | 19.9 | 23.8 | 440.7 | 21.3 | 25.6 | 15.8 (28.8) | 831 ms (14.2 frames) |

(text async runs: one run each; failures are collisions, leaving the lane and "agent blocked".
Compile warm-up took 40 s for the text build and 175 s with KV cache, which recompiles for every new
sequence length.)

Reading:
- The fast build cuts the text variant from 979 ms (eager, section 9) to 390 ms; decode is 339 ms, about
  14 ms per generated token (about 35 ms per token in the eager build). The text variant is still 11x
  slower than action-only (34.7 ms) and is dominated by decode, so shortening or dropping the commentary
  remains the only large lever.
- The KV cache gives no gain in this build (decode 352 versus 339 ms; the async KV run is slower, 506 ms,
  and includes recompiles). With layer-wise compilation each generated token costs a fixed pass through 24
  compiled layers (dispatch bound), so avoiding the recomputation of the prompt does not help; in the
  eager build the cache did help (decode 864 to 460 ms, section 10).
- Closed loop, route 146: both variants drive the route with DS 100 in the synchronous world. In the
  asynchronous world with plans 0.65 to 0.8 s old the text variant fails (DS 5 and 16), the action-only
  variant with plans 0.12 s old scores DS 100 in three of three reps. For the CoT ablation the cost is
  therefore (a) 11x model latency and (b) loss of closed-loop performance in a deployment-like world.
  One run per cell; the accuracy side of the commentary question on other routes is not tested here.

## 17. VLA track: SimLingo as an end-to-end agent in CLASPR (implementation)

Here SimLingo is not a detector: the model drives. Placement is only where the model server runs.

```
CARLA camera 1024x512 (fov 110, at x=-1.5 z=2.0, no pitch, 20 Hz)       runners/simlingo/client_vla.py
  -> latest_only sender thread (JPEG q90, framing protocol, DelayedPipe for wifi/5g)  ---->  runners/simlingo/server.py
        {frame_id, timestamp, rgb_frame, speed m/s, target_points 2x2 ego frame}              (edge A6000 | real Orin | cloud = A6000 + delay line)
  <- {route 20x2, speed_wps 20x2 (0.25 s apart), timings}   <-----------------------------   action-only fast build (or --text)
  control loop 20 Hz: vla_core.Controller (= control_pid of the agent) on the NEWEST plan with the CURRENT speed
```

Files: `runners/simlingo/server.py` (model server), `client_vla.py` (VLALink = persistent sender and listener threads, no thread per plan;
`VLASBClient` subclasses `runners.client.SBClient` and reuses its scene, collision sensor, footprint test and bumper gap unchanged;
`VLASCClient` for SC_stress), `vla_core.py` (controller, route targets, prompt, metrics; CPU testable), `run_vla.py` (one run),
`orin_server.sh` (server on the Orin), `smoke_client.py`, `analysis/run_vla_matrix.py` (resumable matrix), tests `tests/test_vla.py`,
`tests/test_vla_prep_cpu.py`. Tier entries `device_orin_simlingo` (172.17.13.100:10650, torch 2.11 venv, merged LoRA + sdpa, no compile) and the
placeholder `device_thor_simlingo` (port 10609 as the Thor service) are in `configs/tiers.yaml`.

### Server
Same build as section 16: `SL_LANG=0 SL_COT=0` (no text decode, action prompt), merged LoRA, SDPA, layer-wise `torch.compile` of the vision tower and
every decoder layer (`--compile none` on the Orin), 8 warm-up calls before the ready file, one persistent thread does every call. `--text` is the
commentary ablation (CoT prompt "What should the ego do next?" and text decode, same fast build). Preprocessing follows
`team_code/agent_simlingo.py` exactly: JPEG round trip, crop of the bottom 4.8/16 rows (512 -> 359), InternVL dynamic tiling (max 2 tiles, 448x448), prompt
`Current speed: {v:.1f} m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. Predict the waypoints.`. Verified on CPU against the saved real inputs
(`tests/test_vla_prep_cpu.py`): token ids equal the dumps' `phrase_ids`, image tensor shape equal, intrinsics equal (the agent computes them from the
448x448 tile size). Per frame the server logs `server_frames.csv` (same columns as the detector servers, plus prep_ms, model_ms, embed_ms, head_ms,
n_tokens); the reply carries the plan and the timings. `--persistent` keeps the model loaded and writes one `run_NNNN` directory per connection.

### Route and command input (decision)
SimLingo takes a route as two ego-frame target points in the prompt. The model has NO target-speed input: it chooses the speed itself (speed waypoints),
so the SB "40/60 mph" and the SC_stress leader profile are not commands to it. Route points come from the CARLA map: the lane-following chain
`waypoint.next(1.0)` from the ego spawn (straightest option at junctions, the same rule as the profile leader), 500 m, 1 m apart. For every captured frame
the client takes the point 30 m ahead along this route and the point 40 m ahead (targets in the saved real dumps range from 9 to 55 m; both distances are
parameters `--target-dist`, logged in `run_meta.json`) and converts them to the ego frame at the capture pose (`inverse_conversion_2d`, CARLA yaw).
The command is always "follow the road". In SC_stress the route is the leader's lane; in SB it is the lane towards the static car (the obstacle is ON the
route, so any avoidance is the model's own).

### Speed start (SB) and the camera
SB keeps the Ch3 start: PID launch from rest, speed forced once at y < 90 (40 or 60 mph); from then on only SimLingo's plans actuate (plans captured
before the force are ignored; until the first newer plan arrives the launch PID holds). The camera is NOT the SB camera (800x600 fov 60 at x=2.5): the
client uses SimLingo's own training camera (1024x512, fov 110, at (-1.5, 0, 2.0), pitch 0) for both scenarios, the same 20 Hz as the leaderboard agent.

### Control, plan age and "first brake"
`control_pid` is ported unchanged (speed PID 1.75/1.0/2.0, lateral lookahead controller, desired speed from speed waypoints 2 and 4, `brake` is a flag
set when desired < 0.4 m/s or speed/desired > 1.1, stuck/creep rule). It runs every 50 ms on the newest plan with the current speed; the plan itself is not
re-projected, so a stale plan steers as it was computed (that is the deployment effect being measured). Per control tick `ticks.csv` (kept as
`ticks_raw.csv` for SB after postprocess) logs `plan_fid`, `plan_age_ms` (actuation wall time minus capture wall time of the frame the plan came from),
`desired_speed`, `ctrl_source`. `frames.csv` has per frame capture/send/recv/deliver wall times, rtt, server and model times, network delays and the plan age
at first use. Rate-aware or other triggers are not used. SB "first brake" = start of the first contiguous interval of at least 0.3 s with brake=1 after the speed
force (SimLingo's brake is full-force and also fires on a 10 % overspeed, so single frames are not counted); it is written as `brake_received` with the
along-route distance by the unchanged `analysis/postprocess.py` (`brake_received_distance_m`, `stop_distance_m`, `collided`, `min_bumper_gap_m`,
`stop_in_unsafe_zone`, e2e and frame-age columns), plus `plan_age_ms_p50/p90/p99/max`, `braked_by_itself`.

### SC_stress
Town01, ProfileLeader of `configs/scenarios/SC_stress.yaml` unchanged (dt 0.05 for the 20 Hz tick), synchronous world paced at 20 Hz wall clock, 20 settle ticks
then the profile starts; the ego starts braked and SimLingo drives. Run length `max_sim_s` 42. Metrics as in `analysis/sc2_postprocess.py`: gap error against
the headway law `d0 15 m + 1.5 s * v_ego` (RMS), minimum bumper gap, collision (gap < 0 or collision sensor with the leader), minimum TTC (closing speed > 0.1);
written to `summary.json` with the plan-age statistics. SimLingo does not know the headway law, so the gap RMS is a similarity measure to the other
controllers, not a tracking objective.

### Placements
edge = server on the A6000 (CUDA_VISIBLE_DEVICES=1) without delay; cloud = the same server behind the delay line (`configs/network.yaml` wifi or 5g, RTT/2 per
direction, as in the SB cloud rungs); Orin = `orin_server.sh start` on 172.17.13.100 (port 10650, `~/claspr/state/simlingo`, tmpfs inputs of `runners/orin`),
JPEG over the LAN; Thor = same script when a Thor exists (tier placeholder). SD arbiter rung: only a profile row (`simlingo_action`: 34.7 ms A6000, 151 ms Orin).
