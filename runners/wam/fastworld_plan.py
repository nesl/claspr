"""FastWorld (NAVSIM v1) trajectory inference as a timed, model-only harness, in the style of runners/wam/epona_plan.py.

What it runs: ``fastworld.agent.FastWorldAgent`` from the FastWorld repo (``FASTWORLD_REPO``, its ``src`` goes on sys.path)
and the NAVSIM v1.1 devkit (``NAVSIM_DEVKIT_ROOT``), with the NAVSIM checkpoint (``FASTWORLD_CHECKPOINT``, default
``<repo>/checkpoints/fastworld_navsim_v1_92p2.pt``). It must run under ``python -O`` (the agent builds a CUDA graph and
refuses otherwise); ``runners.profile`` and every ``python -m`` entry must be started that way.

Input: FastWorld sees four cameras of the current frame only (no image history) and four ego-status rows (the current one
and three past): the frame given is used for all four cameras, turned by the nuPlan yaws, with a pinhole calibration made
from the frame size and a field of view, and the ego moves straight at a fixed speed. Outputs: the 8 x 3 trajectory
(x, y, heading in the ego frame, 0.5 s apart) and the proposal scores, kept per call for the accuracy comparison.

Run it:  FASTWORLD_OUT=<dir> python -O -m runners.profile fastworld --frames <200 frame dir> --out <csv>  (in the
fastworld env, with FASTWORLD_REPO, FASTWORLD_CHECKPOINT and NAVSIM_DEVKIT_ROOT set). The profiler's warm-up and repetitions
also save outputs; the accuracy pass is the first call of each frame, files ``traj_NNNNN.npy`` in call order.

Timing split per call: ``preprocess`` = the agent's feature builder (GPU resize, normalise, pad, calibration), ``model`` =
the forward pass (CUDA graph), ``postprocess`` = copying the result to the host; ``total`` is their sum. The builder is made
once, not per call (``FastWorldAgent.compute_trajectory`` makes one every call).
"""
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from runners.paths import ROOT

REPO = os.environ.get("FASTWORLD_REPO", os.path.join(os.path.expanduser(os.environ.get("CLASPR_SSD", "~")), "fastworld", "repo"))
CHECKPOINT = os.environ.get("FASTWORLD_CHECKPOINT", os.path.join(REPO, "checkpoints", "fastworld_navsim_v1_92p2.pt"))
EGO_STATUSES = 4        # the current status and three past ones
SPEED_MPS = 10.0
FOV_DEG = 90.0
YAWS = {"cam_f0": 0.0, "cam_l0": 90.0, "cam_r0": -90.0, "cam_b0": 180.0}   # degrees about the lidar z axis, left positive
STRAIGHT = (0.0, 1.0, 0.0, 0.0)   # NAVSIM driving command: left, straight, right, unknown


@dataclass
class PlanResult:
    traj: np.ndarray                     # (8, 3) x, y, heading in the ego frame, 0.5 s apart
    scores: np.ndarray                   # the proposal scores ("pdm_score")
    timings_ms: dict = field(default_factory=dict)


def camera_calibration(width, height, yaw_deg, fov_deg=FOV_DEG):
    """``(sensor2lidar_rotation, sensor2lidar_translation, intrinsics)`` of a pinhole camera turned ``yaw_deg``.

    Camera axes are x right, y down, z forward; the lidar frame is x forward, y left, z up. The camera sits 1.4 m up and
    0.3 m forward of the lidar origin (a stand-in for the nuPlan rig: latency does not depend on the numbers).
    """
    to_lidar = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    a = math.radians(yaw_deg)
    yaw = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    focal = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    k = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    return yaw @ to_lidar, yaw @ np.array([0.3, 0.0, 1.4]), k


def synthetic_agent_input(frame):
    """A NAVSIM ``AgentInput`` for one RGB uint8 frame: four cameras showing it, and ``EGO_STATUSES`` straight-driving rows."""
    from navsim.common.dataclasses import AgentInput, Camera, Cameras, EgoStatus, Lidar

    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = frame.shape[:2]
    cams = {}
    for name, yaw in YAWS.items():
        rotation, translation, k = camera_calibration(w, h, yaw)
        cams[name] = Camera(image=frame, sensor2lidar_rotation=rotation, sensor2lidar_translation=translation,
                            intrinsics=k, distortion=np.zeros(5))
    cameras = Cameras(cam_l1=Camera(), cam_l2=Camera(), cam_r1=Camera(), cam_r2=Camera(), **cams)
    status = EgoStatus(ego_pose=np.zeros(3), ego_velocity=np.array([SPEED_MPS, 0.0]), ego_acceleration=np.zeros(2),
                       driving_command=np.array(STRAIGHT), in_global_frame=False)
    return AgentInput(ego_statuses=[status] * EGO_STATUSES, cameras=[cameras], lidars=[Lidar()])


def optimized():
    """True when this process runs under ``python -O`` (a function so a test can say so without touching ``sys.flags``)."""
    return bool(sys.flags.optimize)


class FastWorldRunner:
    """Loads the FastWorld agent once and times its calls."""

    def __init__(self, repo=None, checkpoint=None, device="cuda"):
        repo, checkpoint = repo or REPO, checkpoint or CHECKPOINT
        if not optimized():
            raise RuntimeError("FastWorld builds a CUDA graph and needs `python -O`: start this process with -O")
        for path in (os.path.join(repo, "src"), os.environ.get("NAVSIM_DEVKIT_ROOT", "")):
            if path and path not in sys.path:
                sys.path.insert(0, path)
        import torch
        from fastworld.agent import FastWorldAgent

        if not os.path.isfile(checkpoint):
            raise FileNotFoundError("FastWorld checkpoint not found: {} (set FASTWORLD_CHECKPOINT)".format(checkpoint))
        self.torch, self.device, self.checkpoint = torch, device, checkpoint
        self.agent = FastWorldAgent(checkpoint)
        self.agent.initialize()
        self.builder = self.agent.get_feature_builders()[0]

    def _sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def plan(self, agent_input):
        """The trajectory for one ``AgentInput``, with the timing split."""
        torch = self.torch
        with torch.inference_mode():
            self._sync(); t0 = time.perf_counter()
            features = self.builder.compute_features(agent_input)
            batch = {key: value.unsqueeze(0).to(self.device) for key, value in features.items()}
            self._sync(); t1 = time.perf_counter()
            out = self.agent(batch)
            self._sync(); t2 = time.perf_counter()
            traj = out["trajectory"].squeeze(0).cpu().numpy()
            scores = out["pdm_score"].squeeze(0).float().cpu().numpy() if out.get("pdm_score") is not None else np.zeros(0)
            t3 = time.perf_counter()
        return PlanResult(traj, scores, {"preprocess": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3,
                                         "postprocess": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3})
