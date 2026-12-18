"""The FastWorld latency harness with a fake agent and fake NAVSIM dataclasses (CPU; no checkpoint, no devkit)."""
import sys
import types
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from runners.fm import backends as B
from runners.fm import backends_vla as V
from runners.wam import fastworld_plan as F


@dataclass
class Camera:
    image: Optional[Any] = None
    sensor2lidar_rotation: Optional[Any] = None
    sensor2lidar_translation: Optional[Any] = None
    intrinsics: Optional[Any] = None
    distortion: Optional[Any] = None


@dataclass
class Cameras:
    cam_f0: Camera = field(default_factory=Camera)
    cam_l0: Camera = field(default_factory=Camera)
    cam_l1: Camera = field(default_factory=Camera)
    cam_l2: Camera = field(default_factory=Camera)
    cam_r0: Camera = field(default_factory=Camera)
    cam_r1: Camera = field(default_factory=Camera)
    cam_r2: Camera = field(default_factory=Camera)
    cam_b0: Camera = field(default_factory=Camera)


@dataclass
class EgoStatus:
    ego_pose: Any
    ego_velocity: Any
    ego_acceleration: Any
    driving_command: Any
    in_global_frame: bool = False


@dataclass
class Lidar:
    lidar_pc: Optional[Any] = None


@dataclass
class AgentInput:
    ego_statuses: List[EgoStatus]
    cameras: List[Cameras]
    lidars: List[Lidar]


class FakeBuilder:
    def compute_features(self, agent_input):
        cams = agent_input.cameras[-1]
        n = len([c for c in (cams.cam_f0, cams.cam_b0, cams.cam_l0, cams.cam_r0) if c.image is not None])
        return {"camera_feature": torch.zeros(n, 3, 8, 8), "ego_status": torch.zeros(len(agent_input.ego_statuses), 11)}


class FakeAgent:
    def __init__(self, checkpoint):
        self.checkpoint, self.initialised = checkpoint, False

    def initialize(self):
        self.initialised = True

    def get_feature_builders(self):
        return [FakeBuilder()]

    def __call__(self, batch):
        assert batch["camera_feature"].shape[0] == 1                       # a batch of one
        return {"trajectory": torch.arange(24, dtype=torch.float32).reshape(1, 8, 3), "pdm_score": torch.ones(1, 16)}


@pytest.fixture
def fake_stack(tmp_path, monkeypatch):
    navsim = types.ModuleType("navsim.common.dataclasses")
    for cls in (AgentInput, Camera, Cameras, EgoStatus, Lidar):
        setattr(navsim, cls.__name__, cls)
    agent = types.ModuleType("fastworld.agent")
    agent.FastWorldAgent = FakeAgent
    for name, module in (("navsim", types.ModuleType("navsim")), ("navsim.common", types.ModuleType("navsim.common")),
                         ("navsim.common.dataclasses", navsim), ("fastworld", types.ModuleType("fastworld")),
                         ("fastworld.agent", agent)):
        monkeypatch.setitem(sys.modules, name, module)
    ckpt = tmp_path / "fastworld.pt"
    ckpt.write_bytes(b"weights")
    monkeypatch.setattr(F, "optimized", lambda: True)    # not sys.flags: a stand-in without verbose/dev_mode breaks every import and traceback
    monkeypatch.setattr(F, "CHECKPOINT", str(ckpt))
    return ckpt


def test_the_calibration_points_each_camera_the_way_it_is_turned():
    for name, yaw, forward in (("cam_f0", 0.0, (1, 0, 0)), ("cam_l0", 90.0, (0, 1, 0)), ("cam_r0", -90.0, (0, -1, 0)),
                               ("cam_b0", 180.0, (-1, 0, 0))):
        rotation, translation, k = F.camera_calibration(800, 600, F.YAWS[name])
        assert np.allclose(rotation @ [0.0, 0.0, 1.0], forward, atol=1e-9)          # the optical axis, in the lidar frame
        assert np.allclose(rotation @ rotation.T, np.eye(3)) and k[0, 0] == pytest.approx(400.0) and k[0, 2] == 400.0
    assert np.allclose(F.camera_calibration(800, 600, 0.0)[1], [0.3, 0.0, 1.4])


def test_the_agent_input_has_four_equal_cameras_and_four_status_rows(fake_stack):
    frame = np.random.RandomState(0).randint(0, 255, (600, 800, 3), np.uint8)
    inp = F.synthetic_agent_input(frame)
    cams = inp.cameras[-1]
    shapes = {c.image.shape for c in (cams.cam_f0, cams.cam_b0, cams.cam_l0, cams.cam_r0)}
    assert shapes == {(600, 800, 3)} and 600 % 5 == 800 % 5 == 0 and cams.cam_l1.image is None   # what the GPU route needs
    assert len(inp.ego_statuses) == F.EGO_STATUSES
    row = np.concatenate([inp.ego_statuses[0].ego_pose, inp.ego_statuses[0].ego_velocity,
                          inp.ego_statuses[0].ego_acceleration, inp.ego_statuses[0].driving_command])
    assert row.shape == (11,) and row[3] == F.SPEED_MPS and list(row[-4:]) == [0, 1, 0, 0]


def test_the_runner_needs_python_O_and_the_checkpoint(fake_stack, monkeypatch, tmp_path):
    monkeypatch.setattr(F, "optimized", lambda: False)
    with pytest.raises(RuntimeError, match="-O"):
        F.FastWorldRunner(repo=str(tmp_path), checkpoint=str(fake_stack), device="cpu")
    monkeypatch.setattr(F, "optimized", lambda: True)    # not sys.flags: a stand-in without verbose/dev_mode breaks every import and traceback
    with pytest.raises(FileNotFoundError, match="FASTWORLD_CHECKPOINT"):
        F.FastWorldRunner(repo=str(tmp_path), checkpoint=str(tmp_path / "missing.pt"), device="cpu")


def test_a_call_returns_the_trajectory_and_a_timing_split_that_adds_up(fake_stack, tmp_path):
    runner = F.FastWorldRunner(repo=str(tmp_path), checkpoint=str(fake_stack), device="cpu")
    assert runner.agent.initialised
    r = runner.plan(F.synthetic_agent_input(np.zeros((600, 800, 3), np.uint8)))
    assert r.traj.shape == (8, 3) and r.traj[1, 0] == 3.0 and r.scores.shape == (16,)
    t = r.timings_ms
    assert t["total"] == pytest.approx(t["preprocess"] + t["model"] + t["postprocess"]) and min(t.values()) >= 0.0


def test_the_backend_times_a_call_and_saves_each_output(fake_stack, tmp_path):
    assert isinstance(B.make_backend("fastworld"), V.FastWorldBackend)          # routed without loading anything
    be = V.FastWorldBackend(out_dir=str(tmp_path / "out"), device="cpu").load()
    assert be.artifact == str(fake_stack) and len(be.artifact_sha256) == 64
    dets, timing = be.detect(np.zeros((600, 800, 3), np.uint8))
    be.detect(np.zeros((600, 800, 3), np.uint8))
    assert dets == [] and set(timing) == {"preprocess_ms", "model_ms", "postprocess_ms"}
    saved = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert saved == ["scores_00000.npy", "scores_00001.npy", "traj_00000.npy", "traj_00001.npy"]
    assert np.load(tmp_path / "out" / "traj_00001.npy").shape == (8, 3)


def test_python_O_is_read_from_sys_flags_and_nothing_here_replaces_sys_flags():
    assert F.optimized() is bool(sys.flags.optimize) and hasattr(sys.flags, "verbose") and hasattr(sys.flags, "dev_mode")
