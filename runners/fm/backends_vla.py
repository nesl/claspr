"""Model-only backends for the VLA and WAM rungs, same interface as runners/fm/backends.py (so runners.profile times
them): detect(frame) -> ([], timing). They run the model on a recorded frame with fixed ego state; the output is not
scored here. Each runs in its own env: SimLingo (envs/claspr-simlingo), Epona (envs/claspr-epona), Alpamayo 1.5
(envs/alpamayo)."""
import glob
import os
import time
from collections import deque

import numpy as np

from runners.fm.backends import Backend, _sync
from runners.paths import ROOT

THIRD = os.environ.get("CLASPR_THIRD_PARTY", os.path.join(ROOT, "third_party"))


class OutputSaver:
    """Saves each call's outputs as ``<key>_NNNNN.npy`` (NNNNN = the call number) under ``out_dir`` or ``$<env>``.

    The accuracy comparison reads these files, ``traj_NNNNN.npy`` first. Without a directory it saves nothing.
    """

    def __init__(self, env, out_dir=None):
        self.dir, self.calls = out_dir or os.environ.get(env), 0
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)

    def save(self, **arrays):
        if self.dir:
            for key, value in arrays.items():
                np.save(os.path.join(self.dir, "%s_%05d.npy" % (key, self.calls)), np.asarray(value))
        self.calls += 1


def _array(x):
    """A torch tensor or array-like as a float numpy array."""
    return x.float().cpu().numpy() if hasattr(x, "cpu") else np.asarray(x, dtype=np.float32)


def _timing(t0, t1, t2):
    return {"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000, "postprocess_ms": 0.0}


class SimLingoBackend(Backend):
    """SimLingo: one 1024x512 camera frame, speed 10 m/s, two route targets 30 m and 40 m ahead."""
    name = "simlingo"

    def __init__(self, out_dir=None):
        self.saver = OutputSaver("SIMLINGO_OUT", out_dir)

    def load(self):
        from runners.simlingo.server import Predictor
        self.pred = Predictor(sl_dir=os.environ.get("SL_DIR", os.path.join(THIRD, "simlingo")))
        return self

    def detect(self, frame):
        import cv2
        r = self.pred.predict(cv2.resize(frame, (1024, 512)), 10.0, [[30.0, 0.0], [40.0, 0.0]])
        self.saver.save(traj=r["speed_wps"], route=r["route"])   # traj: the 20 speed-conditioned waypoints; route: the 20-point path
        return [], {"preprocess_ms": r["prep_ms"], "model_ms": r["model_ms"], "postprocess_ms": 0.0}


class EponaBackend(Backend):
    """Epona planning (no video generation): a sliding window of the last 10 frames, zero relative motion."""
    name = "epona"

    def __init__(self, out_dir=None):
        self.saver = OutputSaver("EPONA_OUT", out_dir)

    def load(self):
        from runners.wam.epona_plan import COND_FRAMES, EponaPlanner
        self.planner = EponaPlanner()
        self.window = deque(maxlen=COND_FRAMES)
        return self

    def detect(self, frame):
        from runners.wam.epona_plan import COND_FRAMES
        while len(self.window) < COND_FRAMES - 1:
            self.window.append(frame)
        self.window.append(frame)
        r = self.planner.plan(list(self.window), np.zeros((COND_FRAMES, 2), np.float32), np.zeros((COND_FRAMES, 1), np.float32))
        self.saver.save(traj=r.traj, times=r.times_s)
        t = r.timings_ms
        return [], {"preprocess_ms": t.get("preprocess", 0.0), "model_ms": t["total"] - t.get("preprocess", 0.0), "postprocess_ms": 0.0}


def alpamayo_arrays(out):
    """The trajectory of Alpamayo's rollout result as ``{traj, rot}``: its first two entries (predicted xyz and rotations)
    when it is a tuple, else the result itself as ``traj``. The generated text in the extras is not saved."""
    if isinstance(out, (tuple, list)):
        return {k: _array(v) for k, v in zip(("traj", "rot"), out[:2]) if v is not None}
    return {"traj": _array(out)}


class FastWorldBackend(Backend):
    """FastWorld (NAVSIM v1 checkpoint): the frame shown by all four cameras, straight driving at 10 m/s. Run under
    ``python -O`` (see runners/wam/fastworld_plan.py). With ``out_dir`` (or FASTWORLD_OUT) every call's trajectory and
    proposal scores are saved as ``traj_NNNNN.npy`` / ``scores_NNNNN.npy`` for the accuracy comparison."""
    name = "fastworld"

    def __init__(self, out_dir=None, device="cuda"):
        self.saver, self.device = OutputSaver("FASTWORLD_OUT", out_dir), device

    def load(self):
        from runners.wam.fastworld_plan import FastWorldRunner
        self.runner = FastWorldRunner(device=self.device)
        self.artifact = self.runner.checkpoint
        from runners.fm.backends import sha256_file
        self.artifact_sha256 = sha256_file(self.artifact)
        return self

    def detect(self, frame):
        from runners.wam.fastworld_plan import synthetic_agent_input
        r = self.runner.plan(synthetic_agent_input(frame))
        self.saver.save(traj=r.traj, scores=r.scores)
        t = r.timings_ms
        return [], {"preprocess_ms": t["preprocess"], "model_ms": t["model"], "postprocess_ms": t["postprocess"]}


class AlpamayoBackend(Backend):
    """Alpamayo 1.5 (BF16, SDPA attention): the front-camera frame x4, static ego history, one trajectory sample.
    prefill_ms is not split out; total includes the chain-of-causation text generation (max 256 tokens)."""
    name = "alpamayo15"

    def __init__(self, out_dir=None):
        self.saver = OutputSaver("ALPAMAYO_OUT", out_dir)

    def load(self):
        import sys
        import torch
        sys.path.insert(0, os.path.join(THIRD, "alpamayo1.5", "src"))
        from alpamayo1_5 import helper
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        self.torch, self.helper = torch, helper
        # the VLM backbone is the licensed local Cosmos-Reason2-8B snapshot: a directory path, not the repo id, so no hub lookup is made
        cosmos = glob.glob(os.path.join(os.environ["HF_HOME"], "hub", "models--nvidia--Cosmos-Reason2-8B", "snapshots", "*"))[0]
        self.model = Alpamayo1_5.from_pretrained(os.path.join(os.environ.get("CLASPR_MODELS", os.path.expanduser("~/claspr_models")), "alpamayo", "1.5-10B"),
                                                 vlm_name_or_path=cosmos, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        self.processor = helper.get_processor(self.model.tokenizer)
        return self

    def detect(self, frame):
        torch, helper = self.torch, self.helper
        t0 = time.perf_counter()
        img = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).repeat(4, 1, 1, 1)
        msgs = helper.create_message(frames=img, camera_indices=torch.ones(1, dtype=torch.int64))
        inputs = self.processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, continue_final_message=True,
                                                    return_dict=True, return_tensors="pt")
        rot = torch.eye(3).expand(1, 1, 16, 3, 3).contiguous()
        data = helper.to_device({"tokenized_data": inputs, "ego_history_xyz": torch.zeros(1, 1, 16, 3), "ego_history_rot": rot}, "cuda")
        _sync(); t1 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.sample_trajectories_from_data_with_vlm_rollout(data=data, top_p=0.98, temperature=0.6, num_traj_samples=1,
                                                                            max_generation_length=256)
        _sync()
        t2 = time.perf_counter()
        self.saver.save(**alpamayo_arrays(out))
        return [], _timing(t0, t1, t2)
