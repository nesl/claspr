"""Trajectory-planning-only inference for the Epona world model.

Runs: DC-AE encoder (10 past frames) -> spatiotemporal transformer (last
frame feature) -> 50M trajectory DiT. No video generation (no image DiT,
no decoder). Output is a 3 s plan (15 waypoints at 5 Hz).

Conventions (Epona / nuPlan ego frame): x forward [m], y LEFT [m],
yaw counter-clockwise [deg]. CARLA is left-handed (y right, yaw clockwise
positive): the helpers below convert.

Needs the Epona repo on sys.path (EPONA_REPO env var or `repo` argument).
"""
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

COND_FRAMES = 10          # past frames fed to the model
FPS = 5.0                 # model frame rate (nuPlan 10 Hz downsampled by 2)
DT = 1.0 / FPS
TRAJ_LEN = 15             # 3 s at 5 Hz
IMG_H, IMG_W = 512, 1024  # model resolution (2:1)

DEFAULT_REPO = os.environ.get("EPONA_REPO", os.path.join(os.path.expanduser(os.environ.get("CLASPR_SSD", "~")), "epona", "repo"))
DEFAULT_WEIGHTS = os.environ.get("EPONA_WEIGHTS", os.path.join(os.path.expanduser(os.environ.get("CLASPR_SSD", "~")), "epona", "weights"))


# ----------------------------------------------------------------- geometry
def carla_to_epona_rel(xs, ys, yaws_deg):
    """Absolute CARLA ego poses (N frames) -> Epona per-frame relative motion.

    Returns rel_pose (N,2) [x fwd, y left] and rel_yaw (N,1) [deg, CCW].
    Row 0 is zero; row i is the motion frame i-1 -> i expressed in the
    frame i-1 ego frame (as in utils.preprocess.get_rel_pose).
    """
    xs, ys, yw = (np.asarray(a, dtype=np.float64) for a in (xs, ys, yaws_deg))
    n = len(xs)
    rel = np.zeros((n, 2))
    ryaw = np.zeros((n, 1))
    for i in range(1, n):
        a = math.radians(yw[i - 1])
        dx, dy = xs[i] - xs[i - 1], ys[i] - ys[i - 1]
        fwd = dx * math.cos(a) + dy * math.sin(a)
        right = -dx * math.sin(a) + dy * math.cos(a)
        rel[i] = (fwd, -right)
        d = (yw[i] - yw[i - 1] + 180.0) % 360.0 - 180.0
        ryaw[i, 0] = -d
    return rel, ryaw


def plan_to_carla_world(plan, x0, y0, yaw0_deg):
    """Plan (K,3) [x fwd, y left, yaw ccw deg] relative to the ego pose
    (x0,y0,yaw0 CARLA) -> world (K,3) [x, y, yaw_deg CARLA]."""
    plan = np.asarray(plan, dtype=np.float64)
    a = math.radians(yaw0_deg)
    fwd, right = plan[:, 0], -plan[:, 1]
    wx = x0 + fwd * math.cos(a) - right * math.sin(a)
    wy = y0 + fwd * math.sin(a) + right * math.cos(a)
    return np.stack([wx, wy, yaw0_deg - plan[:, 2]], axis=1)


def world_to_ego(points_xy, x0, y0, yaw0_deg):
    """World CARLA xy (K,2) -> (forward, left) in ego frame at (x0,y0,yaw0)."""
    p = np.asarray(points_xy, dtype=np.float64)
    a = math.radians(yaw0_deg)
    dx, dy = p[:, 0] - x0, p[:, 1] - y0
    fwd = dx * math.cos(a) + dy * math.sin(a)
    right = -dx * math.sin(a) + dy * math.cos(a)
    return np.stack([fwd, -right], axis=1)


# ----------------------------------------------------------------- images
def prep_frame(img, mode="squash", crop_top=None):
    """uint8 RGB HxWx3 (e.g. CARLA 600x800) -> float32 3x512x1024 in [-1,1].

    mode "crop": centre-crop to 2:1 (800x600 -> rows crop_top..crop_top+400,
    default centred), then bicubic resize: uniform scale, HFOV kept (60 deg).
    mode "squash": resize the whole frame to 1024x512 (as Epona's nuPlan
    loader squashes 16:9 to 2:1); keeps VFOV but distorts aspect 1.5x.
    """
    from PIL import Image
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    w, h = im.size
    if mode == "crop":
        ch = int(round(w / 2))
        if ch > h:  # image already wider than 2:1: crop columns instead
            cw = h * 2
            x0 = (w - cw) // 2
            im = im.crop((x0, 0, x0 + cw, h))
        else:
            top = (h - ch) // 2 if crop_top is None else int(crop_top)
            im = im.crop((0, top, w, top + ch))
    elif mode != "squash":
        raise ValueError(mode)
    im = im.resize((IMG_W, IMG_H), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - 0.5) * 2.0
    return a.transpose(2, 0, 1).copy()


@dataclass
class PlanResult:
    traj: np.ndarray                      # (15,3) x fwd, y left, yaw ccw deg
    times_s: np.ndarray                   # (15,) 0.2..3.0 after the last frame
    timings_ms: dict = field(default_factory=dict)


# ----------------------------------------------------------------- planner
class EponaPlanner:
    def __init__(self, repo=DEFAULT_REPO, weights_dir=DEFAULT_WEIGHTS,
                 device="cuda", num_steps=10, dtype="bfloat16",
                 load_weights=True, cfg_overrides=None):
        import torch
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import runpy
        from models.stt import SpatialTemporalTransformer
        from models.traj_dit import TrajDiT, TrajParams
        from models.modules.dcae import DCAE, dc_ae_f32c32
        self.torch = torch
        cfg = {k: v for k, v in runpy.run_path(
            os.path.join(repo, "configs/dit_config_dcae_nuplan.py")).items()
            if not k.startswith("__")}
        cfg.update(cfg_overrides or {})
        self.cfg = c = type("C", (), cfg)
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.num_steps = num_steps
        self.h = c.image_size[0] // (c.downsample_size * c.patch_size)
        self.w = c.image_size[1] // (c.downsample_size * c.patch_size)
        img_tok = self.h * self.w
        pose_tok, yaw_tok = 2 * c.block_size, 1 * c.block_size
        total = img_tok + pose_tok + yaw_tok
        self.traj_token_size = pose_tok + yaw_tok
        self.total_token_size = total
        tsd = dict(img_tokens_size=img_tok, pose_tokens_size=pose_tok,
                   yaw_token_size=yaw_tok, total_tokens_size=total)
        vae_dim = c.vae_embed_dim * c.patch_size ** 2
        self.stt = SpatialTemporalTransformer(
            block_size=c.condition_frames * total, n_layer=c.n_layer,
            n_head=c.n_head, n_embd=c.n_embd,
            pose_x_vocab_size=c.pose_x_vocab_size,
            pose_y_vocab_size=c.pose_y_vocab_size,
            yaw_vocab_size=c.yaw_vocab_size, latent_size=(self.h, self.w),
            local_rank=0, condition_frames=c.condition_frames,
            token_size_dict=tsd, vae_emb_dim=vae_dim,
            temporal_block=c.block_size)
        self.traj_dit = TrajDiT(TrajParams(
            in_channels=self.traj_token_size, out_channels=self.traj_token_size,
            context_in_dim=c.n_embd, hidden_size=c.n_embd_dit_traj,
            mlp_ratio=4.0, num_heads=c.n_head_dit_traj,
            depth=c.n_layer_traj[0], depth_single_blocks=c.n_layer_traj[1],
            axes_dim=c.axes_dim_dit_traj, theta=10_000, qkv_bias=True,
            guidance_embed=False))
        vae_ckpt = os.path.join(weights_dir, "dcae_td_20000.pkl") if load_weights else None
        self.vae = DCAE(dc_ae_f32c32(
            "dc-ae-f32c32-mix-1.0", pretrained_path=vae_ckpt,
            add_encoder_temporal=c.add_encoder_temporal,
            add_decoder_temporal=c.add_decoder_temporal,
            condition_frames=c.temporal_patch_size,
            token_size=(c.image_size[0] * c.image_size[1]) // ((c.downsample_size * c.patch_size) ** 2)))
        if load_weights:
            sd = torch.load(os.path.join(weights_dir, "epona_nuplan.pkl"),
                            map_location="cpu")["model_state_dict"]
            self.stt.load_state_dict({k: sd["module.model." + k] for k in self.stt.state_dict()})
            self.traj_dit.load_state_dict({k: sd["module.traj_dit." + k] for k in self.traj_dit.state_dict()})
            del sd
        # keep the encoder only (decoder is not needed for planning)
        for m in (self.stt, self.traj_dit, self.vae):
            m.to(self.device).eval()
        self._ids = None

    # -- helpers
    def _ids_for(self, bsz):
        if self._ids is None or self._ids[0] != bsz:
            from models.modules.sampling import prepare_ids
            _, cond_ids, traj_ids = prepare_ids(
                bsz, self.h, self.w, self.total_token_size, TRAJ_LEN, device=self.device)
            self._ids = (bsz, cond_ids, traj_ids)
        return self._ids[1], self._ids[2]

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def encode(self, frames_chw):
        """(N,3,512,1024) float in [-1,1] -> (1,N,L,C) latents."""
        torch = self.torch
        from models.modules.tokenizer import patchify
        x = torch.from_numpy(np.asarray(frames_chw, dtype=np.float32)).to(self.device)
        with torch.no_grad(), torch.autocast(self.device.type, dtype=self.dtype):
            z = self.vae.encode(x)
        z = patchify(z, self.cfg.patch_size)
        return z.unsqueeze(0)

    @property
    def device_name(self):
        return str(self.device)

    def plan(self, frames, rel_pose, rel_yaw, preprocess=True, seed=0,
             crop_mode="squash", crop_top=None, frame_keys=None):
        """frames: list of COND_FRAMES uint8 RGB images (oldest first), the
        last one is "now". rel_pose (10,2) / rel_yaw (10,1): per-frame motion
        from carla_to_epona_rel over the same 10 frames (row 0 zero).
        """
        torch = self.torch
        from models.modules.tokenizer import poses_to_indices, yaws_to_indices
        from models.modules.sampling import get_schedule
        assert len(frames) == COND_FRAMES, f"need {COND_FRAMES} frames"
        T = {}
        self._sync(); t0 = time.perf_counter()
        # optional latent cache (streaming use): frames whose key was encoded
        # before are not re-encoded; only new frames are preprocessed+encoded
        cache = getattr(self, "_lat_cache", {})
        keys = list(frame_keys) if frame_keys is not None else [None] * len(frames)
        new = [i for i, k in enumerate(keys) if k is None or k not in cache]
        x = np.stack([prep_frame(frames[i], crop_mode, crop_top) if preprocess else frames[i] for i in new])
        t1 = time.perf_counter(); T["preprocess"] = (t1 - t0) * 1e3
        with torch.no_grad():
            enc = self.encode(x)[0]                                  # (n_new, L, C)
            lat_list = [None] * len(frames)
            for j, i in enumerate(new):
                lat_list[i] = enc[j]
                if keys[i] is not None:
                    cache[keys[i]] = enc[j]
            for i, k in enumerate(keys):
                if lat_list[i] is None:
                    lat_list[i] = cache[k]
            lat = torch.stack(lat_list)[None]
            if frame_keys is not None:
                for k in [k for k in cache if k not in set(keys)]:
                    del cache[k]
                self._lat_cache = cache
            T["n_encoded"] = len(new)
            self._sync(); t2 = time.perf_counter(); T["encode"] = (t2 - t1) * 1e3
            pose = torch.as_tensor(rel_pose, dtype=torch.float32, device=self.device)[None]
            yaw = torch.as_tensor(rel_yaw, dtype=torch.float32, device=self.device)[None]
            # 11th entry only feeds the (unused here) image DiT: repeat last
            pose = torch.cat([pose, pose[:, -1:]], dim=1)
            yaw = torch.cat([yaw, yaw[:, -1:]], dim=1)
            pidx = poses_to_indices(pose, self.cfg.pose_x_vocab_size, self.cfg.pose_y_vocab_size)
            yidx = yaws_to_indices(yaw, self.cfg.yaw_vocab_size)
            with torch.autocast(self.device.type, dtype=self.dtype):
                feat, _ = self.stt.evaluate(lat, pidx, yidx, sample_last=True)
                self._sync(); t3 = time.perf_counter(); T["stt"] = (t3 - t2) * 1e3
                cond_ids, traj_ids = self._ids_for(feat.shape[0])
                g = torch.Generator(device=self.device).manual_seed(seed)
                noise = torch.randn(feat.shape[0], TRAJ_LEN, self.traj_token_size,
                                    generator=g, device=self.device).to(feat)
                sched = get_schedule(int(self.num_steps), TRAJ_LEN)
                out = self.traj_dit.sample(noise, traj_ids, feat, cond_ids, sched)
            out = out.float().clone()
            out[..., 0:1] = (out[..., 0:1] + 1) * self.cfg.pose_x_bound / 2
            out[..., 1:2] *= self.cfg.pose_y_bound
            out[..., 2:3] *= self.cfg.yaw_bound
            self._sync(); t4 = time.perf_counter(); T["traj_dit"] = (t4 - t3) * 1e3
        T["total"] = (t4 - t0) * 1e3
        return PlanResult(out[0].cpu().numpy(), DT * np.arange(1, TRAJ_LEN + 1), T)
