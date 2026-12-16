"""SimLingo model server for the CLASPR framing protocol (placement = where this process runs).

Request (zlib(pickle), runners/framing.py, JPEG frames): {frame_id, timestamp, rgb_frame (1024x512 RGB, SimLingo camera),
speed (m/s), target_points (2x2, ego frame), [text: bool]}.
Reply: {ack, frame_id, route (20x2), speed_wps (20x2), language (text mode only), server_processing_time (s), timings (ms)}.

Default build = action-only fast build (see docs/simlingo_integration.md sections 14-16): SL_LANG=0 (no text decode), SL_COT=0
(action prompt), merged LoRA, SDPA attention, layer-wise torch.compile of ViT + decoder layers, warm-up calls, ONE persistent
thread does every call (a fresh thread per plan costs +110 ms because of the cuDNN handle). `--text` = commentary ablation
(chain-of-thought prompt + text decode, same fast build). Preprocessing and prompt are those of team_code/agent_simlingo.py.

  python -m runners.simlingo.server --port 10650 --out-dir DIR [--ready-file F] [--text] [--compile none|vit+layers]
Runs against the patched clone (llm.py honours SL_LANG); on the Orin (torch 2.11 venv) use --compile none.
Connections are served one at a time; with --persistent the model stays loaded and every connection gets <out-dir>/run_NNNN.
"""
import argparse
import csv
import json
import os
import socket
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from runners.framing import pack, recv_msg, send_msg, unpack  # noqa: E402
from runners.simlingo import vla_core  # noqa: E402
from runners.paths import ROOT

SL_DEFAULT = os.environ.get("SL_DIR", os.path.join(ROOT, "third_party/simlingo"))
CKPT_DEFAULT = os.path.expanduser("~/claspr_models/simlingo_hf/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt")
CFG_DEFAULT = os.path.expanduser("~/claspr_models/simlingo_hf/simlingo/.hydra/config.yaml")

FIELDS = ["frame_id", "t_recv", "t_start", "t_reply", "extra_ms", "infer_ms", "pad_target_ms", "pad_ms", "total_ms", "hit",
          "consecutive", "detections", "trigger_hit_frames", "trigger_W_s", "prep_ms", "model_ms", "embed_ms", "head_ms",
          "n_tokens", "speed_in", "jpeg_bytes"]


class Predictor:
    def __init__(self, sl_dir=SL_DEFAULT, ckpt=CKPT_DEFAULT, hydra_cfg=CFG_DEFAULT, text=False, merge=True, sdpa=True,
                 compile_mode="vit+layers", warmup=8, device="cuda", load_model=True):
        os.environ["SL_LANG"] = "1" if text else "0"
        os.environ["SL_COT"] = "1" if text else "0"
        os.chdir(sl_dir)
        sys.path.insert(0, sl_dir)
        import torch
        import hydra
        from omegaconf import OmegaConf
        from transformers import AutoProcessor
        self.torch, self.text, self.device = torch, text, torch.device(device)
        if self.device.type != "cuda":              # the patched clone's timers call torch.cuda.synchronize(): no-op for CPU tests
            torch.cuda.synchronize = lambda *a, **k: None
        self.cfg = OmegaConf.load(hydra_cfg)
        self.cfg.model.vision_model.use_global_img = self.cfg.data_module.use_global_img
        proc = AutoProcessor.from_pretrained(self.cfg.model.vision_model.variant, trust_remote_code=True)
        self.tok = proc.tokenizer if "tokenizer" in proc.__dict__ else proc
        self.tok.add_special_tokens({"additional_special_tokens": ["<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
                                                                    "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>"]})
        self.tok.padding_side = "left"
        self.load_s, self.warmup_ms, self.build = 0.0, None, {}
        if not load_model:          # tokenizer / preprocessing only (CPU unit test against the saved dumps)
            self._prep_setup()
            return
        t0 = time.time()
        dd = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.model = hydra.utils.instantiate(self.cfg.model, cfg_data_module=self.cfg.data_module, processor=proc,
                                             cache_dir="pretrained/" + self.cfg.model.vision_model.variant.split("/")[1],
                                             _recursive_=False).to(self.device)
        torch.set_default_dtype(dd)
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        self.model.eval()
        self.load_s = time.time() - t0
        self.build = {"merge": merge, "sdpa": sdpa, "compile": compile_mode}
        self._variants(merge, sdpa, compile_mode)
        self._prep_setup()
        self.warmup_ms = None
        if warmup:
            t0 = time.time()
            gray = np.full((vla_core.CAMERA["height"], vla_core.CAMERA["width"], 3), 110, np.uint8)
            tp = np.array([[30.0, 0.0], [40.0, 0.0]], np.float32)
            for _ in range(warmup):
                self.predict(gray, 5.0, tp)
            self.warmup_ms = (time.time() - t0) * 1000.0

    # ---- build (same as the SL_MERGE / SL_SDPA / SL_COMPILE patches of runners/simlingo) -----------------------------
    def _variants(self, merge, sdpa, compile_mode):
        torch = self.torch
        if merge:
            lm = self.model.language_model
            lm.model = lm.model.merge_and_unload()
        if sdpa:
            import torch.nn.functional as F
            from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention

            def _sdpa_attn(self_, x):
                B, N, C = x.shape
                qkv = self_.qkv(x).reshape(B, N, 3, self_.num_heads, C // self_.num_heads).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                if self_.qk_normalization:
                    B_, H_, N_, D_ = q.shape
                    q = self_.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
                    k = self_.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
                o = F.scaled_dot_product_attention(q, k, v, scale=self_.scale)
                return self_.proj(o.transpose(1, 2).reshape(B, N, C))
            for mod in self.model.vision_model.image_encoder.model.vision_model.modules():
                if type(mod).__name__ == "InternAttention":
                    mod._naive_attn = types.MethodType(_sdpa_attn, mod)
            lm = self.model.language_model.model
            base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
            for mod in base.modules():
                if type(mod).__name__ == "Qwen2Attention":
                    mod.__class__ = Qwen2SdpaAttention
            base.config._attn_implementation = "sdpa"
        if compile_mode == "vit+layers":
            enc = self.model.vision_model.image_encoder.model
            enc.vision_model = torch.compile(enc.vision_model)
            lm = self.model.language_model.model
            base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
            layers = base.model.layers if hasattr(base, "model") else base.layers
            for i in range(len(layers)):
                layers[i] = torch.compile(layers[i], dynamic=True)
        elif compile_mode not in ("none", ""):
            raise ValueError("compile mode %r" % compile_mode)

    # ---- preprocessing of agent_simlingo.tick / run_step_sync --------------------------------------------------------
    def _prep_setup(self):
        import importlib.util
        from hydra.utils import to_absolute_path
        from transformers import AutoConfig
        from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess
        self._build_transform, self._dyn = build_transform(input_size=448), dynamic_preprocess
        cache = to_absolute_path("pretrained/" + self.cfg.model.vision_model.variant.split("/")[1])
        spec = importlib.util.spec_from_file_location("get_conv_template", os.path.join(cache, "conversation.py"))
        self.conv = importlib.util.module_from_spec(spec)
        sys.modules["get_conv_template"] = self.conv
        spec.loader.exec_module(self.conv)
        tc = AutoConfig.from_pretrained(self.cfg.model.vision_model.variant, trust_remote_code=True)
        isz = tc.force_image_size or tc.vision_config.image_size
        self.num_image_token = int((isz // tc.vision_config.patch_size) ** 2 * (tc.downsample_ratio ** 2))
        from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
        self.DrivingInput, self.LanguageLabel = DrivingInput, LanguageLabel

    def _prompt(self, speed, tp):
        torch = self.torch
        prompt = vla_core.prompt_text(speed, use_cot=self.text)
        conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": "Waypoints:"}]
        tmpl = self.conv.get_conv_template("internlm2-chat")
        for part in conv:
            if part["role"] == "assistant":
                tmpl.append_message(tmpl.roles[1], None)
            else:
                tmpl.append_message(tmpl.roles[0], "<image>\n" + part["content"])
        q = tmpl.get_prompt()
        q = q.replace(tmpl.system_template.replace("{system_message}", tmpl.system_message) + tmpl.sep, "")
        img_tokens = "<img>" + "<IMG_CONTEXT>" * self.num_image_token * 2 + "</img>"     # 2 patches, as the agent
        q = q.replace("<image>", img_tokens, 1)
        tk = self.tok([q], padding=True, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
        ids = tk["input_ids"]
        valid = ids != self.tok.pad_token_id
        ph = {self.tok.convert_tokens_to_ids("<TARGET_POINT>"): np.asarray(tp, dtype=np.float32)}
        dev = self.device
        return self.LanguageLabel(phrase_ids=ids.to(dev), phrase_valid=valid.to(dev), phrase_mask=valid.to(dev),
                                  placeholder_values=[ph], language_string=[q], loss_masking=None), int(ids.shape[1])

    def preprocess(self, rgb, speed, tp):
        """rgb: (H,W,3) uint8 RGB as captured by the 1024x512 camera. Returns DrivingInput and token count."""
        import cv2
        from PIL import Image
        torch = self.torch
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        _, enc = cv2.imencode(".jpg", bgr)                      # training data were jpg: same round trip as the agent
        bgr = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = img[:int(img.shape[0] - (img.shape[0] * 4.8) // 16), :, :]
        H, W = pv_hw = 448, 448         # the agent's H, W at this point are those of the 448x448 tiles (verified against the dumps)
        tiles = self._dyn(Image.fromarray(img), image_size=448, use_thumbnail=self.cfg.model.vision_model.use_global_img, max_num=2)
        pv = torch.stack([self._build_transform(t) for t in tiles]).unsqueeze(0).unsqueeze(0)    # (1,1,P,3,448,448)
        lang, ntok = self._prompt(speed, tp)
        dev = self.device
        di = self.DrivingInput(
            camera_images=pv.to(dev).bfloat16(), image_sizes=None,
            camera_intrinsics=torch.from_numpy(vla_core.camera_intrinsics(W, H, 110)).view(1, 3, 3).float().to(dev),
            camera_extrinsics=torch.from_numpy(vla_core.camera_extrinsics()).view(1, 4, 4).float().to(dev),
            vehicle_speed=torch.FloatTensor([round(float(speed), 1)]).unsqueeze(0).to(dev),
            target_point=torch.from_numpy(np.asarray(tp[0:1], dtype=np.float32)).to(dev),
            prompt=lang, prompt_inference=lang)
        return di, ntok

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()

    def predict(self, rgb, speed, tp):
        torch = self.torch
        t0 = time.perf_counter()
        di, ntok = self.preprocess(rgb, speed, tp)
        self._sync(); t1 = time.perf_counter()
        with torch.inference_mode():
            speed_wps, route, language = self.model(di)
        self._sync(); t2 = time.perf_counter()
        st = getattr(self.model, "stage", {}) or {}
        return {"route": route[0].float().cpu().numpy(), "speed_wps": speed_wps[0].float().cpu().numpy(),
                "language": language if self.text else None,
                "prep_ms": (t1 - t0) * 1e3, "model_ms": (t2 - t1) * 1e3, "embed_ms": st.get("embed_ms"),
                "head_ms": st.get("head_ms"), "n_tokens": ntok}


def serve(pred, a):
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(1)
    os.makedirs(a.out_dir, exist_ok=True)
    n = 0
    while True:
        n += 1
        run = os.path.join(a.out_dir, "run_%04d" % n) if a.persistent else a.out_dir
        os.makedirs(run, exist_ok=True)
        open(os.path.join(a.out_dir, "current_run"), "w").write(run + "\n")
        meta = {"model": "simlingo_text" if pred.text else "simlingo_action", "port": a.port, "build": pred.build,
                "warmup_ms": pred.warmup_ms, "load_s": pred.load_s, "text": pred.text, "torch": pred.torch.__version__,
                "gpu": pred.torch.cuda.get_device_name(0) if pred.torch.cuda.is_available() else None, "persistent": a.persistent,
                "n_warmup": a.warmup}
        json.dump(meta, open(os.path.join(run, "server_meta.json"), "w"), indent=1)
        if a.ready_file:
            open(a.ready_file, "w").write("ready\n")
        conn, _ = sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        fh = open(os.path.join(run, "server_frames.csv"), "w", newline="")
        log = csv.DictWriter(fh, fieldnames=FIELDS)
        log.writeheader()
        try:
            while True:
                data = recv_msg(conn)
                if data is None:
                    break
                t_recv = time.time()
                msg = unpack(data)
                fid = msg.get("frame_id", -1)
                t0 = time.time()
                out = pred.predict(msg["rgb_frame"], msg["speed"], msg["target_points"])
                t_done = time.time()
                total = (t_done - t_recv) * 1000.0
                rep = {"ack": fid, "frame_id": fid, "route": out["route"].tolist(), "speed_wps": out["speed_wps"].tolist(),   # lists: numpy 1.x client cannot unpickle numpy 2.x arrays (Orin)
                        "language": out["language"],
                       "server_processing_time": total / 1000.0,
                       "timings": {k: out[k] for k in ("prep_ms", "model_ms", "embed_ms", "head_ms")}}
                t_reply = time.time()
                send_msg(conn, pack(rep))
                log.writerow({"frame_id": fid, "t_recv": "%.6f" % t_recv, "t_start": "%.6f" % t0, "t_reply": "%.6f" % t_reply,
                              "extra_ms": "0.000", "infer_ms": "%.3f" % ((t_done - t0) * 1000), "pad_target_ms": "0.000",
                              "pad_ms": "0.000", "total_ms": "%.3f" % total, "hit": 0, "consecutive": 0, "detections": "[]",
                              "trigger_hit_frames": "", "trigger_W_s": "", "prep_ms": "%.3f" % out["prep_ms"],
                              "model_ms": "%.3f" % out["model_ms"],
                              "embed_ms": "" if out["embed_ms"] is None else "%.3f" % out["embed_ms"],
                              "head_ms": "" if out["head_ms"] is None else "%.3f" % out["head_ms"],
                              "n_tokens": out["n_tokens"], "speed_in": "%.2f" % msg["speed"], "jpeg_bytes": msg.get("jpeg_bytes", "")})
                fh.flush()
        except (ConnectionError, OSError):
            pass
        finally:
            fh.close()
            conn.close()
        if not a.persistent:
            return


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=10650)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ready-file", default=None)
    ap.add_argument("--sl-dir", default=SL_DEFAULT)
    ap.add_argument("--ckpt", default=CKPT_DEFAULT)
    ap.add_argument("--hydra-cfg", default=CFG_DEFAULT)
    ap.add_argument("--text", action="store_true", help="commentary ablation (CoT prompt + text decode)")
    ap.add_argument("--compile", default="vit+layers", choices=["vit+layers", "none"])
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--no-sdpa", action="store_true")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--persistent", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    a.out_dir = os.path.abspath(a.out_dir)          # Predictor chdirs into the SimLingo clone
    a.ready_file = os.path.abspath(a.ready_file) if a.ready_file else None
    pred = Predictor(a.sl_dir, a.ckpt, a.hydra_cfg, a.text, not a.no_merge, not a.no_sdpa, a.compile, a.warmup, a.device)
    serve(pred, a)


if __name__ == "__main__":
    main()
