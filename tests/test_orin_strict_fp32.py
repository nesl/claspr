"""The strict-FP32 patch of the Orin profiler scripts, without torch, TensorRT or a GPU: the source order, the FP32 reference choice and the engine build flag."""
import ast
import os
import runpy
import sys
import types
from pathlib import Path

import pytest

ORIN = Path(__file__).resolve().parents[1] / "runners" / "orin"
FILES = ("predict_bench", "dump_dets", "rfdetr_bench", "trt_check")


def dotted(node):
    return dotted(node.value) + "." + node.attr if isinstance(node, ast.Attribute) else node.id


@pytest.mark.parametrize("name", FILES)
def test_tf32_is_switched_off_unconditionally_right_after_the_torch_import(name):
    tree = ast.parse((ORIN / (name + ".py")).read_text())
    body = tree.body
    imp = next(i for i, n in enumerate(body) if isinstance(n, (ast.Import, ast.ImportFrom)) and any(a.name.split(".")[0] == "torch" for a in getattr(n, "names", [])) or
               isinstance(n, ast.ImportFrom) and n.module == "torch")
    patch = body[imp + 1]
    assert isinstance(patch, ast.Assign) and not isinstance(patch, ast.If)                       # a plain statement, not behind STRICT_FP32
    targets = {dotted(t) for t in patch.targets}
    assert targets == {"torch.backends.cudnn.allow_tf32", "torch.backends.cuda.matmul.allow_tf32"} and getattr(patch.value, "value", None) is False
    assert "STRICT_FP32" not in (ORIN / (name + ".py")).read_text()


def test_trt_check_compares_an_fp32_engine_with_an_fp32_reference(monkeypatch):
    src = (ORIN / "trt_check.py").read_text()
    line = next(l for l in src.splitlines() if l.startswith("PT_HALF = "))
    for suffix, env, want in (("fp16", None, True), ("fp32", None, False), ("fp32", "1", True), ("fp16", "0", False)):
        monkeypatch.delenv("PT_HALF", raising=False)
        if env is not None:
            monkeypatch.setenv("PT_HALF", env)
        scope = {"os": os, "suffix": suffix}
        exec(line, scope)
        assert scope["PT_HALF"] is want
    assert "dets(pt, im, PT_HALF)" in src and "dets(trt, im, False)" in src


def fake_tensorrt(cleared):
    class Config:
        def clear_flag(self, flag):
            cleared.append(flag)

    class Builder:
        def create_builder_config(self):
            return Config()

    return types.SimpleNamespace(Builder=Builder, BuilderFlag=types.SimpleNamespace(TF32="TF32"), __version__="0")


def run_build(tmp_path, monkeypatch, env=None, args=("m",)):
    """runners/orin/build_engine.py as a script with fake tensorrt, torch and open_vocab_model; returns (cleared flags, export kwargs, models dir)."""
    cleared, seen = [], {}
    models = tmp_path / ("custom" if env and "CLASPR_MODELS" in env else "claspr/models")
    if env and "CLASPR_MODELS" in env:
        env = dict(env, CLASPR_MODELS=str(models))
    models.mkdir(parents=True)
    trt = fake_tensorrt(cleared)

    class Model:
        def export(self, **kw):
            seen.update(kw)
            trt.Builder().create_builder_config()                       # what Ultralytics' export does while building
            out = models / "m.engine.tmp"
            out.write_bytes(b"e")
            return str(out)

    backends = types.ModuleType("runners.fm.backends")
    backends.open_vocab_model = lambda path: seen.setdefault("pt", path) and Model()
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CLASPR_MODELS", "ENGINE_PRECISION"):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(__version__="0"))
    monkeypatch.setitem(sys.modules, "runners.fm.backends", backends)
    monkeypatch.setattr(sys, "argv", ["build_engine", *args])
    runpy.run_path(str(ORIN / "build_engine.py"), run_name="__main__")
    return cleared, seen, models


def test_engine_builds_default_to_fp16_in_the_models_dir_and_clear_the_tf32_flag(tmp_path, monkeypatch):
    cleared, seen, models = run_build(tmp_path, monkeypatch)
    assert cleared == ["TF32"] and seen["half"] is True and seen["pt"] == str(models / "m.pt")
    assert (models / "m_fp16_orin.engine").exists()
    meta = __import__("json").load(open(models / "m_fp16_orin.engine.meta.json"))
    assert meta["precision"] == "fp16" and meta["tf32"] is False


def test_engine_precision_fp32_builds_a_full_precision_engine_and_claspr_models_is_honoured(tmp_path, monkeypatch):
    cleared, seen, models = run_build(tmp_path, monkeypatch, {"ENGINE_PRECISION": "fp32", "CLASPR_MODELS": "x"}, ("m", "544", "960"))
    assert models.name == "custom" and cleared == ["TF32"] and seen["half"] is False and seen["imgsz"] == [544, 960]
    assert (models / "m_fp32_orin_960.engine").exists() and not list(models.glob("*fp16*"))
