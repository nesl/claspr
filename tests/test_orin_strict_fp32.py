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


def test_engine_builds_clear_the_tf32_flag(tmp_path, monkeypatch):
    cleared, models = [], tmp_path / "claspr" / "models"
    models.mkdir(parents=True)
    trt = fake_tensorrt(cleared)

    class YOLO:
        def __init__(self, path):
            pass

        def export(self, **kw):
            trt.Builder().create_builder_config()                       # what Ultralytics' export does while building
            out = models / "m.engine.tmp"
            out.write_bytes(b"e")
            return str(out)

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(__version__="0"))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    monkeypatch.setattr(sys, "argv", ["build_engine", "m"])
    runpy.run_path(str(ORIN / "build_engine.py"), run_name="__main__")
    assert cleared == ["TF32"] and (models / "m_fp16_orin.engine").exists()
    assert '"tf32": false' in (models / "m_fp16_orin.engine.meta.json").read_text()
