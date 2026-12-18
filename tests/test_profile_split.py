"""runners/profile.py writes the preprocess / model / postprocess split beside the total (no GPU, no model)."""
import csv
import runpy
import sys
import types

import numpy as np
import pytest
from PIL import Image

from runners import profile

OLD_COLUMNS = ["model", "n_frames", "reps", "status", "total_ms_med", "total_ms_repmin", "total_ms_repmax", "total_ms_p99",
               "ttft_ms_med", "ttft_ms_repmax", "sm_clock_mhz", "temp_c", "power_w", "device", "note", "commit", "time"]


class FakeBackend:
    """Frame k of a pass takes pre 1, model 2 + k, post 3 ms (so the parts differ and the total is their sum)."""

    artifact, artifact_sha256 = "fake.engine", "ab" * 32

    def __init__(self):
        self.calls = 0

    def load(self):
        return self

    def detect(self, frame):
        k = self.calls % 4
        self.calls += 1
        return [], {"preprocess_ms": 1.0, "model_ms": 2.0 + k, "postprocess_ms": 3.0}


def test_one_pass_splits_the_timing_and_the_total_is_their_sum():
    out = profile.one_pass(FakeBackend(), [None] * 4)
    assert out["pre"] == [1.0] * 4 and out["model"] == [2.0, 3.0, 4.0, 5.0] and out["post"] == [3.0] * 4
    assert out["tot"] == [6.0, 7.0, 8.0, 9.0] and out["ttft"] == []


def test_aggregate_is_the_total_s_aggregation():
    passes = [[1.0, 2.0, 3.0], [10.0, 11.0, 12.0]]
    assert profile.aggregate("x", passes) == {
        "x_ms_med": 6.5, "x_ms_repmin": 2.0, "x_ms_repmax": 11.0, "x_ms_p99": pytest.approx(np.percentile(sum(passes, []), 99))}


def test_the_csv_keeps_its_columns_and_adds_the_split(tmp_path, monkeypatch):
    frames = tmp_path / "frames" / "f"
    frames.mkdir(parents=True)
    names = ["a.png", "b.png", "c.png", "d.png"]
    (tmp_path / "frames" / "selection.csv").write_text("file\n" + "\n".join(names) + "\n")
    for n in names:
        Image.new("RGB", (8, 8)).save(frames / n)

    def run(cmd, **kw):
        out = {"nvidia-smi": "1400,50,100", "git": "abc1234"}[cmd[0]]
        if cmd[0] == "nvidia-smi":
            out = "GPU-1" if "--query-gpu=uuid" in cmd else ("" if "--query-compute-apps=pid,gpu_uuid" in cmd else out)
        return types.SimpleNamespace(stdout=out)

    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr("runners.fm.backends.make_backend", lambda name: FakeBackend())
    out = tmp_path / "out.csv"
    monkeypatch.setattr(sys, "argv", ["profile", "fake", "--frames", str(frames), "--out", str(out), "--reps", "2", "--warmup", "4"])
    runpy.run_module("runners.profile", run_name="__main__")
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 1 and list(rows[0])[:len(OLD_COLUMNS)] == OLD_COLUMNS
    row = rows[0]
    assert list(row)[-2:] == ["artifact", "artifact_sha256"] and row["artifact"] == "fake.engine"
    assert float(row["total_ms_med"]) == 7.5 and float(row["total_ms_p99"]) == 9.0
    assert float(row["pre_ms_med"]) == 1.0 and float(row["post_ms_med"]) == 3.0
    assert float(row["model_ms_med"]) == 3.5 and float(row["model_ms_repmin"]) == 3.5 and float(row["model_ms_p99"]) == 5.0
    assert float(row["total_ms_med"]) == sum(float(row[k + "_ms_med"]) for k in ("pre", "model", "post"))


def test_load_frames_reads_the_selection_beside_a_symlinked_frames_dir(tmp_path):
    big = tmp_path / "big"
    (big / "frames").mkdir(parents=True)
    (big / "selection.csv").write_text("file\na.png\nb.png\n")
    small = tmp_path / "small"
    small.mkdir()
    (small / "selection.csv").write_text("file\na.png\n")
    (small / "frames").symlink_to(big / "frames")
    Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(big / "frames" / "a.png")
    assert len(profile.load_frames(str(small / "frames"))) == 1
