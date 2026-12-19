import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_grid", ROOT / "runners" / "sc" / "make_grid.py")
make_grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_grid)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "configs" / "scenarios", tmp_path / "configs" / "scenarios")
    (tmp_path / "configs" / "sc_grids").mkdir(parents=True)
    monkeypatch.setattr(make_grid, "REPO", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("grid, files, runs", [("v2", ("v2", "v21"), 76), ("v3", ("v3",), 80), ("stress", ("stress",), 45), ("harsh", ("stress_harsh",), 45)])
def test_each_grid_has_its_size_unique_ids_and_a_base(repo, grid, files, runs):
    make_grid.GRIDS[grid]()
    data = json.load(open(repo / "configs" / "sc_grids" / (files[0] + ".json")))
    assert len(data["runs"]) == runs and len({r["run_id"] for r in data["runs"]}) == runs
    assert data["base"]["carla_port"] == 2300 and data["base"]["tracker"] == "sort"
    assert all(os.path.exists(repo / "configs" / "sc_grids" / (f + ".json")) for f in files)


def test_the_placement_and_rung_ids_keep_their_shape(repo):
    make_grid.v3()
    runs = json.load(open(repo / "configs" / "sc_grids" / "v3.json"))["runs"]
    assert runs[0]["run_id"] == "v3_pid_dd_none_sort_r0" and runs[0]["orin_host"] == "$ORIN_HOST" and runs[1]["perception"] == "device"
    make_grid.harsh()
    runs = json.load(open(repo / "configs" / "sc_grids" / "stress_harsh.json"))["runs"]
    assert runs[0]["run_id"].startswith("sh_yolo11m_trt_orin_") and runs[0]["perception"] == "device"
