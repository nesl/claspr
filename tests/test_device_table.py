"""tools/device_table.py on small fixtures (CPU only)."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("device_table", Path(__file__).resolve().parents[1] / "tools" / "device_table.py")
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def fixtures(tmp_path):
    a6000 = write_csv(tmp_path / "prof.csv", [
        {"model": "m1", "total_ms_med": 5.0}, {"model": "m1_trtr", "total_ms_med": 2.5},
        {"model": "m2", "total_ms_med": 9.0}, {"model": "m2_baked_trtr", "total_ms_med": 4.0}])
    manifest = write_csv(tmp_path / "man.csv", [
        {"model": "m1_pt16", "torch": "2.7", "ultralytics": "8.4", "tensorrt": "", "numpy": "2.5"},
        {"model": "m1_trtr", "torch": "2.7", "ultralytics": "8.4", "tensorrt": "10.16", "numpy": "2.5"},
        {"model": "m2_trtr", "torch": "2.7", "ultralytics": "8.3", "tensorrt": "10.16", "numpy": "2.5"},
        {"model": "m2_pt16", "torch": "2.7", "ultralytics": "8.4", "tensorrt": "", "numpy": "2.5"}])
    sc = write_csv(tmp_path / "scores.csv", [
        {"model": "m1", "backend": b, "conf": c, "iou": i, "recall_58_100": r, "recall_100_150": "0.5", "recall_150_221": "0.0"}
        for b in ("pt16", "trt") for c, i, r in (("0.25", "0.5", "1.0"), ("0.1", "0.5", "0.2"))])
    first = write_csv(tmp_path / "seq.csv", [
        {"model": "m1_trtr", "run": run, "first_m_c0.25_iou0.5": v} for run, v in (("a", "100"), ("b", "120"), ("c", ""), ("d", "110"))])
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps({"stem": "m1", "reps": {"pt16": [{"p50": 40.0}, {"p50": 42.0}, {"p50": 41.0}], "trt": [{"p50": 11.0}]},
                                 "versions": {"torch": "2.11.0", "tensorrt": "10.3.0", "ultralytics": "8.3.253"}}))
    return a6000, manifest, sc, first, str(bench)


def test_names_and_readers(tmp_path):
    assert dt.split("yoloe26n_baked_trtr") == ("yoloe26n", "trt") and dt.split("a_pt16") == ("a", "pt16")
    assert dt.split("a") == ("a", "pt32")
    a6000, _, sc, first, bench = fixtures(tmp_path)
    assert dt.timings(a6000)[("m1", "pt32")][0] == 5.0 and dt.timings(a6000)[("m2", "trt")][0] == 4.0
    assert dt.timings(bench)[("m1", "pt16")][0] == 41.0               # median over the three reps
    assert dt.scores(sc)[("m1", "trt")] == ["1.0", "0.5", "0.0"]      # conf 0.25, IoU 0.5 only
    assert dt.first_m(first)[("m1", "trt")] == 110.0                   # blank run ignored


def test_flags_and_columns(tmp_path):
    a6000, manifest, sc, first, bench = fixtures(tmp_path)
    header, rows = dt.build([
        {"name": "A6000", "timing": [a6000], "manifest": [manifest], "scores": [sc], "first": [first]},
        {"name": "orin", "timing": [bench], "manifest": [], "scores": [], "first": []}])
    by = {(r[0], r[1]): dict(zip(header, r)) for r in rows}
    assert by[("m1", "trt")]["A6000 ms p50"] == "2.50" and by[("m1", "trt")]["A6000 first m"] == "110"
    assert by[("m1", "trt")]["A6000 recall 58-100"] == "1.0" and by[("m1", "trt")]["A6000 flag"] == ""
    assert by[("m2", "trt")]["A6000 flag"] == "DIFF ultralytics"       # PyTorch 8.4 vs TensorRT 8.3
    assert by[("m1", "trt")]["orin flag"] == "" and by[("m1", "pt16")]["orin ms p50"] == "41.00"
    assert by[("m1", "pt16")]["orin recall 58-100"] == "-"            # no scores given for that device
    no_versions = dt.build([{"name": "A6000", "timing": [a6000], "manifest": [], "scores": [], "first": []}])[1]
    assert all(r[8] == "?" for r in no_versions if r[2] != "-")


def test_cli_writes_both_files(tmp_path):
    a6000, manifest, sc, first, bench = fixtures(tmp_path)
    sys.argv = ["device_table", str(tmp_path / "out"), "--device", "A6000", "--timing", a6000, "--manifest", manifest,
               "--scores", sc, "--first", first, "--device", "orin", "--timing", bench]
    dt.main()
    md = (tmp_path / "out.md").read_text().splitlines()
    assert md[0].startswith("| model | backend | A6000 ms p50") and md[1].startswith("|---|")
    assert len(list(csv.reader(open(tmp_path / "out.csv")))) == len(md) - 1
