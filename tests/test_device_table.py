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
    assert dt.split("yoloe26n_baked_trtr") == ("yoloe26n", "trt16") and dt.split("a_pt16") == ("a", "pt16")
    assert dt.split("a") == ("a", "pt32") and dt.split("a", "pt16") == ("a", "pt16") and dt.split("a_trt32r") == ("a", "trt32")
    a6000, _, sc, first, bench = fixtures(tmp_path)
    assert dt.timings(a6000)[("m1", "pt32")][0] == 5.0 and dt.timings(a6000)[("m2", "trt16")][0] == 4.0
    assert dt.timings(a6000, "pt16")[("m1", "pt16")][0] == 5.0
    assert dt.timings(bench)[("m1", "pt16")][0] == 41.0               # median over the three reps
    assert dt.scores(sc)[("m1", "trt16")] == ["1.0", "0.5", "0.0"]      # conf 0.25, IoU 0.5 only
    assert dt.first_m(first)[("m1", "trt16")] == 110.0                   # blank run ignored


def test_flags_and_columns(tmp_path):
    a6000, manifest, sc, first, bench = fixtures(tmp_path)
    header, rows = dt.build([
        {"name": "A6000", "timing": [a6000], "manifest": [manifest], "scores": [sc], "first": [first], "precision": "pt16"},
        {"name": "orin", "timing": [bench], "manifest": [], "scores": [], "first": []}])
    by = {(r[0], r[2]): dict(zip(header, r)) for r in rows}
    assert by[("m1", "trt16")]["A6000 ms p50"] == "2.50" and by[("m1", "trt16")]["A6000 first m"] == "110"
    assert by[("m1", "trt16")]["A6000 recall 58-100"] == "1.0" and by[("m1", "trt16")]["A6000 flag"] == ""
    assert by[("m2", "trt16")]["A6000 flag"] == "DIFF ultralytics"       # PyTorch 8.4 vs TensorRT 8.3
    assert by[("m1", "trt16")]["orin flag"] == "" and by[("m1", "pt16")]["orin ms p50"] == "41.00"
    assert by[("m1", "pt16")]["orin recall 58-100"] == "-"            # no scores given for that device
    no_versions = dt.build([{"name": "A6000", "timing": [a6000], "manifest": [], "scores": [], "first": []}])[1]
    assert all(r[9] == "?" for r in no_versions if r[3] != "-")


def test_cli_writes_both_files(tmp_path):
    a6000, manifest, sc, first, bench = fixtures(tmp_path)
    sys.argv = ["device_table", str(tmp_path / "out"), "--device", "A6000", "--timing", a6000, "--manifest", manifest,
               "--scores", sc, "--first", first, "--device", "orin", "--timing", bench]
    dt.main()
    md = (tmp_path / "out.md").read_text().splitlines()
    assert md[0].startswith("| model | backend | precision | A6000 ms p50") and md[1].startswith("|---|")
    assert len(list(csv.reader(open(tmp_path / "out.csv")))) == len(md) - 1


def test_repo_profiler_csv_from_the_h100_keeps_pt32_and_takes_a_device_label(tmp_path):
    prof = write_csv(tmp_path / "h100.csv", [
        {"model": "m1", "total_ms_med": 3.0, "device": "edge_a6000"}, {"model": "m1_trtr", "total_ms_med": 1.5, "device": "edge_a6000"}])
    header, rows = dt.build([{"name": "h100", "label": "H100", "timing": [prof], "manifest": [], "scores": [], "first": []}])
    assert "H100 ms p50" in header and not any("edge_a6000" in h for h in header)
    assert [(r[0], r[2], r[3]) for r in rows] == [("m1", "pt32", "3.00"), ("m1", "trt16", "1.50")]
    assert dt.build([{"name": "h100", "precision": "pt16", "timing": [prof], "manifest": [], "scores": [], "first": []}])[1][0][2] == "pt16"


def test_thor_manifest_json_gives_versions_and_precision(tmp_path):
    man = tmp_path / "MANIFEST.json"
    man.write_text(json.dumps({"dump_precision": {"*_pt.json": "PT FP16", "*_trt.json": "TRT FP16"},
                               "versions": {"packages": {"torch": "2.14.0", "tensorrt-cu13": "10.16.1.11", "ultralytics": "8.4.244",
                                                         "numpy": "2.3.5", "vllm": "0.35.0"}}}))
    rows, wide, pt = dt.manifest(str(man))
    assert rows == {} and pt == "pt16"
    assert wide == {"torch": "2.14.0", "ultralytics": "8.4.244", "numpy": "2.3.5", "tensorrt": "10.16.1.11"}
    prof = write_csv(tmp_path / "thor.csv", [{"model": "m1", "total_ms_med": 8.0}, {"model": "m1_trtr", "total_ms_med": 4.0}])
    header, out = dt.build([{"name": "thor", "timing": [prof], "manifest": [str(man)], "scores": [], "first": []}])
    got = {r[2]: dict(zip(header, r)) for r in out}
    assert set(got) == {"pt16", "trt16"}                    # the manifest says plain PyTorch ran FP16 there
    assert "torch 2.14.0" in got["trt16"]["thor versions"] and got["pt16"]["thor flag"] == ""
