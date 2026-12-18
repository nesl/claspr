"""tools/pilot_table.py on synthetic run directories."""
import csv
import importlib.util
import json
import os
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("pilot_table", Path(__file__).resolve().parents[1] / "tools" / "pilot_table.py")
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)


def run(root, pilot, arm, variant, seed, outcome="passed", metrics=None, aoi=(0.2,), name=None, marker=None, finished=True):
    d = Path(root) / pilot / arm / variant / (name or "s%d" % seed)
    d.mkdir(parents=True)
    if finished:
        json.dump({"outcome": outcome, "metrics": metrics or {}, "seed": seed, "variant": variant, "arm": arm}, open(d / "outcome.json", "w"))
    with open(d / "decisions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_id", "aoi_s", "action"])
        for i, a in enumerate(aoi):
            w.writerow([i, a, "GO"])
    if marker:
        (d / marker).write_text("")
    return d


def b2(root, arm, ok, n=5, wave_bad=0, seeds_wave=5):
    """b2 runs: ``ok`` of ``n`` stop runs comply; ``wave_bad`` of the wave runs brake needlessly."""
    for s in range(1, n + 1):
        run(root, "b2", arm, "stop", s, "stopped" if s <= ok else "passed", {"stop_compliant": s <= ok}, aoi=(0.3, 0.5))
    for s in range(1, seeds_wave + 1):
        run(root, "b2", arm, "wave", s, "passed", {"unneeded_brake": s <= wave_bad}, aoi=(0.4,))


def test_success_rules():
    ok = pt.success
    assert ok("b2", "stop", "stopped", {"stop_compliant": True}) and not ok("b2", "stop", "passed", {"stop_compliant": False})
    assert ok("b2", "wave", "passed", {"unneeded_brake": False}) and not ok("b2", "wave", "passed", {"unneeded_brake": True})
    assert not ok("b2", "stop", "collision", {"stop_compliant": True})
    assert ok("a1", "ambulance", "passed", {"ambulance_delay_s": 4.0}) and not ok("a1", "ambulance", "passed", {"ambulance_delay_s": 11.0})
    assert not ok("a1", "ambulance", "passed", {"ambulance_delay_s": None}) and ok("a1", "ambulance", "passed", {"ambulance_delay_s": 11.0}, amb_delay_ok=12)
    assert ok("a1", "walker", "crossed", {"walker_conflict": False}) and not ok("a1", "walker", "crossed", {"walker_conflict": True})
    assert ok("a1", "conflict", "cleared", {"walker_conflict": False}) and not ok("a1", "conflict", "crossed", {"walker_conflict": False})
    assert ok("a1", "control", "clean", {"false_preempts": 0, "false_holds": 0}) and not ok("a1", "control", "clean", {"false_preempts": 1})
    assert ok("a2", "step_out", "stopped", {}) and not ok("a2", "step_out", "collision", {}) and not ok("a2", "wait", "stopped", {"false_warn": True})
    assert ok("c1", "white", "x", {"success": True}) and not ok("c1", "white", "passed", {"success": False})        # an explicit success wins
    assert not ok("c2", "taper", "timeout", {})


def test_scan_skips_marked_runs_and_lists_unfinished_ones(tmp_path):
    run(tmp_path, "b2", "det", "stop", 1)
    run(tmp_path, "b2", "det", "stop", 2, name="s2_INVALID_disk_full")                                  # marked by its name
    run(tmp_path, "b2", "det", "stop", 3, name="_aborted_s3")
    run(tmp_path, "b2", "det", "stop", 4, marker="CONTENDED")                                           # marked by a file
    run(tmp_path, "b2", "det", "stop", 5, finished=False)                                               # still running or crashed
    (tmp_path / "b2" / "INVALID_arm" / "stop" / "s1").mkdir(parents=True)                               # a marked ancestor
    runs, skipped, unfinished = pt.scan(str(tmp_path))
    assert [r["path"] for r in runs] == [os.path.join("b2", "det", "stop", "s1")]
    assert sorted(s[0] for s in skipped) == sorted([os.path.join("b2", "det", "stop", "s2_INVALID_disk_full"),
                                                    os.path.join("b2", "det", "stop", "_aborted_s3"),
                                                    os.path.join("b2", "det", "stop", "s4"), os.path.join("b2", "INVALID_arm")])
    assert unfinished == [os.path.join("b2", "det", "stop", "s5")]


def test_cells_count_successes_and_take_the_median_aoi_of_all_decisions(tmp_path):
    b2(tmp_path, "fm9b", ok=4)
    cells = pt.summarize(pt.scan(str(tmp_path))[0])
    stop = cells[("b2", "fm9b", "stop")]
    assert (stop["n"], stop["ok"]) == (5, 4) and sorted(stop["aoi"])[:2] == [0.3, 0.3]
    table = {(r["arm"], r["variant"]): r for r in pt.rows(cells)}
    assert table[("fm9b", "stop")]["median_aoi_s"] == "0.400" and table[("fm9b", "stop")]["role"] == "hazard"
    assert table[("fm9b", "wave")]["role"] == "control" and table[("fm9b", "wave")]["false_alarms"] == 0


def verdict_of(root, **kw):
    cells = pt.summarize(pt.scan(str(root))[0])
    return pt.verdicts(cells, **kw)["b2"]


def test_pass_when_det_fails_and_an_fm_arm_succeeds_with_few_false_alarms(tmp_path):
    b2(tmp_path, "det", ok=1)                       # DET complies on 1 of 5: fails on 4
    b2(tmp_path, "fm9b", ok=4, wave_bad=1)          # 4/5 on STOP, 1/5 false alarm on the wave control
    v = verdict_of(tmp_path)
    assert v["verdict"] == "PASS" and v["variants"]["stop"][0] == "PASS" and "fm9b" in v["variants"]["stop"][1]


def test_fail_when_det_copes_or_no_fm_arm_succeeds_or_the_control_has_many_false_alarms(tmp_path):
    b2(tmp_path, "det", ok=4)
    b2(tmp_path, "fm9b", ok=5)
    assert verdict_of(tmp_path)["verdict"] == "FAIL"                                               # DET fails only once
    other = tmp_path / "x"
    b2(other, "det", ok=0)
    b2(other, "fm9b", ok=2)
    assert verdict_of(other)["verdict"] == "FAIL"                                                  # FM succeeds on 2
    noisy = tmp_path / "y"
    b2(noisy, "det", ok=0)
    b2(noisy, "fm9b", ok=5, wave_bad=2)                                                            # 2/5 false alarms > 0.2
    v = verdict_of(noisy)
    assert v["verdict"] == "FAIL" and "false alarms 2/5" in v["variants"]["stop"][1]
    assert verdict_of(noisy, low_false=0.5)["verdict"] == "PASS"


def test_incomplete_while_a_compared_arm_has_fewer_runs_than_seeds(tmp_path):
    b2(tmp_path, "det", ok=0, n=5)
    b2(tmp_path, "fm4b", ok=1, n=2, seeds_wave=2)
    v = verdict_of(tmp_path)
    assert v["verdict"] == "INCOMPLETE" and "fm4b" in v["variants"]["stop"][1]
    assert verdict_of(tmp_path, seeds=2)["verdict"] == "FAIL"                                      # judged on 2 seeds the 5 DET runs and 2 FM runs are enough, and the FM arm still succeeds on fewer than 3


def test_a_stuck_det_human_arm_counts_as_the_det_side(tmp_path):
    b2(tmp_path, "det", ok=3)                       # DET itself is fine on 3 of 5 (fails twice)
    for s in range(1, 6):
        run(tmp_path, "b2", "det_human30", "stop", s, "timeout" if s <= 4 else "stopped", {"stop_compliant": False})
    b2(tmp_path, "fm9b", ok=5)
    assert verdict_of(tmp_path)["verdict"] == "PASS"


def test_a_pilot_passes_on_any_hazard_variant_or_needs_all(tmp_path):
    for arm, ok in (("det", 0), ("fm9b", 5)):
        for s in range(1, 6):
            run(tmp_path, "a1", arm, "walker", s, "crossed", {"walker_conflict": arm == "det"})
            run(tmp_path, "a1", arm, "ambulance", s, "passed", {"ambulance_delay_s": 20.0})          # nobody preempts: both fail
            run(tmp_path, "a1", arm, "control", s, "clean", {"false_preempts": 0, "false_holds": 0})
    cells = pt.summarize(pt.scan(str(tmp_path))[0])
    any_ = pt.verdicts(cells)["a1"]
    assert any_["variants"]["walker"][0] == "PASS" and any_["variants"]["ambulance"][0] == "FAIL" and any_["verdict"] == "PASS"
    assert pt.verdicts(cells, require="all")["a1"]["verdict"] == "FAIL"


def test_main_writes_markdown_and_csv_with_the_not_counted_section(tmp_path, capsys):
    root = tmp_path / "runs"
    b2(root, "det", ok=1)
    b2(root, "fm9b", ok=5)
    run(root, "b2", "det", "stop", 9, name="s9_INVALID_gpu_shared")
    run(root, "b2", "det", "stop", 8, finished=False)
    out = tmp_path / "table"
    assert pt.main(["--root", str(root), "--out", str(out)]) == 0
    md = (tmp_path / "table.md").read_text()
    assert "## B2: PASS" in md and "| fm9b | stop | hazard | 5/5 |" in md and "| fm9b | wave | control | 5/5 | 0/5 |" in md
    assert "## Not counted" in md and "s9_INVALID_gpu_shared (skipped: directory name)" in md and "s8 (unfinished" in md
    rows = list(csv.DictReader(open(tmp_path / "table.csv")))
    assert {(r["arm"], r["variant"]) for r in rows} == {("det", "stop"), ("det", "wave"), ("fm9b", "stop"), ("fm9b", "wave")}
    assert capsys.readouterr().out.startswith("## B2")


def test_a_run_dir_with_subdirectories_and_no_outcome_is_unfinished_not_ignored(tmp_path):
    d = run(tmp_path, "b2", "det", "stop", 7, finished=False)
    (d / "frames").mkdir()
    assert pt.scan(str(tmp_path))[2] == [os.path.join("b2", "det", "stop", "s7")]


def test_stuck_and_timeout_are_failures_in_every_default_rule():
    for pilot, variant in (("a1", "walker"), ("a2", "step_out"), ("b1", "step_out"), ("b2", "wave"), ("b3", "prop_child"),
                           ("c1", "white"), ("c2", "taper")):
        for outcome in ("stuck", "timeout", "collision"):
            assert not pt.success(pilot, variant, outcome, {}), (pilot, variant, outcome)
        assert pt.success(pilot, variant, "passed", {"unneeded_brake": False}), (pilot, variant)
    assert not pt.success("a1", "ambulance", "stuck", {"ambulance_delay_s": 2.0})


def test_c2_counts_any_cone_or_barrier_contact_as_a_failure(tmp_path):
    assert pt.success("c2", "taper", "passed", {"cone_contacts": 0, "barrier_contacts": 0})
    assert not pt.success("c2", "taper", "passed", {"cone_contacts": 1, "barrier_contacts": 0})
    assert not pt.success("c2", "taper", "passed", {"barrier_contacts": 2})
    assert not pt.success("c2", "taper", "passed", {"contacts": 1})
    assert pt.success("c2", "taper", "passed", {"contact_note": "none"})                       # only numbers count
    assert pt.success("c2", "taper", "passed", {"cone_contacts": 3, "success": True})            # an explicit success still wins
    for s in range(1, 6):                                                                       # the reported case: all stuck
        run(tmp_path, "c2", "det", "taper", s, "stuck", {"cone_contacts": 0})
        run(tmp_path, "c2", "det_human30", "taper", s, "stuck", {})
        run(tmp_path, "c2", "fm9b", "taper", s, "passed", {"cone_contacts": 0, "barrier_contacts": 0})
    cells = pt.summarize(pt.scan(str(tmp_path))[0])
    assert cells[("c2", "det", "taper")]["ok"] == 0 and cells[("c2", "det_human30", "taper")]["ok"] == 0
    assert cells[("c2", "fm9b", "taper")]["ok"] == 5
    assert pt.verdicts(cells)["c2"]["verdict"] == "PASS"


def test_a_run_killed_by_the_wall_watchdog_is_listed_apart_not_counted(tmp_path):
    d = tmp_path / "b2" / "det" / "stop" / "s1"
    d.mkdir(parents=True)
    (d / "outcome.json").write_text(json.dumps({"outcome": "timeout_wall", "last_tick": 40, "metrics": {}}))
    runs, skipped, unfinished = pt.scan(str(tmp_path))
    assert runs == [] and skipped == [("b2/det/stop/s1", "timeout_wall, last tick 40")]


def _run(root, arm, variant, seed, ok):
    d = Path(root) / "c1" / arm / variant / ("s%d" % seed)
    d.mkdir(parents=True)
    (d / "outcome.json").write_text(json.dumps({"outcome": "x", "seed": seed, "metrics": {"success": ok}}))


def test_c1_det_attr_is_its_own_baseline_and_paired_success_is_per_seed(tmp_path):
    for seed in (1, 2, 3):
        _run(tmp_path, "det", "white", seed, False)
        _run(tmp_path, "det", "grey_left", seed, False)
        _run(tmp_path, "det_attr", "white", seed, True)
        _run(tmp_path, "det_attr", "grey_left", seed, seed == 1)
        _run(tmp_path, "fm", "white", seed, True)
        _run(tmp_path, "fm", "grey_left", seed, seed != 3)
    runs, _, _ = pt.scan(str(tmp_path))
    cells = pt.summarize(runs)
    v = pt.verdicts(cells, seeds=3)["c1"]["variants"]["white"]
    assert v[0] == "PASS" and "det_attr" not in v[1]                       # det_attr is neither DET nor an FM winner
    md = pt.markdown(cells, pt.verdicts(cells, seeds=3), [], [], 3)
    assert "FM vs det_attr (white): fm 3/3, det_attr 3/3" in md and "FM vs det_attr (grey_left): fm 2/3, det_attr 1/3" in md
    assert "paired success fm: 2/3 (seeds 1, 2)" in md and "paired success det_attr: 1/3 (seeds 1)" in md


def test_bridge_gpu_column_and_the_colocated_aoi_label(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("# chains\nb2/old: 3090Ti\nb2/other = A6000\n")
    for arm, gpu in (("fm_a", "3090Ti"), ("fm_b", "A6000"), ("old", None)):
        d = tmp_path / "root" / "b2" / arm / "stop" / "s1"
        d.mkdir(parents=True)
        (d / "outcome.json").write_text(json.dumps({"outcome": "x", "seed": 1, "metrics": {"success": True}, "bridge_gpu": gpu}))
        (d / "decisions.csv").write_text("aoi_s\n0.25\n")
    d = tmp_path / "root" / "b2" / "old" / "stop" / "s1"
    runs, _, _ = pt.scan(str(tmp_path / "root"), str(note))
    assert {r["arm"]: r["bridge_gpu"] for r in runs} == {"fm_a": "3090Ti", "fm_b": "A6000", "old": "3090Ti"}      # the note fills in the unrecorded one
    md = pt.markdown(pt.summarize(runs), pt.verdicts(pt.summarize(runs)), [], [], 5)
    assert "0.250 (bridge co-located with CARLA) | 3090Ti" in md and "| 0.250 | A6000 |" in md
