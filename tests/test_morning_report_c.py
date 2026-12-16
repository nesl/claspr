import importlib

from analysis.morning_report import build, sec_decisions, sec_vlm, sec_vla, sec_wam, util_c as U

LOG = """# Overnight log
11:50  [cc]  early line
16:59  [cc]  DECISION: before night
17:34  [thor]  DECISION: thor choice
23:10  [cc]  DECISION: cc choice
02:10  [sd]  restart after abort ANOMALY: client exit 134
07:00  [sd]  DECISION: sd choice
"""


def _log(tmp_path, monkeypatch):
    p = tmp_path / "log.md"
    p.write_text(LOG)
    monkeypatch.setattr(U, "LOG", str(p))


def test_night_entries_unwrap(tmp_path, monkeypatch):
    _log(tmp_path, monkeypatch)
    ents = U.night_entries()
    assert [e[1] for e in ents] == ["thor", "cc", "sd", "sd"]
    assert ents[-1][0] > ents[0][0] > 17 * 60


def test_decisions_grouped(tmp_path, monkeypatch):
    _log(tmp_path, monkeypatch)
    md = sec_decisions.build()
    assert "[thor]" in md and "[cc]" in md and "before night" not in md


def test_sections_and_tables():
    t = "# T\n\nintro\n\n## Proposed variants\nx\n\n## Other\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    assert U.pick_sections(t, ["propos"])[0].startswith("**Proposed variants**")
    assert len(U.tables(t)) == 1


def test_missing_data_sections(monkeypatch):
    monkeypatch.setattr(U, "find", lambda *a, **k: None)
    monkeypatch.setattr(U, "find_all", lambda *a, **k: [])
    for m in (sec_vlm, sec_vla, sec_wam):
        assert "not run yet" in m.build()


def test_vlm_partial(tmp_path, monkeypatch):
    c = tmp_path / "vlm_ablation.csv"
    c.write_text("tier,variant,lat_ms\nedge,a,10\nedge,b,20\norin,a,40\n")
    monkeypatch.setattr(U, "find", lambda n, *a, **k: str(c) if n.endswith("csv") else None)
    md = sec_vlm.build()
    assert "n = 3" in md and "| edge | 2 |" in md


def test_build_tolerates_failure(monkeypatch):
    ok, md, _ = build.run_section("sec_does_not_exist")
    assert not ok and "section failed" in md
    monkeypatch.setattr(importlib, "import_module", lambda n: (_ for _ in ()).throw(RuntimeError("boom")))
    ok, md, _ = build.run_section("sec_x")
    assert not ok and "boom" in md


def test_plan_delta_and_new_decisions(tmp_path):
    from analysis.morning_report import sec_plan_delta as PD, sec_new_decisions as ND
    snap = tmp_path / "s.md"
    snap.write_text("Last decision ID before this report: D-001\n| E0 | repro | done |\n| E3 | vlm | running |\n| E9 | gone | x |\n")
    plan = tmp_path / "p.md"
    plan.write_text("| E0 | repro | done |\n| E3 | vlm | done |\n| E4 | wam | new |\n")
    md = PD.build(str(plan), str(snap))
    assert "running -> done" in md and "NEW: new" in md and "REMOVED" in md and "| E0 | repro | done | " not in md.split("Current status")[0]
    log = tmp_path / "d.md"
    log.write_text("D-001 | 2026-12-13 | old | w | e | active\nD-002 | 2026-12-16 | fresh choice | why | ev | active\n")
    out = ND.build(str(log), str(snap))
    assert "D-002" in out and "**D-001**" not in out
