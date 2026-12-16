"""1. Status per track (live counts of queued matrices, report presence, last log line per tag)."""
import glob
import os

from . import util_c as U

W = U.WT
MATRICES = [
    ("SD reveal-gap sweep", [f"{W}/sd/results/SD/sweep_*/SD_*/events.json"], 176),
    ("SC_stress", [f"{W}/cc/results/SC/st_*/events.json"], 45),
    ("Qwen2.5-VL-7B decision (SB)", [f"{W}/sb/results/SB/*qwen7b_dec*/summary.json"], 60),
    ("rate5 (SB, A6000 prio 6)", [f"{W}/sb/results/SB/*_rate/summary.json"], 120),
]
TRACKS = [
    ("cc (Class C / SC_stress)", "cc_report.md", "cc"),
    ("sb (SB / FM rungs)", "sb_report.md", "sb"),
    ("sbl (SB_long)", "sbl_report.md", "sbl"),
    ("sd (SD arbiter + sweep)", "sd_report.md", "sd"),
    ("orin (real Orin)", "orin_report.md", "orin"),
    ("vlm (VLM efficiency ablation)", "vlm_report.md", "vlm"),
    ("vla (SimLingo VLA track)", "vla_report.md", "vla"),
    ("wam (Epona)", "wam_report.md", "wam"),
    ("thor kit", "thor_report.md", "thor"),
    ("h100 kit", "h100_report.md", "h100"),
]


def count(globs):
    fs = set()
    for g in globs:
        fs |= {f for f in glob.glob(g) if "_ph_" not in f}
    return len(fs)


def state(k, total):
    return "DONE" if k >= total else ("PARTIAL" if k > 0 else "NOT STARTED")


def extra_progress():
    rows = []
    vlm = U.find("vlm_ablation.csv")
    rows.append(("VLM ablation cells (rows in vlm_ablation.csv)", len(U.read_csv(vlm)) if vlm else 0))
    vla = sum(len(glob.glob(p)) for p in [f"{W}/*/results/VLA/*/summary.json", f"{W}/*/results/VLA/*/events.json"])
    rows.append(("VLA matrix runs (A6000 prio 5; results/VLA/*)", vla))
    ep = sum(len(glob.glob(p)) for p in [f"{W}/*/results/WAM/*/*.json", f"{W}/*/results/Epona/*/*.json"])
    rows.append(("Epona result blocks (A6000 prio 4; results/WAM or Epona)", ep))
    return rows


def night_lines(tag):
    return [e for e in U.night_entries() if e[1] == tag]


def build():
    out = ["A6000 priority after SD(1), SC_stress(2), Qwen7B(3): 4 Epona, 5 VLA, 6 rate5, 7 everything else (incl. vlm A6000 cells).", "",
           "| matrix | done / total | state |", "|---|---|---|"]
    ex = extra_progress()
    for name, k in (ex[2], ex[1]):
        out.append(f"| {name} | {k} | {'PARTIAL' if k else 'NOT STARTED'} |")
    for name, globs, total in MATRICES:
        k = count(globs)
        out.append(f"| {name} | {k} / {total} | {state(k, total)} |")
    name, k = ex[0]
    out.append(f"| {name} (prio 7) | {k} | {'PARTIAL' if k else 'NOT STARTED'} |")
    sdr = U.find("sd_report.md")
    pooled = next((l for l in (U.read(sdr) or "").splitlines() if l.startswith("Pooled collisions")), "") if sdr else ""
    out += ["", "SD sweep headline (`sd_report.md`): always_edge has the fewest collisions; arbiter == arbiter_v0 because deadline clipping forces yolo11m@Orin in EMERGENCY. " + pooled]
    qp = os.path.join(U.ROOT, "results/summaries/queue_status.md")
    q = U.read(qp)
    if q:
        out += ["", f"Last queue status file: {q.splitlines()[0].lstrip('# ')} (file time {U.mtime(qp)})."]
    out += ["", "| track | report file | night log lines | state | last night log line |", "|---|---|---|---|---|"]
    heads = []
    for label, rep, tag in TRACKS:
        p = U.find(rep)
        nl = night_lines(tag)
        if p:
            rep_s = f"`{rep}` {U.mtime(p)}"
            t = U.read(p)
            if t:
                heads.append(f"- `{rep}`: {U.title_of(t)}")
        else:
            rep_s = "-"
        if nl and any(w in nl[-1][2].lower() for w in ("done", "final report")):
            st = "DONE (night log)"
        elif nl:
            st = "ACTIVE / PARTIAL"
        elif p:
            st = "no night activity logged (report is day-2 or earlier)"
        else:
            st = "NOT STARTED"
        last = f"{U.hhmm(nl[-1][0])} {nl[-1][2][:150]}".replace("|", "/") if nl else "-"
        out.append(f"| {label} | {rep_s} | {len(nl)} | {st} | {last} |")
    if heads:
        out += ["", "Report headers found:"] + heads
    out += ["", "Report headers are the first heading of each report file; a report may predate tonight's work. " + U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
