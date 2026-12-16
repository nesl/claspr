"""Epona world-action model track (wam_report.md)."""
import os

from . import util_c as U

KEYS = ["install", "latency", "delay", "ade", "fde", "stale", "domain", "gap", "caveat", "result", "summary", "simlingo"]


def build():
    p = U.find("wam_report.md")
    csvs = U.find_all("wam*.csv") + U.find_all("epona*.csv")
    if not p and not csvs:
        return U.not_run("Epona (wam_report.md absent)")
    out = []
    if p:
        t = U.read(p)
        out.append(f"Source: `wam_report.md` ({U.mtime(p)}): {U.title_of(t)}")
        fp = U.first_para(t)
        if fp:
            out += ["", fp]
        out += ["", "Install, planning latency, open-loop delay test (ADE/FDE vs injected staleness, Epona vs SimLingo) and domain-gap caveats, as written in the report:", ""]
        secs = U.pick_sections(t, KEYS, 2200)
        out += secs[:7] if secs else ["_report has no matching sections yet_"]
        tabs = U.tables(t, 3)
        if tabs:
            out += ["", "Report tables:", ""] + tabs
    for c in csvs[:4]:
        rows = U.read_csv(c)
        out += ["", f"`{os.path.basename(c)}`: {len(rows)} rows"]
    out += ["", U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
