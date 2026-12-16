"""SimLingo VLA track (vla_report.md and any VLA csv)."""
import os

from . import util_c as U

KEYS = ["brake", "sb", "gap", "stress", "sc_", "plan age", "age", "tier", "wifi", "5g", "orin", "result", "summary", "caveat"]


def build():
    p = U.find("vla_report.md")
    csvs = U.find_all("vla*.csv")
    if not p and not csvs and not U.find("vla_table.md"):
        return U.not_run("SimLingo VLA track (vla_report.md absent)")
    out = []
    if p:
        t = U.read(p)
        out.append(f"Source: `vla_report.md` ({U.mtime(p)}): {U.title_of(t)}")
        fp = U.first_para(t)
        if fp:
            out += ["", fp]
        tabs = U.tables(t, 4)
        secs = U.pick_sections(t, KEYS, 2200)
        out += ["", "Report tables (SB brake behaviour, SC_stress gap RMS / min gap / collisions, plan age at actuation, by tier edge / Orin / cloud wifi / 5g):", ""]
        out += tabs if tabs else ["_no tables in the report yet_"]
        if secs:
            out += ["", "Relevant report sections:", ""] + secs[:6]
    tp = U.find("vla_table.md")
    if tp:
        out += ["", f"`vla_table.md` ({U.mtime(tp)}):", "", (U.read(tp) or "")[:9000]]
    for c in csvs[:4]:
        rows = U.read_csv(c)
        out += ["", f"`{os.path.basename(c)}`: {len(rows)} rows" + (f", columns: {', '.join(list(rows[0])[:12])}" if rows else "")]
    out += ["", U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
