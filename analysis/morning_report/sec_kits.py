"""Thor and H100 kit status."""
from . import util_c as U


def _kit(name, rep, tag):
    p = U.find(rep)
    nl = [e for e in U.night_entries() if e[1] == tag]
    if not p:
        return f"**{name}**: no report found."
    t = U.read(p)
    out = [f"**{name}** (`{rep}`, {U.mtime(p)}): {U.title_of(t)}"]
    fp = U.first_para(t, 500)
    if fp:
        out.append(fp)
    ex = U.pick_sections(t, ["exercised", "tested", "not run", "unfinished", "status", "questions"], 1800)
    out += ex if ex else []
    if nl:
        out.append(f"Night log: {len(nl)} lines, last {U.hhmm(nl[-1][0])}: {nl[-1][2][:160]}")
    return "\n\n".join(out)


def build():
    return "\n\n".join([_kit("Thor kit", "thor_report.md", "thor"), _kit("H100 kit", "h100_report.md", "h100"),
                        "Neither device was available to us; both kits were exercised on flash CPU / read-only Orin only. " + U.NARR])


if __name__ == "__main__":
    print(build())
