"""3. Decisions of the night: DECISION lines in overnight_log.md since 2026-12-15 17:00, grouped by tag."""
from . import util_c as U


def build():
    ents = [e for e in U.night_entries() if "DECISION" in e[2]]
    if not ents:
        return "_No DECISION lines logged since 17:00 yet._"
    by = {}
    for a, tag, text in ents:
        by.setdefault(tag, []).append((a, text))
    out = []
    for tag in sorted(by):
        out.append(f"**[{tag}]** ({len(by[tag])})")
        for a, t in by[tag]:
            t = t.replace("DECISION:", "").replace("DECISION", "").strip()
            out.append(f"- {U.hhmm(a)} {t[:400]}")
        out.append("")
    out.append(f"Total {len(ents)} decisions from {len(by)} tags. Full text: `docs/internal/overnight_log.md` (gitignored).")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
