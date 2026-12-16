"""3. Decisions of the night: DECISION lines in overnight_log.md since 2026-12-15 17:00, grouped by tag."""
import re

from . import util_c as U
from . import sec_new_decisions as ND


def _link(text, ids):
    """D-IDs whose decision text shares a distinctive phrase (>= 4 words) or a commit/path token with the log line."""
    low = re.sub(r"\s+", " ", text.lower())
    hit = []
    for i, dec in ids.items():
        words = re.findall(r"[a-z0-9_/.-]+", dec.lower())
        for k in range(len(words) - 3):
            if " ".join(words[k:k + 4]) in low:
                hit.append(i)
                break
    return hit



def build():
    ents = [e for e in U.night_entries() if "DECISION" in e[2]]
    if not ents:
        return "_No DECISION lines logged since 17:00 yet._"
    ids = {i: (c[1] if len(c) > 1 else "") for n, i, c in ND.parse(U.read(ND.LOGP))}
    by = {}
    for a, tag, text in ents:
        by.setdefault(tag, []).append((a, text))
    out = []
    for tag in sorted(by):
        out.append(f"**[{tag}]** ({len(by[tag])})")
        for a, t in by[tag]:
            t = t.replace("DECISION:", "").replace("DECISION", "").strip()
            lk = _link(t, ids)
            out.append(f"- {U.hhmm(a)} {t[:400]}" + (f" (see {', '.join(lk[:3])})" if lk else ""))
        out.append("")
    out.append(f"Total {len(ents)} decisions from {len(by)} tags. Full text: `docs/internal/overnight_log.md` (gitignored).")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
