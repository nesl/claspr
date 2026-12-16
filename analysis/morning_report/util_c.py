"""Shared helpers for the repC morning-report sections (status, vlm, vla, wam, kits, housekeeping, decisions, anomalies, questions)."""
import csv
import glob
import os
import re
import subprocess

ROOT = "/home/pragya/claspr"
WT = "/home/pragya/claspr-wt"
LOG = os.path.join(ROOT, "docs/internal/overnight_log.md")
NARR = "<!-- NARRATIVE -->"


def sh(cmd, timeout=20):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def roots():
    return [ROOT] + sorted(glob.glob(WT + "/*"))


def find(pattern, sub="results/summaries"):
    """Newest file matching pattern (glob) in main and all worktrees under sub."""
    hits = []
    for r in roots():
        hits += glob.glob(os.path.join(r, sub, pattern))
    hits = [h for h in hits if os.path.isfile(h)]
    return max(hits, key=os.path.getmtime) if hits else None


def find_all(pattern, sub="results/summaries"):
    hits = []
    for r in roots():
        hits += glob.glob(os.path.join(r, sub, pattern))
    return sorted(set(hits))


def read(path):
    try:
        return open(path, errors="replace").read()
    except Exception:
        return None


def read_csv(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def num(x):
    try:
        return float(x)
    except Exception:
        return None


def mtime(path):
    import time
    return time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(path)))


def sections(text):
    """[(level, heading, body)] split on markdown headings."""
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if cur:
                out.append(cur)
            cur = [len(m.group(1)), m.group(2).strip(), []]
        elif cur:
            cur[2].append(line)
    if cur:
        out.append(cur)
    return [(l, h, "\n".join(b).strip()) for l, h, b in out]


def pick_sections(text, keywords, maxchars=2500):
    res = []
    for l, h, b in sections(text):
        if any(k in h.lower() for k in keywords) and b:
            res.append(f"**{h}**\n\n{b[:maxchars]}" + (" [...]" if len(b) > maxchars else ""))
    return res


def first_para(text, maxchars=900):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and not p.strip().startswith("#")]
    return paras[0][:maxchars] if paras else ""


def title_of(text):
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return ""


def tables(text, maxn=3, maxrows=30):
    blocks, cur = [], []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("|"):
            cur.append(line)
        else:
            if len(cur) >= 3:
                blocks.append("\n".join(cur[:maxrows]))
            cur = []
    return blocks[:maxn]


def not_run(what):
    return f"_{what}: not run yet (no data found at build time)._"


def log_entries():
    """Parse the overnight log into (abs_minute, tag, text); abs_minute counts from 2026-12-15 00:00 (rollovers unwrapped, scanning backwards from the end so the last line is day 2/3)."""
    if not os.path.exists(LOG):
        return []
    raw = []
    for line in open(LOG, errors="replace"):
        m = re.match(r"^(\d\d):(\d\d)\s+\[([A-Za-z0-9_]+)\]\s+(.*)", line.rstrip("\n"))
        if m:
            raw.append((int(m.group(1)) * 60 + int(m.group(2)), m.group(3), m.group(4)))
    # unwrap backwards: last line is on day D (=1 -> 12-16 if before 12:00 else 12-15)
    out, day = [], None
    prev = None
    for mins, tag, text in reversed(raw):
        if prev is None:
            day = 1 if mins < 12 * 60 else 0
        elif mins - prev > 6 * 60:  # going back in time but clock jumped up: previous calendar day
            day -= 1
        prev = mins
        out.append((day * 1440 + mins, tag, text))
    out.reverse()
    return out


NIGHT_START = 17 * 60  # 2026-12-15 17:00


def night_entries():
    return [e for e in log_entries() if e[0] >= NIGHT_START]


def hhmm(absmin):
    return f"{(absmin % 1440) // 60:02d}:{absmin % 60:02d}"
