"""What changed in the taxonomy since the day-2 report: one line per class x rung.
Curated from the known changes; tiers.yaml, the FM backend registry and night DECISION lines are read live for cross-checks."""
import os
import re

from . import util_c as U

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMMON = "real Orin tier (YOLO11m TRT 544x960), JPEG framing, rate-aware trigger default"

# (class, rung/cell, what changed, documented in, log keywords for live hits)
ROWS = [
    ("A", "cloud YOLO11x / edge YOLO11l TRT", "unchanged detectors; strict pairing and two speed estimators (day 2)", "class_a_results.md", ["class a"]),
    ("A", "device YOLO11m (real Orin)", "NEW tier: Class A device run on the real Orin; e2e not like-for-like", "class_a_results.md, orin_report.md", ["class a device"]),
    ("A", "device YOLO11n (real Orin)", "NEW tier: smaller engine for the device rung", "class_a_results.md, orin_report.md", ["yolo11n"]),
    ("B (SB)", "YOLO11m / YOLO11x", f"{COMMON}; edge/cloud/device(real Orin); 5 reps for paper cells", "sb_report.md, orin_fm_sb.md", ["rate", "trigger"]),
    ("B (SB)", "YOLO-World", "real-Orin rung (3 reps); rate-aware default; JPEG", "fm_rungs_sb.md, orin_fm_sb.md", ["yoloworld", "yolo-world"]),
    ("B (SB)", "Grounding DINO tiny / base", "tiny on real Orin (too slow for W=0.5 s, rate-aware fires); base in SB_long; phantom brakes from detections", "orin_fm_rate.md, sb_long.md, phantom_brake.md", ["gdino"]),
    ("B (SB)", "Qwen2.5-VL 3B decision", "device rung (3B) with Orin cells; phantom n/a; output policy guided decoding + per-mode max_tokens", "orin_qwen3b_cells.md", ["qwen3b", "qwen 3b", "guided"]),
    ("B (SB)", "Qwen2.5-VL 7B decision", "NEW night matrix (edge/cloud decision rung, 60 runs)", "sb_report.md (night), queue_status.md", ["qwen7b", "qwen 7b"]),
    ("B (SB)", "SimLingo (VLA)", "NEW: closed-loop VLA cells in SB/SC_stress via the VLA matrix (prio 5)", "vla_report.md, sl_report.md", ["vla", "simlingo"]),
    ("C (SC)", "dd / dc / cd / cc x YOLO11m TRT", "controller v4 (integral term with anti-windup, coast-with-prediction fallback default); real Orin device tier", "cc_report.md, class_c_v2_results.md", ["controller", "v4", "coast"]),
    ("C (SC_stress)", "stress rungs (YOLO11m TRT Orin, YOLO-World Orin/edge, GDINO tiny edge, YOLOv8x cloud) x none/wifi/5g", "NEW stress scenario (45 runs), Orin cells on the Orin lock only", "cc_report.md, sec_stress table", ["stress"]),
    ("SD", "arbiter / always-edge / always-device / static-phase", "176-episode reveal-gap sweep; new EMERGENCY-phase rule; warm standby; Orin profile in the arbiter", "sd_report.md, docs/sd_design.md", ["emergency", "sweep", "arbiter"]),
    ("SA", "scenario SA (day-2 tracks sa/pf)", "no change tonight beyond JPEG framing and real-Orin profiles", "sa_report.md, pf_report.md", []),
    ("VLA", "SimLingo action-only (merged LoRA, sdpa, compile)", "NEW night track: tiers edge / Orin / cloud wifi / 5g, plan age at actuation", "vla_report.md", ["vla"]),
    ("WAM", "Epona", "NEW night track: install, planning latency, open-loop delay test vs SimLingo (A6000 prio 4)", "wam_report.md", ["epona", "wam"]),
]


def _tiers():
    t = U.read(os.path.join(REPO, "configs/tiers.yaml")) or ""
    names = re.findall(r"^  (\w+):\s*$", t, re.M)
    en = re.findall(r"^  (\w+):\s*\n(?:    .*\n)*?    enabled: (true|false)", t, re.M)
    return names, {n: e for n, e in en}


def _backends():
    t = ""
    for f in sorted(os.listdir(os.path.join(REPO, "runners/fm"))):
        if f.startswith("backends") and f.endswith(".py"):
            t += U.read(os.path.join(REPO, "runners/fm", f)) or ""
    return sorted(set(re.findall(r'n (?:==|\.startswith\() ?\(?"([a-z0-9_]+)', t)))


def build():
    ents = [e for e in U.night_entries() if "DECISION" in e[2]]
    names, en = _tiers()
    tl = ", ".join("%s (%s)" % (n, en.get(n, "?")) for n in names) or "n/a"
    out = [f"Tiers in `configs/tiers.yaml`: {tl} (enabled flags are config defaults; real-Orin runs use their own meta).",
           f"FM backends registered (`runners/fm/backends*.py`): {', '.join(_backends()) or 'n/a'}.", "",
           "| class | rung / cell | what changed since the day-2 report | documented in | night DECISIONs matching |", "|---|---|---|---|---|"]
    for cls, rung, chg, doc, kws in ROWS:
        hits = [e for e in ents if any(k in e[2].lower() for k in kws)]
        h = "; ".join(f"{U.hhmm(a)} [{t}]" for a, t, _ in hits[:3]) or "-"
        out.append(f"| {cls} | {rung} | {chg} | {doc} | {h} |")
    out += ["", "Rows are curated from the plan and day-2 report; the last column lists night DECISION lines that mention the rung. " + U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
