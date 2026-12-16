"""4. Anomalies: curated carry-forward list plus ANOMALY / failed lines found in the log tonight."""
from . import util_c as U

CARRIED = [
    "Padded device emulation (Ch3 72 ms) was wrong; real YOLO11m TRT server time is about 18 ms. Earlier device-tier numbers are superseded (`emulated=true`).",
    "Class C camera latency was CARLA camera delivery plus depth conversion, not a queue; GPU placement moved it about 20 ms, so GPU1 runs are excluded from tables.",
    "Class C settled gap error is positive and filtered jerk is delay-driven; raw CARLA jerk is noise. The scenario never gets within 23 m (does not stress safety).",
    "Controller fragility to detection dropouts: a blackout of 1 s or more left the ego stopped under the Ch3 fallback (now superseded by the coast-with-prediction default; check the controller section).",
    "Per-frame e2e for real-Orin runs is model-based (flash and Orin clocks are not synchronised); the client-clock trigger e2e agrees.",
    "GDINO tiny phantom brakes (18 of 24 person runs) are detector false positives; the rate-aware trigger does not help. Qwen decision mode has no phantom measure (n/a, whole-frame answer: the IoU rule flags its synthetic box).",
    "SD near-critical 5g: arbiter 2/3 collisions on day 2, worse than wifi, unexplained (see the sweep for the larger sample).",
    "Orin shared environment: root disk 2 to 3 GB free; weights in `/dev/shm` are wiped periodically by something else. A `pgrep` and read-only `svc.sh status` from the SD agent touched the Orin outside the one-agent rule (no GPU load).",
    "Repo hygiene: tracked `__pycache__` reappeared twice after rebases (main has 0 now); two merge commits remain from before the single-branch rule.",
    "Qwen coverage in SB was thin (1 rep per edge/cloud cell on day 2); the night Qwen 7B matrix (60 runs) addresses this for the decision mode.",
]
TONIGHT = [
    "Idle CARLA containers (sb 2100, cc 2300) were up and loaded the 3090 Ti during SD sweep episodes before about 17:30 PST: camera latency of those episodes may be inflated. Later, cc 2300 was removed after every run.",
    "cc Orin stress cells ran concurrently with the sweep with their own per-run CARLA between about 16:00 and 18:00 PST (Orin lock only, no A6000 lock): extra load on the 3090 Ti during sweep episodes.",
    "The SD sweep was restarted after a CARLA client abort (exit 134).",
    "The first 24 SD sweep episodes were reused from earlier batches (baseline and near-critical day-2 batches); they were not re-run under identical conditions.",
    "Class A device e2e is not like-for-like with cloud/edge (Orin model-based timing; different detector sizes: YOLO11n/m on the Orin).",
    "Qwen decision phantom is n/a (whole-frame yes/no answer; no localisation).",
    "Per-frame e2e for real-Orin runs is model-based, not measured on a shared clock.",
]
KEYS = ("ANOMALY", "failed", "FAILED", "abort", "crash", "rc=134", "ok=False")


def build():
    out = ["Carried forward from day 2:", ""] + [f"- {a}" for a in CARRIED]
    out += ["", "Known from tonight:", ""] + [f"- {a}" for a in TONIGHT]
    found = [e for e in U.night_entries() if any(k in e[2] for k in KEYS)]
    found = [e for e in found if not (e[2].startswith(("st_", "SD_")) and "ok=True" in e[2])]
    out += ["", f"Found in the overnight log since 17:00 (tags ANOMALY / failed / abort; {len(found)} lines):", ""]
    out += [f"- {U.hhmm(a)} [{tag}] {t[:300]}" for a, tag, t in found] or ["- none yet"]
    out += ["", U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
