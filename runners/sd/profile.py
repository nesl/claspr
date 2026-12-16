"""Latency / accuracy profile source for the decision table.

Reads the measured profiling CSVs:
  results/summaries/profiling_rungs.csv   per-rung total_p50/p95/p99_ms, gpu memory, det_rate_visible, ...
                                          (A6000, batch 1, rung names as written by analysis/profiling)
  results/summaries/class_*_results.csv   metric,tier,n,mean,sd  (kept as tier-level context; not used for ranking)
  results/summaries/thor_profiling.csv    OPTIONAL, same format as orin_profiling.csv (deploy/thor/profile.sh); placement source `thor`
                                          (label measured_thor). Absent file: device_thor stays unavailable, nothing else changes.
  results/summaries/orin_profiling.csv    OPTIONAL, same columns as profiling_rungs.csv plus `rung` per row;
                                          a `device` column is ignored (the file describes the Orin).
Placement -> source: edge_a6000 and cloud use profiling_rungs.csv (E0: the A6000 stands in for both);
device_orin uses orin_profiling.csv if present, else is unavailable (or A6000 latency * latency_scale if the
placement config says `fallback_scale`).

Percentile note: the profiling files carry p50/p95/p99, not p90. `lat_p90` is taken as total_p90_ms if the
column exists, else total_p95_ms (an upper bound of p90, so feasibility is conservative).
Model load time comes from results/summaries/profiling/raw/all_<rung>.json (`load_s`).
Rungs not in the CSVs (YOLO11n, SimLingo action-only, ...) come from the `rungs:` extras in the table YAML.
"""
import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional


def _f(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


@dataclass
class RungProfile:
    rung: str
    placement: str
    lat_p50_ms: float
    lat_p90_ms: float
    gpu_mem_mb: float = 0.0
    accuracy: Dict[str, float] = field(default_factory=dict)   # metric name -> value (higher is better)
    cold_start_ms: float = 0.0     # first inference after load (CUDA/cuDNN init)
    load_ms: float = 0.0           # weights to GPU, server start
    source: str = ""


def load_rung_csv(path, placement, source=None, rung_map=None):
    out = {}
    rung_map = rung_map or {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            p50 = _f(row.get("total_p50_ms"))
            p90 = _f(row.get("total_p90_ms")) or _f(row.get("total_p95_ms"))
            if p50 is None or p90 is None:
                continue
            acc = {}
            for k in ("det_rate_visible", "mean_iou_visible"):
                v = _f(row.get(k))
                if v is not None:
                    acc[k] = v
            name = rung_map.get(row["rung"], row["rung"])
            if name is None:
                continue           # variant not used by the arbiter
            out[name] = RungProfile(
                rung=name, placement=placement, lat_p50_ms=p50, lat_p90_ms=p90,
                gpu_mem_mb=_f(row.get("gpu_mem_torch_peak_mb")) or 0.0, accuracy=acc,
                source=source or os.path.basename(path))
    return out


def load_tier_metrics(path):
    """class_*_results.csv -> {(metric, tier): (mean, sd, n)}."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if "metric" in row and "tier" in row:
                out[(row["metric"], row["tier"])] = (_f(row.get("mean")), _f(row.get("sd")), _f(row.get("n")))
    return out


class ProfileSource:
    """profiles[(rung, placement)] -> RungProfile."""

    def __init__(self):
        self.profiles = {}
        self.tier_metrics = {}
        self.loaded = []
        self.placement_source = {}   # placement -> label recorded in arbiter_meta (measured_orin, a6000, emulated_...)

    def add(self, prof):
        self.profiles[(prof.rung, prof.placement)] = prof

    @classmethod
    def from_dir(cls, summaries_dir, placements=None, extras=None):
        """placements: {name: {source: a6000|orin, fallback_scale: float|None}}"""
        self = cls()
        placements = placements or {"edge_a6000": {"source": "a6000"}, "cloud": {"source": "a6000"}}
        a6000 = os.path.join(summaries_dir, "profiling_rungs.csv")
        orin = os.path.join(summaries_dir, "orin_profiling.csv")
        a6000_rows = load_rung_csv(a6000, "?") if os.path.exists(a6000) else {}
        orin_map = next((v.get("rung_map") for v in placements.values() if v.get("source") == "orin"), None)
        orin_rows = load_rung_csv(orin, "?", rung_map=orin_map) if os.path.exists(orin) else {}
        thor = os.path.join(summaries_dir, "thor_profiling.csv")
        thor_map = next((v.get("rung_map") for v in placements.values() if v.get("source") == "thor"), None)
        thor_rows = load_rung_csv(thor, "?", rung_map=thor_map) if os.path.exists(thor) else {}
        for r, p in a6000_rows.items():      # measured model load time (s) from the profiling run
            jf = os.path.join(summaries_dir, "profiling", "raw", "all_%s.json" % r)
            if os.path.exists(jf):
                with open(jf) as fh:
                    ls = json.load(fh).get("load_s")
                p.load_ms = float(ls) * 1000.0 if ls is not None else 0.0
        if a6000_rows:
            self.loaded.append(a6000)
        if orin_rows:
            self.loaded.append(orin)
        if thor_rows:
            self.loaded.append(thor)
        for pl, spec in placements.items():
            if spec.get("source") == "thor":
                for r, p in thor_rows.items():
                    self.add(RungProfile(r, pl, p.lat_p50_ms, p.lat_p90_ms, p.gpu_mem_mb, dict(p.accuracy), 0.0, p.load_ms, source=p.source))
                self.placement_source[pl] = "measured_thor" if thor_rows else "unavailable"
                continue
            src = a6000_rows if spec.get("source", "a6000") == "a6000" else orin_rows
            scale = spec.get("fallback_scale")
            if spec.get("source") == "orin" and not orin_rows and scale:
                src, k = a6000_rows, float(scale)   # emulated: A6000 latency * scale
                self.placement_source[pl] = "emulated_a6000_x%g" % k
            else:
                k = 1.0
                self.placement_source[pl] = "measured_orin" if spec.get("source") == "orin" else "a6000"
                if spec.get("source") == "orin" and not orin_rows:
                    self.placement_source[pl] = "unavailable"
            self.placement_source[pl] += ""

            for r, p in src.items():
                self.add(RungProfile(r, pl, p.lat_p50_ms * k, p.lat_p90_ms * k, p.gpu_mem_mb,
                                     dict(p.accuracy), 0.0, p.load_ms, source=p.source + (" x%.2f(emulated)" % k if k != 1 else "")))
        for ex in (extras or []):
            if "lat_p50_ms" not in ex:
                continue          # override-only entry (cold_start/load for a CSV rung)
            for pl in ex.get("placements", list(placements)):
                scale = float(placements.get(pl, {}).get("extras_scale", 1.0))
                self.add(RungProfile(
                    ex["rung"], pl, ex["lat_p50_ms"] * scale, ex["lat_p90_ms"] * scale, ex.get("gpu_mem_mb", 0.0),
                    dict(ex.get("accuracy", {})), ex.get("cold_start_ms", 0.0), ex.get("load_ms", 0.0), "yaml_extras"))
            # extras may also carry cold_start/load for CSV rungs
        for ov in (extras or []):
            for key, p in self.profiles.items():
                if key[0] == ov["rung"] and p.source != "yaml_extras":
                    p.cold_start_ms = ov.get("cold_start_ms", p.cold_start_ms)
                    p.load_ms = ov.get("load_ms", p.load_ms)
                    for m, v in ov.get("accuracy", {}).items():
                        p.accuracy.setdefault(m, v)
        for f in sorted(os.listdir(summaries_dir)) if os.path.isdir(summaries_dir) else []:
            if f.startswith("class_") and f.endswith("_results.csv"):
                self.tier_metrics.update(load_tier_metrics(os.path.join(summaries_dir, f)))
        return self

    def get(self, rung, placement) -> Optional[RungProfile]:
        return self.profiles.get((rung, placement))

    def rungs(self):
        return sorted({k[0] for k in self.profiles})
