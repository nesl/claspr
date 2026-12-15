"""Network state for the arbiter: profile name + RTT percentiles from the delay traces."""
import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NetworkState:
    name: str
    rtt_p50_ms: float = 0.0
    rtt_p90_ms: float = 0.0

    @classmethod
    def from_trace(cls, name, trace_path):
        if trace_path is None:
            return cls(name, 0.0, 0.0)
        v = np.loadtxt(trace_path)
        return cls(name, float(np.percentile(v, 50)), float(np.percentile(v, 90)))

    @classmethod
    def from_config(cls, name, network_yaml_dict, base_dir):
        prof = network_yaml_dict["profiles"][name]
        tr = prof.get("trace")
        return cls.from_trace(name, os.path.join(base_dir, tr) if tr else None)
