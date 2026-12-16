"""One-rep smoke test of the final sweep stack (conflict_v1 scene, dynamic + wifi network, resources, Orin energy), through the A6000
scheduler at priority 7 and the Orin lock. The command line does not contain 'runners.sd.run_sweep', so the scheduler does not count it as the
priority-1 sweep driver. Usually started by runners/sd/smoke_final.sh (starts CARLA 2600 for the run only and removes it afterwards)."""
import sys

from runners.sd import run_sweep


def main(argv=None):
    base = ["--live", "--label", "smoke_final", "--scene", "conflict_v1", "--framing", "jpeg", "--trigger", "time_window_rate",
            "--gaps", "50", "--nets", "dynamic,wifi", "--policies", "arbiter,always_device,always_edge", "--reps", "1",
            "--prio", "7", "--max-episodes", "6", "--yield-s", "0"]
    return run_sweep.main(base + list(argv if argv is not None else sys.argv[1:]))


if __name__ == "__main__":
    main()
