"""5. Ranked questions for the user: day-2 list (open ones only) plus new ones from the data."""
from . import util_c as U

OPEN = [
    ("H100 access (host, user, sudo or Docker, driver >= 550, GitHub reachable or use `pack.sh`) so `deploy/h100/setup.sh` can run; nothing has run on an H100. Same for Thor access: `deploy/thor/setup.sh` is untested on a Thor."),
    ("SD arbiter claim: the 176-episode sweep replaces the n=3 batches. Is it enough to claim the arbiter result per network, or do you want more reps and a physically occluded reveal? " + U.NARR),
    ("SB_long censoring: GDINO tiny/base still detect at 400 m (Town04 500 m is the longest straight in this image). Accept \"range at least 400 m\" or build a longer road?"),
    ("Orin storage: root disk still 2 to 3 GB free with a periodic tmpfs wipe; can you free space or add a disk so SimLingo closed loop, YOLO-World TensorRT, and Qwen quantisation can run on the device?"),
    ("Licence check before sharing SimLingo weights or repo (nothing from the repo is committed)."),
]
NEW = [
    ("Which controller version is canonical for the paper (v3 vs v4, coast-with-prediction vs Ch3 brake-and-stop parity), given the controller section? " + U.NARR),
    ("SC_stress result: do the A6000 and Orin cells tell the story you want, or should we add reps or a harsher scenario? " + U.NARR),
    ("VLM efficiency ablation: which proposed variants (see the VLM section) should get full SB / Orin runs? " + U.NARR),
    ("SimLingo VLA and Epona: are the edge / Orin / cloud tiers and the open-loop delay test enough, given the domain gap (CARLA vs the Epona training data)? " + U.NARR),
    ("Qwen 7B decision (edge/cloud) vs 3B (device) cells: report them as separate rungs or as one Qwen rung with a size-by-tier note? " + U.NARR),
    ("Disk: free space on `/` is near the 40 GB floor during long matrices; may we clear old frame dumps or move more to `/mnt/ssd/claspr`? " + U.NARR),
]
CLOSED = ("Closed since day 2 (decided by you or done tonight): controller fallback (coast-with-prediction default, Ch3 as parity), trigger default "
          "(`time_window_rate`, fixed W = `dnn_era`), integral term in the headway law, Qwen 7B/3B split, Class A device tier, Orin idle-power baseline.")


def build():
    qs = OPEN + NEW
    return "\n".join([f"{i}. {q}" for i, q in enumerate(qs, 1)] + ["", CLOSED])


if __name__ == "__main__":
    print(build())
