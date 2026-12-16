"""Candidate plain readings (2 lines per table) appended by build.py after a section; the lead edits them. Numbers as of the 45/45 and 60/60 completions."""
READINGS = {
    "sec_stress": (
        "Reading (candidate, check against the table at build time): gap RMS follows total age: YOLO-World on the edge and YOLOv8x cloud are best without a network (3.3 m RMS, age 160 to 220 ms), "
        "GDINO tiny on the edge is worst (6.3 to 6.4 m, age 390 to 435 ms, 3.6 to 4.1 fps, min TTC down to 2.6 s). "
        "No rung collides and min gap stays about 17 m everywhere, so the scenario separates rungs by tracking and TTC, not by crashes; wifi adds about 1 m and 5g about 1.5 m RMS. n = 3 per cell: differences under about 0.5 m RMS are within noise. <!-- NARRATIVE -->"),
    "sec_qwen": (
        "Reading (candidate): Qwen 7B decision on the edge and cloud brakes in 5/5 runs for the car at 40 and 60 mph with no collision (e2e 240 to 315 ms, brake received about 70 to 88 m), but never brakes for the person at 20 or 30 mph (4/5 to 5/5 collisions): the failure is pedestrian recognition/range, not the network. "
        "The 3B model on the real Orin (about 520 to 580 ms per answer) brakes in only 0 to 3 of 5 runs and collides in 3/5 to 5/5, with rate-aware only slightly better than fixed W=0.5 s. n = 5 per cell, so one run changes a rate by 20 points; phantom is n/a for decision mode. <!-- NARRATIVE -->"),
}
