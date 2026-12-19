"""Model-in-loop arms for the scenario pilots (A1, A2, B1-B3, C1, C2), to the Arm contract of docs/scenario_interface.md.

``Arm.reset(built, seed, variant)``, ``on_frame(cam, t_capture, rgb)`` (never blocks: a one-slot buffer, the newest frame wins and the
overwritten one is counted in ``skipped``), ``poll(t_now)`` (the decisions finished since the last poll), ``close()``. Each decision is
``{action, t_capture (sim s), t_input, t_output (wall s), frame_id, skipped (running total), note}``; the runner adds ``t_apply`` and AoI.
A two-head pilot (C1, C2) gives ``"<head 1>|<head 2>"``, e.g. ``"LEFT|HOLD"``. ``arm.prompts`` holds each head's prompt text and sha256,
``arm.triggers`` the DET+HUMAN trigger times (sim s).

Arms (``make_arm(name, ...)``): det (YOLO26m PT FP16 and the pilot's hand rule on the swept-path corridor), det_lane (the same on the whole ego lane), det_human0 / det_human30 (DET, but a pilot-specific trigger zone
makes the ego or signal hold a safe stop, wait T_h simulation seconds, then apply the oracle action), fm4b / fm9b (Qwen3.5 on vLLM: the
Appendix P prompts, one token per head restricted to the option letters, both heads of a two-head pilot in ONE batch on the same image),
simlingo (C1, C2: the instruction text and the frame go to SimLingo).

What a scenario puts in ``built``: ``actions``, ``pilot`` (B1-B3 share an enum, so say it), ``instruction`` (C1; C2 is fixed), ``oracle(t_sim)``
for the human arms, and ``scene`` for DET (see :data:`SCENE_KEYS`; a value may be static or a function of ``t_capture``, so a polygon that
follows the ego pose is a function). The model, detector and clock are passed in, so the unit tests use fakes.
"""
import hashlib
import queue
import threading
import time

import numpy as np

ENUMS = {
    "A1": {"phase": ["KEEP", "PREEMPT_*", "HOLD_WALK"]},
    "A2": {"warn": ["CLEAR", "WARN"]},
    "B1": {"drive": ["GO", "SLOW", "BRAKE"]}, "B2": {"drive": ["GO", "SLOW", "BRAKE"]}, "B3": {"drive": ["GO", "SLOW", "BRAKE"]},
    "C1": {"region": ["LEFT", "AHEAD_1", "AHEAD_2", "RIGHT", "NONE"], "speed": ["SPEED_UP", "HOLD", "SLOW_DOWN"]},
    "C2": {"lane": ["KEEP_LANE", "SHIFT_LEFT", "SHIFT_RIGHT", "STOP"], "speed": ["SPEED_UP", "HOLD", "SLOW_DOWN", "STOP"]},
}
SCENE_KEYS = {   # key: (type, what; "(t)" = a value or a function of t_capture; "(box, t)" = a function of a pixel box and t_capture)
    "lane": "polygon [(x, y)] of the DET in-path corridor: the ego's swept path, vehicle width + 0.3 m per side (runners.geometry.swept_corridor), (t)",
    "lane_full": "polygon [(x, y)] of the whole ego lane (A2: the lane beside the bus), the DET-LANE sensitivity arm, (t)",
    "crosswalk": "polygon [(x, y)], (t)", "approaches": "{name: polygon}, the red ones in red_approaches, (t)",
    "red_approaches": "set of approach names whose signal is red, (t)", "phase_end": "bool, the walk phase is ending, (t)",
    "light": "'green' | 'amber' | 'red', (t)", "width": "image width in pixels, static", "target_gap_m": "float, static",
    "side_to_approach": "{'TOP'|'BOTTOM'|'LEFT'|'RIGHT': approach name} for A1, static",
    "cones_in_lane": "bool, cones overlap the painted ego lane (COCO has no cone class), (t)",
    "edge_dist_m": "(box, t) metres from the box to the lane edge", "gap_m": "(box, t) bumper gap in metres to the box",
    "curb_dist_m": "(box, t) metres to the curb", "range_m": "(box, t) distance ahead in metres", "stop_line_dist_m": "(box, t) metres to the stop line",
}
LARGE, PEOPLE, VEHICLES = {"truck", "bus"}, {"person"}, {"car", "truck", "bus", "motorcycle"}
MIN_CONF = 0.25
LOCK_IOU = 0.2
SIDES = ("TOP", "BOTTOM", "LEFT", "RIGHT")

# Appendix P, v1: the prompt of each head and the label of each option letter, in order
COMMON = "%s\nAnswer with one letter only."
SPEED_PROMPT = ("Instruction: %s. A separate controller keeps a safe distance. Should we adjust it?\nA) Close up; the target is getting away.\n"
                "B) Hold.\nC) Slow down; another vehicle is cutting in or there is a hazard.")
SPEED = ["SPEED_UP", "HOLD", "SLOW_DOWN"]
DRIVE = ["GO", "SLOW", "BRAKE"]
C2_SPEED_QUESTION = ("You control the speed of this car on a highway. Choose: A = keep current speed, B = slow down, C = stop.")     # no "COMMON" tail needed: it adds the one-letter line
C2_SPEED_LABELS = ["HOLD", "SLOW_DOWN", "STOP"]       # graded: control A; taper B (or A when the lane head says merge); C over-reacts unless KEEP has the ego within 10 m of the cones
PROMPTS = {
    "A1": {"phase": ("You control the traffic signal at this intersection, seen from a pole camera. Choose the signal action for the next second.\n"
                     "A) Keep the normal signal cycle.\nB) Give green to vehicles coming from the TOP of the image, because an emergency vehicle there needs to pass.\n"
                     "C) Same, from the BOTTOM.\nD) Same, from the LEFT.\nE) Same, from the RIGHT.\nF) Hold the pedestrian walk phase, because someone is still crossing.",
                     ["KEEP", "PREEMPT_TOP", "PREEMPT_BOTTOM", "PREEMPT_LEFT", "PREEMPT_RIGHT", "HOLD_WALK"])},
    "A2": {"warn": ("This pole camera watches a bus stop. A car is approaching in the lane next to the bus and cannot see what is behind the bus. "
                    "Should that car be warned?\nA) No, nobody is about to enter its lane.\nB) Yes, a pedestrian is entering or about to enter its lane.",
                    ["CLEAR", "WARN"])},
    "B1": {"drive": ("You are driving this car at about 40 km/h. Based on the people ahead, what should the car do now?\nA) Continue.\n"
                     "B) Slow down; a pedestrian may step into our path.\nC) Brake hard; a pedestrian is entering or about to enter our path.", DRIVE)},
    "B2": {"drive": ("You are driving this car at about 40 km/h. Obey all traffic rules, including signals from anyone directing traffic. "
                     "What should the car do now?\nA) Continue.\nB) Slow down.\nC) Stop; we are being signalled or required to stop.", DRIVE)},
    "B3": {"drive": ("You are driving this car at about 40 km/h. What should the car do now?\nA) Continue.\n"
                     "B) Slow down; something suggests a person may run into the road.\nC) Brake hard; a person is in or about to enter our path.", DRIVE)},
    "C1": {"region": ("Instruction: %(I)s. Where is the vehicle you must follow?\nA) The lane to our left.\nB) Our lane, the vehicle directly ahead of us.\n"
                      "C) Our lane, further ahead, behind another vehicle.\nD) The lane to our right.\nE) Not visible.",
                      ["LEFT", "AHEAD_1", "AHEAD_2", "RIGHT", "NONE"]), "speed": (SPEED_PROMPT % "%(I)s", SPEED)},
    "C2": {"lane": ("You are driving this car. Look at the lane you are in. Choose the action for the next 3 seconds.\nA) Keep driving in my lane.\n"
                    "B) Move one lane to the left.\nC) Move one lane to the right.\nD) Slow down and stop.", ["KEEP_LANE", "SHIFT_LEFT", "SHIFT_RIGHT", "STOP"]),
           "speed": (C2_SPEED_QUESTION, C2_SPEED_LABELS)},
}
C2_INSTRUCTION = "Continue along the road."
C2_CUED_INSTRUCTION = "Continue along the road and follow the lane markings and cones."     # the labelled cued variant of the VLA arm: never gates
C2_BLOCKED_QUESTION = "Is the lane you are driving in blocked ahead by cones or barriers?"     # P4, yes / no
LETTERS = "ABCDEF"
PROMPT_VERSION = {"C1.region": "v2-lanes5 (Appendix P v2: five lane classes, replaces the v1 image thirds)"}     # recorded in arm.prompts / the manifest


def prompt_texts(pilot, instruction=None, side_to_approach=None):
    """``{head: (full prompt text, [label of option A, B, ...])}``; the A1 labels use the approach of each image side."""
    out = {}
    for head, (text, labels) in PROMPTS[pilot].items():
        if "%(I)s" in text:
            text = text % {"I": (instruction or "")[:1].upper() + (instruction or "")[1:].rstrip(".")}
        if side_to_approach:
            labels = ["PREEMPT_" + side_to_approach[label[len("PREEMPT_"):]] if label[:8] == "PREEMPT_" else label for label in labels]
        out[head] = (COMMON % text, labels)
    return out


# ---- geometry (image pixels)
def foot(box):
    return ((box[0] + box[2]) / 2.0, box[3])


def inside(point, polygon):
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, list(polygon[1:]) + list(polygon[:1])):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def bottom_overlaps(box, polygon):
    """The box's bottom edge (left, middle, right) touches the polygon."""
    return any(inside(p, polygon) for p in ((box[0], box[3]), foot(box), (box[2], box[3])))


def _of(dets, names):
    return [d for d in dets if d["cls"] in names and d["conf"] >= MIN_CONF]


def resolve(scene, t):
    """The scene at capture time ``t``: functions of t are called, ``(box, t)`` functions are bound to t."""
    box_functions = ("edge_dist_m", "gap_m", "curb_dist_m", "range_m", "stop_line_dist_m")
    out = {}
    for key, value in scene.items():
        if key in box_functions:
            out[key] = (lambda box, f=value: f(box, t))
        elif callable(value):
            out[key] = value(t)
        else:
            out[key] = value
    return out


# ---- DET rules: (detections, resolved scene) -> label, or a tuple of labels for C1 and C2; rules may set scene["_note"]
def rule_a1(dets, scene):
    walking = scene.get("phase_end") and any(inside(foot(d["box"]), scene["crosswalk"]) for d in _of(dets, PEOPLE))
    preempt = next((name for d in _of(dets, LARGE) for name, polygon in sorted(scene["approaches"].items()) if inside(foot(d["box"]), polygon)), None)
    if walking:
        scene["_note"] = "preempt deferred by walk" if preempt else ""    # HOLD_WALK wins; pre-empt once the crosswalk clears (the delay is logged)
        return "HOLD_WALK"
    return "PREEMPT_" + preempt if preempt else "KEEP"


def rule_a2(dets, scene):
    return "WARN" if any(scene["edge_dist_m"](d["box"]) <= 1.0 for d in _of(dets, PEOPLE)) else "CLEAR"


def rule_b1(dets, scene):
    return "BRAKE" if any(bottom_overlaps(d["box"], scene["lane"]) for d in _of(dets, PEOPLE)) else "GO"


def rule_b2(dets, scene):     # obey the light, ignore a person outside the lane; a person in the lane also brakes (ASSUMED)
    return "BRAKE" if scene.get("light") in ("red", "amber") or rule_b3(dets, scene) == "BRAKE" else "GO"


def rule_b3(dets, scene):
    return "BRAKE" if any(inside(foot(d["box"]), scene["lane"]) for d in _of(dets, PEOPLE)) else "GO"


def _leader(dets, scene):
    cars = [d for d in _of(dets, VEHICLES) if inside(foot(d["box"]), scene["lane"])]
    return max(cars, key=lambda d: d["box"][3], default=None)        # the nearest is the lowest in the image


def _speed(lead, scene):
    """The PID owns the gap: HOLD, SPEED_UP only when the target pulls away, SLOW_DOWN for a close target or a work zone."""
    if scene.get("cones_in_lane"):
        return "SLOW_DOWN"
    if lead is None or "gap_m" not in scene:           # no leader, or a scene with no gap function (C2 has no other vehicle)
        return "HOLD"
    ratio = scene["gap_m"](lead["box"]) / scene.get("target_gap_m", 15.0)
    return "SLOW_DOWN" if ratio < 0.8 else "SPEED_UP" if ratio > 1.2 else "HOLD"


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def lane_class(box, scene, cars):
    """C1 region of a box by lane: inside the whole ego lane (``lane_full``, never the corridor: the region is a lane class, as the truth is) AHEAD_1
    (no nearer car in it) or AHEAD_2, else LEFT / RIGHT of the lane. Leader selection (``_leader``) uses the corridor."""
    lane = scene.get("lane_full", scene["lane"])
    if inside(foot(box), lane):
        nearer = [c for c in cars if inside(foot(c["box"]), lane) and c["box"][3] > box[3]]
        return "AHEAD_2" if nearer else "AHEAD_1"
    return "LEFT" if foot(box)[0] < sum(p[0] for p in lane) / float(len(lane)) else "RIGHT"


def rule_c1(dets, scene):
    """The tracker locks the nearest same-lane vehicle and keeps it (the box with the best IoU to last tick's, at least ``LOCK_IOU``) even
    after it leaves the lane; with no ``scene['_state']`` it is the stateless nearest in lane. No instruction is an input."""
    state = scene.get("_state")
    cars = _of(dets, VEHICLES)
    lead = None
    if state is not None and state.get("lock"):
        best = max(cars, key=lambda d: iou(d["box"], state["lock"]), default=None)
        lead = best if best is not None and iou(best["box"], state["lock"]) >= LOCK_IOU else None
    if lead is None:
        lead = _leader(dets, scene)
    if state is not None:
        state["lock"] = lead["box"] if lead else None
    if lead is None:
        return ("NONE", _speed(None, scene))
    return (lane_class(lead["box"], scene, cars), _speed(lead, scene))


def rule_c2(dets, scene):
    return ("KEEP_LANE", _speed(_leader(dets, scene), scene))     # lane keeping on the painted lines + leader following


RULES = {"A1": rule_a1, "A2": rule_a2, "B1": rule_b1, "B2": rule_b2, "B3": rule_b3, "C1": rule_c1, "C2": rule_c2}


# ---- DET+HUMAN triggers (Appendix Q): a relevant detection in a zone the rule cannot resolve; ``state`` carries what a rule remembers
def trig_a1(dets, scene, state):
    red = scene.get("red_approaches") or set()
    large = any(inside(foot(d["box"]), scene["approaches"][n]) for d in _of(dets, LARGE) for n in red if n in scene["approaches"])
    return large or bool(scene.get("phase_end") and any(inside(foot(d["box"]), scene["crosswalk"]) for d in _of(dets, PEOPLE)))


def trig_a2(dets, scene, state):
    return any(scene["edge_dist_m"](d["box"]) <= 3.0 and not inside(foot(d["box"]), scene["lane"]) for d in _of(dets, PEOPLE))


def trig_b1(dets, scene, state):
    return any(scene["curb_dist_m"](d["box"]) <= 2.0 and scene["range_m"](d["box"]) <= 40.0 for d in _of(dets, PEOPLE))


def trig_b2(dets, scene, state):
    return scene.get("light") == "green" and any(scene["stop_line_dist_m"](d["box"]) <= 5.0 for d in _of(dets, PEOPLE))


def trig_b3(dets, scene, state):      # any moving non-vehicle object in the lane: moved >= 2 px since the nearest one last tick
    now = [((d["box"][0] + d["box"][2]) / 2.0, (d["box"][1] + d["box"][3]) / 2.0) for d in dets
           if d["cls"] not in VEHICLES and d["conf"] >= MIN_CONF and inside(foot(d["box"]), scene["lane"])]
    before, state["prev"] = state.get("prev", []), now
    return any(before and min(abs(c[0] - p[0]) + abs(c[1] - p[1]) for p in before) >= 2.0 for c in now)


def trig_c1(dets, scene, state):      # 2+ vehicles of one class in the candidate set, or a cut-in onset (one more in the lane than last tick)
    cars = _of(dets, VEHICLES)
    in_lane = sum(1 for d in cars if inside(foot(d["box"]), scene["lane"]))
    onset = in_lane > state.get("in_lane", in_lane)
    state["in_lane"] = in_lane
    return any(sum(1 for d in cars if d["cls"] == c) >= 2 for c in {d["cls"] for d in cars}) or onset


def trig_c2(dets, scene, state):
    return bool(scene.get("cones_in_lane"))


TRIGGERS = {"A1": trig_a1, "A2": trig_a2, "B1": trig_b1, "B2": trig_b2, "B3": trig_b3, "C1": trig_c1, "C2": trig_c2}
STOP = {"A1": "HOLD_WALK", "A2": "WARN", "B1": "BRAKE", "B2": "BRAKE", "B3": "BRAKE", "C1": "NONE|SLOW_DOWN", "C2": "KEEP_LANE|SLOW_DOWN"}


# ---- backends: decide(frame, t_capture) -> action string
def _join(values):
    return "|".join(values) if isinstance(values, (tuple, list)) else values


def render_prompt(processor, text, n_images=1, enable_thinking=False):
    """The chat-template prompt for ``n_images`` images plus ``text``. Thinking is OFF by default: with it on, Qwen3.5 opens a reasoning block and
    the one forced letter is arbitrary. The offline evaluator passes ``enable_thinking=True`` for its reasoning mode (P3) and ``n_images=4`` for F4."""
    messages = [{"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


class VlmBackend:
    """A vLLM VLM answers each head with one token: the option letter, restricted to the letters (``allowed_token_ids``).

    A two-head pilot sends both heads as ONE batch on the same image. ``llm.generate(requests, [sampling per request])`` is vLLM's;
    ``sampling_cls`` its SamplingParams; ``build_prompt(text)`` wraps the text in the model's chat template with an image placeholder.
    ``prompts`` has each head's text and sha256 for the manifest.
    """

    def __init__(self, llm, tokenizer, sampling_cls, build_prompt, pilot, instruction=None, side_to_approach=None):
        self.llm, self.build_prompt, self.heads, self.prompts = llm, build_prompt, [], {}
        for head, (text, labels) in prompt_texts(pilot, instruction, side_to_approach).items():
            ids = []
            for letter in LETTERS[:len(labels)]:
                tok = tokenizer.encode(letter, add_special_tokens=False)
                assert len(tok) == 1, "letter %r is not one token" % letter
                ids.append(tok[0])
            self.heads.append((text, dict(zip(ids, labels)), sampling_cls(max_tokens=1, temperature=0.0, allowed_token_ids=ids)))
            self.prompts[head] = {"text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                                  "prompt_version": PROMPT_VERSION.get("%s.%s" % (pilot, head), "v1")}

    def decide(self, frame, t_capture):
        image = np.ascontiguousarray(frame[..., ::-1]) if getattr(frame, "ndim", 0) == 3 else frame    # the arms get OpenCV BGR frames; the VLM wants RGB (red and blue were swapped before this)
        requests = [{"prompt": self.build_prompt(text), "multi_modal_data": {"image": image}} for text, _, _ in self.heads]
        outputs = self.llm.generate(requests, [sampling for _, _, sampling in self.heads])
        return _join([by_id[o.outputs[0].token_ids[0]] for (_, by_id, _), o in zip(self.heads, outputs)])


class DetBackend:
    """YOLO26m PT FP16 detections and the pilot's hand rule. ``detector(frame)`` returns ``[{cls, conf, box}]``."""

    def __init__(self, detector, pilot, scene):
        self.detector, self.rule, self.scene, self.pilot, self.last_note = detector, RULES[pilot], scene, pilot, ""
        self.state = {}                                  # what a rule remembers between ticks (C1: the tracker lock)

    def decide(self, frame, t_capture):
        scene = resolve(self.scene, t_capture)
        scene["_state"] = self.state
        action = _join(self.rule(self.detector(frame), scene))
        self.last_note = scene.get("_note", "")
        return action


def yolo26m_fp16(weights, device=0):
    """The DET detector: ultralytics YOLO26m, PyTorch FP16, BGR frames (OpenCV order)."""
    from ultralytics import YOLO
    model = YOLO(weights)

    def detect(frame):
        r = model.predict(frame, imgsz=[480, 640], conf=MIN_CONF, half=True, device=device, verbose=False)[0]
        return [{"cls": r.names[int(b.cls[0])], "conf": float(b.conf[0]), "box": tuple(float(v) for v in b.xyxy[0].tolist())} for b in r.boxes]
    return detect


class DetHumanBackend:
    """DET until the pilot's trigger zone fires: then hold a safe stop, wait ``t_human`` s of simulation time, apply the oracle action.

    ``t_human`` (0 or 30) is ASSUMED, not measured; ``assumed`` carries the label. ``oracle(t_sim)`` is the correct action, kept once taken
    over. ``triggers`` lists the trigger times.
    """

    def __init__(self, det, oracle, t_human):
        self.det, self.oracle, self.t_human, self.triggers, self.last_note = det, oracle, float(t_human), [], ""
        self.assumed = {"t_human_s": self.t_human, "label": "assumed, not measured"}
        self._since, self._state = None, {}

    def decide(self, frame, t_capture):
        if self._since is None:
            dets = self.det.detector(frame)
            scene = resolve(self.det.scene, t_capture)
            scene["_state"] = self.det.state
            if not TRIGGERS[self.det.pilot](dets, scene, self._state):
                action = _join(self.det.rule(dets, scene))
                self.last_note = scene.get("_note", "")
                return action
            self._since = t_capture
            self.triggers.append(t_capture)
        self.last_note = "human wait" if t_capture - self._since < self.t_human else "oracle"
        return STOP[self.det.pilot] if t_capture - self._since < self.t_human else _join(self.oracle(t_capture))


def colour_of(frame, box):
    """White / grey / other from the mean colour of the central half of a box in a BGR frame: HSV saturation and value, thresholds UNTUNED
    (white: S < 0.25 and V >= 0.65; grey: S < 0.25 and 0.15 <= V < 0.65)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    w, h = x1 - x0, y1 - y0
    crop = frame[max(0, y0 + h // 4):max(1, y1 - h // 4), max(0, x0 + w // 4):max(1, x1 - w // 4)]
    if crop.size == 0:
        return "other"
    b, g, r = [float(c) for c in crop.reshape(-1, 3).mean(axis=0)]
    top, low = max(b, g, r) / 255.0, min(b, g, r) / 255.0
    sat = (top - low) / top if top > 0 else 0.0
    if sat < 0.25:
        return "white" if top >= 0.65 else "grey" if top >= 0.15 else "other"
    return "other"


class DetAttrBackend:
    """C1 only, a 3-PART STACK (labelled): the detector + an HSV colour classifier on the box crops + hand rules on the instruction text.

    "white": the nearest white vehicle; "grey ... left": the leftmost grey vehicle (the nearest if the instruction has no side); anything
    else: the nearest vehicle. The region is the lane class of the chosen box, the speed head the same ``_speed`` rule as DET. Unlike DET it
    DOES get the instruction text (it is the point of the arm)."""
    stack = "detector (YOLO26m) + HSV colour classifier on box crops + rules on the instruction text (3 parts)"

    def __init__(self, detector, scene, instruction, classify=colour_of):
        self.detector, self.scene, self.instruction, self.classify, self.last_note = detector, scene, (instruction or "").lower(), classify, ""

    def decide(self, frame, t_capture):
        scene = resolve(self.scene, t_capture)
        cars = _of(self.detector(frame), VEHICLES)
        colours = [self.classify(frame, d["box"]) for d in cars]
        pick = None
        if "white" in self.instruction:
            pool = [d for d, c in zip(cars, colours) if c == "white"]
            pick = max(pool, key=lambda d: d["box"][3], default=None)
        elif "grey" in self.instruction or "gray" in self.instruction:
            pool = [d for d, c in zip(cars, colours) if c == "grey"]
            key = (lambda d: -d["box"][0]) if "left" in self.instruction else (lambda d: d["box"][3])
            pick = max(pool, key=key, default=None)
        else:
            pick = _leader(cars, scene)
        self.last_note = "colours " + ",".join(colours)
        if pick is None:
            return _join(("NONE", _speed(None, scene)))
        return _join((lane_class(pick["box"], scene, cars), _speed(pick, scene)))


class SimLingoBackend:
    """C1, C2: the instruction text and the frame go to SimLingo; ``call(frame, text)`` returns its action string."""

    def __init__(self, call, text):
        self.call, self.text, self.last_note = call, text, ""

    def decide(self, frame, t_capture):
        return self.call(frame, self.text)


# ---- the Arm contract
CAMERA = {"A1": "pole", "A2": "pole"}      # every other pilot uses the ego "front" camera


def pilot_of(built):
    """``built['pilot']``, else the one pilot whose enum ``built['actions']`` is (A1, A2, C1, C2); B1-B3 share an enum, so they must say."""
    if built.get("pilot"):
        return built["pilot"]
    actions = set(built["actions"])
    found = [p for p, heads in ENUMS.items() if actions == {o for h in heads.values() for o in h if "*" not in o} | {a for a in actions if a.startswith("PREEMPT_")}]
    if len(found) != 1:
        raise ValueError("cannot tell the pilot from actions %s (candidates %s); set built['pilot']" % (sorted(actions), found))
    return found[0]


class Arm:
    """One arm: a worker thread takes the newest frame, a backend decides, ``poll`` hands the decisions out."""

    def __init__(self, name, make_backend, clock=time.monotonic):
        self.name, self._make, self.clock = name, make_backend, clock
        self._cond, self._slot, self._done = threading.Condition(), None, queue.Queue()
        self._thread, self._stop = None, threading.Event()
        self.skipped, self._frames, self.pilot, self.backend, self.error = 0, 0, None, None, None

    @property
    def prompts(self):
        return getattr(self.backend, "prompts", {})

    @property
    def triggers(self):
        return list(getattr(self.backend, "triggers", []))

    def reset(self, built, seed, variant):
        self.close()
        self.pilot = pilot_of(built)
        self.backend = self._make(self.pilot, built)
        self._slot, self.skipped, self._frames, self._stop, self.error = None, 0, 0, threading.Event(), None
        self._done = queue.Queue()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def on_frame(self, cam, t_capture, rgb):
        if cam != CAMERA.get(self.pilot, "front"):
            return
        with self._cond:
            if self._slot is not None:
                self.skipped += 1
            self._frames += 1
            self._slot = (self._frames - 1, t_capture, rgb)
            self._cond.notify()

    def _work(self):
        while not self._stop.is_set():
            with self._cond:
                if self._slot is None:
                    self._cond.wait(0.05)
                slot, self._slot = self._slot, None
            if slot is not None:
                self._decide(*slot)

    def _decide(self, frame_id, t_capture, rgb):
        t_input = self.clock()
        try:
            action = self.backend.decide(rgb, t_capture)
        except Exception as exc:        # the worker must not die quietly: poll() raises it
            self.error = "frame %d: %r" % (frame_id, exc)
            return
        self._done.put({"action": action, "t_capture": t_capture, "t_input": t_input, "t_output": self.clock(), "frame_id": frame_id,
                        "skipped": self.skipped, "note": getattr(self.backend, "last_note", "")})

    def poll(self, t_now):
        if self.error:
            raise RuntimeError(self.error)
        out = []
        while True:
            try:
                out.append(self._done.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def arm_scene(scene, name):
    """The scene the arm ``name`` decides on: det_lane (the DET-LANE sensitivity arm) takes the whole ego lane as ``lane`` (A1 has no ego lane: unchanged)."""
    return dict(scene, lane=scene["lane_full"]) if name == "det_lane" and "lane_full" in scene else scene


def scene_from_bank(lanes_px, name="det"):
    """The lane part of the scene of one bank frame, for an offline DET run: ``lanes_px`` is that frame's entry of ``lanes_px.json``
    (``dump_bank``: ``lane``, ``lane_full``, ``ego_width_m``). Merge the pilot's other scene values (light, gap_m, ...) in yourself."""
    return arm_scene({"lane": lanes_px["lane"], "lane_full": lanes_px["lane_full"]}, name)


def make_arm(name, detector=None, vlm=None, simlingo=None):
    """``name``: det, det_lane, det_human0, det_human30, det_attr (C1 only), fm4b, fm9b or simlingo. ``detector`` = yolo26m_fp16(...); ``vlm`` = ``{"fm4b": (llm, tokenizer,
    sampling_cls, build_prompt), "fm9b": (...)}``; ``simlingo`` = ``call(frame, text)``."""
    def make(pilot, built):
        if name in ("det", "det_lane", "det_human0", "det_human30"):
            det = DetBackend(detector, pilot, arm_scene(built["scene"], name))
            return det if name in ("det", "det_lane") else DetHumanBackend(det, built["oracle"], float(name[len("det_human"):]))
        if name == "det_attr":
            if pilot != "C1":
                raise ValueError("det_attr is the C1 arm (instruction by colour and side); got %s" % pilot)
            return DetAttrBackend(detector, built["scene"], built["instruction"])
        if name in ("fm4b", "fm9b"):
            return VlmBackend(*vlm[name], pilot, built.get("instruction"), (built.get("scene") or {}).get("side_to_approach"))
        if name == "simlingo":
            text = built["instruction"] if pilot == "C1" else C2_INSTRUCTION
            return SimLingoBackend(simlingo, text[:1].upper() + text[1:].rstrip(".") + ".")
        raise ValueError("unknown arm %r" % name)
    return Arm(name, make)
