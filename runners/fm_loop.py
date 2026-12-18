"""Model-in-loop arms for the scenario pilots (A1, A2, B1-B3, C1, C2), to the Arm contract of docs/scenario_interface.md.

``Arm.reset(built, seed, variant)``, ``on_frame(cam, t_capture, rgb)`` (never blocks: a one-slot buffer, the newest frame wins and the
overwritten one is counted in ``skipped``), ``poll(t_now)`` (the decisions finished since the last poll), ``close()``. Each decision is
``{action, t_capture (sim s), t_input, t_output (wall s), frame_id, skipped (running total)}``; the runner adds ``t_apply`` and AoI.
A two-head pilot (C1, C2) gives ``"<head 1>|<head 2>"``, e.g. ``"LEFT|HOLD"``.

Arms (``make_arm(name, ...)``): det (YOLO26m PT FP16 and the pilot's hand rule), fm4b and fm9b (Qwen3.5 on vLLM, ONE token per head restricted to the enum's codes with
``allowed_token_ids``), simlingo (C1, C2: a decision becomes SimLingo's language instruction).

The model, detector, clock and oracle are passed in, so the unit tests use fakes. What a scenario must put in ``built``: ``actions`` (the enum),
``pilot`` (its id, else inferred from the enum), and for DET ``scene`` (pixel geometry of the arm's camera: ``lane`` polygon for B and C,
``crosswalk``, ``approaches`` {name: polygon}, ``phase_end`` for A1, ``edge_dist_m(box)`` for A2, ``light`` for B2, ``width``, ``gap_m(box)``,
``target_gap_m`` for C2); for the human arms ``oracle(t_sim)``. Assumptions to confirm are marked ASSUMED.
"""
import queue
import threading
import time

# pilot -> head -> options. A1's PREEMPT options depend on the scene's approaches (see options()).
ENUMS = {
    "A1": {"phase": ["KEEP", "PREEMPT_*", "HOLD_WALK"]},
    "A2": {"warn": ["CLEAR", "WARN"]},
    "B1": {"drive": ["GO", "SLOW", "BRAKE"]}, "B2": {"drive": ["GO", "SLOW", "BRAKE"]}, "B3": {"drive": ["GO", "SLOW", "BRAKE"]},
    "C1": {"region": ["LEFT", "CENTER", "RIGHT", "NONE"], "speed": ["SPEED_UP", "HOLD", "SLOW_DOWN"]},
    "C2": {"lane": ["KEEP_LANE", "SHIFT_LEFT", "SHIFT_RIGHT"], "speed": ["SPEED_UP", "HOLD", "SLOW_DOWN"]},
}
LARGE, PEOPLE, VEHICLES = {"truck", "bus"}, {"person"}, {"car", "truck", "bus", "motorcycle"}
MIN_CONF = 0.25


def options(pilot, head, scene=None):
    """The enum of one head; A1's ``PREEMPT_*`` expands to one option per approach in ``scene['approaches']``."""
    out = []
    for o in ENUMS[pilot][head]:
        out += ["PREEMPT_" + a for a in sorted((scene or {}).get("approaches", {}))] if o == "PREEMPT_*" else [o]
    return out


# ---- geometry (image pixels)
def foot(box):
    return ((box[0] + box[2]) / 2.0, box[3])


def inside(point, polygon):
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def bottom_overlaps(box, polygon):
    """The box's bottom edge (left, middle, right) touches the polygon."""
    return any(inside(p, polygon) for p in ((box[0], box[3]), foot(box), (box[2], box[3])))


def _of(dets, names):
    return [d for d in dets if d["cls"] in names and d["conf"] >= MIN_CONF]


# ---- DET rules: (detections, scene) -> label, or a tuple of labels for C1 and C2
def rule_a1(dets, scene):
    if scene.get("phase_end") and any(inside(foot(d["box"]), scene["crosswalk"]) for d in _of(dets, PEOPLE)):
        return "HOLD_WALK"        # ASSUMED to win over a preemption when both hold
    for d in _of(dets, LARGE):    # DET cannot tell an ambulance from any large vehicle
        for name, polygon in sorted(scene["approaches"].items()):
            if inside(foot(d["box"]), polygon):
                return "PREEMPT_" + name
    return "KEEP"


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


def rule_c1(dets, scene):
    lead = _leader(dets, scene)
    if lead is None:
        return ("NONE", "HOLD")
    x = foot(lead["box"])[0] / scene["width"]
    return ("LEFT" if x < 1 / 3.0 else "RIGHT" if x > 2 / 3.0 else "CENTER", "HOLD")    # the depth PID holds the gap from the region


def rule_c2(dets, scene):
    lead = _leader(dets, scene)
    if lead is None:
        return ("KEEP_LANE", "SPEED_UP")      # free road: ASSUMED
    ratio = scene["gap_m"](lead["box"]) / scene.get("target_gap_m", 15.0)
    return ("KEEP_LANE", "SLOW_DOWN" if ratio < 0.8 else "SPEED_UP" if ratio > 1.2 else "HOLD")


RULES = {"A1": rule_a1, "A2": rule_a2, "B1": rule_b1, "B2": rule_b2, "B3": rule_b3, "C1": rule_c1, "C2": rule_c2}


# ---- backends: decide(frame, t_capture) -> action string
def _join(values):
    return "|".join(values) if isinstance(values, (tuple, list)) else values


class VlmBackend:
    """A vLLM VLM answers each head with one token from the enum.

    Each option gets a one-character code (A, B, C ...) listed in the prompt; the decode is restricted to the codes' token ids, so the
    answer is always valid. A two-head pilot (C1, C2) sends one request per head. ``llm.generate(requests, sampling)`` is vLLM's;
    ``sampling_cls`` its SamplingParams; ``build_prompt(text)`` wraps the question in the model's chat template with an image placeholder.
    """
    CODES = "ABCDEFGH"

    def __init__(self, llm, tokenizer, sampling_cls, build_prompt, pilot, questions, scene=None):
        self.llm, self.build_prompt = llm, build_prompt
        self.heads = []
        for head in ENUMS[pilot]:
            opts = options(pilot, head, scene)
            ids = []
            for code in self.CODES[:len(opts)]:
                tok = tokenizer.encode(code, add_special_tokens=False)
                assert len(tok) == 1, "code %r is not one token" % code
                ids.append(tok[0])
            listing = " ".join("%s) %s" % (c, o) for c, o in zip(self.CODES, opts))
            self.heads.append((dict(zip(ids, opts)), sampling_cls(max_tokens=1, temperature=0.0, allowed_token_ids=ids),
                               "%s Options: %s. Answer with the letter only." % (questions[head], listing)))

    def decide(self, frame, t_capture):
        values = []
        for by_id, sampling, text in self.heads:
            request = {"prompt": self.build_prompt(text), "multi_modal_data": {"image": frame}}
            values.append(by_id[self.llm.generate([request], sampling)[0].outputs[0].token_ids[0]])
        return _join(values)


class DetBackend:
    """YOLO26m PT FP16 detections and the pilot's hand rule. ``detector(frame)`` returns ``[{cls, conf, box}]``."""

    def __init__(self, detector, pilot, scene):
        self.detector, self.rule, self.scene, self.pilot = detector, RULES[pilot], scene, pilot

    def decide(self, frame, t_capture):
        return _join(self.rule(self.detector(frame), self.scene))


def yolo26m_fp16(weights, device=0):
    """The DET detector: ultralytics YOLO26m, PyTorch FP16, BGR frames (OpenCV order)."""
    from ultralytics import YOLO
    model = YOLO(weights)

    def detect(frame):
        r = model.predict(frame, imgsz=[480, 640], conf=MIN_CONF, half=True, device=device, verbose=False)[0]
        return [{"cls": r.names[int(b.cls[0])], "conf": float(b.conf[0]), "box": tuple(float(v) for v in b.xyxy[0].tolist())} for b in r.boxes]
    return detect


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
        self.skipped, self._frames, self.pilot, self.backend = 0, 0, None, None

    def reset(self, built, seed, variant):
        self.close()
        self.pilot = pilot_of(built)
        self.backend = self._make(self.pilot, built)
        self._slot, self.skipped, self._frames, self._stop = None, 0, 0, threading.Event()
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
        action = self.backend.decide(rgb, t_capture)
        self._done.put({"action": action, "t_capture": t_capture, "t_input": t_input, "t_output": self.clock(), "frame_id": frame_id,
                        "skipped": self.skipped})

    def poll(self, t_now):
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


def make_arm(name, detector=None, vlm=None, simlingo=None, questions=None):
    """``name``: det, det_human0, det_human30, fm4b, fm9b or simlingo. ``detector`` = yolo26m_fp16(...); ``vlm`` = ``{"fm4b": (llm, tokenizer,
    sampling_cls, build_prompt), "fm9b": (...)}``; ``simlingo`` = ``(call, inner arm name)``; ``questions``: the per-head prompt text per pilot."""
    def det(pilot, built):
        return DetBackend(detector, pilot, built["scene"])

    def make(pilot, built):
        if name == "det":
            return det(pilot, built)
        if name in ("fm4b", "fm9b"):
            return VlmBackend(*vlm[name], pilot, questions[pilot], built.get("scene"))
        raise ValueError("unknown arm %r" % name)
    return Arm(name, make)
