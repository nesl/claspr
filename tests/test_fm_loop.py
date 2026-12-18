"""Model-in-loop arms: DET rules, constrained VLM decode, the Arm contract (newest frame wins), DET+HUMAN and SimLingo (all with fakes)."""
import threading
import time

import pytest

from runners import fm_loop as fl

LANE = [(300, 600), (500, 600), (450, 300), (350, 300)]            # a lane polygon in pixels
SCENE = {"lane": LANE, "width": 900, "crosswalk": [(100, 500), (700, 500), (700, 560), (100, 560)], "phase_end": False, "light": "green",
         "approaches": {"N": [(0, 0), (400, 0), (400, 200), (0, 200)], "E": [(500, 0), (900, 0), (900, 200), (500, 200)]},
         "edge_dist_m": lambda box: 0.5 if box[0] < 100 else 3.0, "gap_m": lambda box: 20.0, "target_gap_m": 15.0}


def det(cls, box, conf=0.9):
    return {"cls": cls, "conf": conf, "box": box}


PERSON_IN_LANE = det("person", (390, 400, 410, 480))                 # foot (400, 480) inside the lane


def test_polygon_and_box_helpers():
    assert fl.inside((400, 450), LANE) and not fl.inside((100, 450), LANE)
    assert fl.bottom_overlaps((250, 400, 330, 500), LANE) and not fl.bottom_overlaps((100, 400, 150, 500), LANE)


def test_b_rules_brake_only_as_specified():
    assert fl.rule_b1([PERSON_IN_LANE], SCENE) == "BRAKE" and fl.rule_b1([], SCENE) == "GO"
    wide = det("person", (200, 400, 320, 480))                       # foot x=260 is outside the lane, the box reaches it: B1 brakes, B3 does not
    assert fl.rule_b1([wide], SCENE) == "BRAKE" and fl.rule_b3([wide], SCENE) == "GO"
    assert fl.rule_b3([PERSON_IN_LANE], SCENE) == "BRAKE" and fl.rule_b3([det("person", (390, 400, 410, 480), 0.1)], SCENE) == "GO"
    assert fl.rule_b2([], dict(SCENE, light="red")) == "BRAKE" and fl.rule_b2([], dict(SCENE, light="amber")) == "BRAKE"
    outside = det("person", (50, 400, 80, 480))
    assert fl.rule_b2([outside], SCENE) == "GO"                      # ignores a person outside the lane, so it cannot see the officer
    assert fl.rule_b2([PERSON_IN_LANE], SCENE) == "BRAKE"


def test_a1_preempts_any_large_vehicle_and_holds_the_walk_at_phase_end():
    truck = det("truck", (100, 100, 200, 190))
    assert fl.rule_a1([truck], SCENE) == "PREEMPT_N" and fl.rule_a1([det("car", (100, 100, 200, 190))], SCENE) == "KEEP"
    walker = det("person", (300, 480, 320, 550))
    assert fl.rule_a1([walker, truck], SCENE) == "PREEMPT_N"          # phase not over: the walker alone does not hold
    assert fl.rule_a1([walker, truck], dict(SCENE, phase_end=True)) == "HOLD_WALK" and fl.rule_a1([], dict(SCENE, phase_end=True)) == "KEEP"


def test_a2_warns_for_a_person_within_a_metre_of_the_lane_edge():
    assert fl.rule_a2([det("person", (50, 300, 80, 400))], SCENE) == "WARN" and fl.rule_a2([det("person", (600, 300, 630, 400))], SCENE) == "CLEAR"


def test_c_rules_lock_the_nearest_same_lane_vehicle():
    near, far = det("car", (360, 400, 440, 560)), det("car", (390, 330, 410, 360))
    assert fl.rule_c1([far, near], SCENE) == ("CENTER", "HOLD") and fl.rule_c1([], SCENE) == ("NONE", "HOLD")
    side = det("car", (700, 400, 780, 560))                          # not in the lane
    assert fl.rule_c1([side], SCENE) == ("NONE", "HOLD")
    scene = dict(SCENE, gap_m=lambda box: 10.0)
    assert fl.rule_c2([near], scene) == ("KEEP_LANE", "SLOW_DOWN") and fl.rule_c2([near], dict(SCENE, gap_m=lambda b: 20.0)) == ("KEEP_LANE", "SPEED_UP")
    assert fl.rule_c2([near], dict(SCENE, gap_m=lambda b: 15.0)) == ("KEEP_LANE", "HOLD")


def test_options_expand_a1_by_approach():
    assert fl.options("A1", "phase", SCENE) == ["KEEP", "PREEMPT_E", "PREEMPT_N", "HOLD_WALK"]
    assert fl.options("C1", "region") == ["LEFT", "CENTER", "RIGHT", "NONE"]


# ---- the constrained VLM decode
class Tok:
    def encode(self, text, add_special_tokens=False):
        return [ord(text)] if len(text) == 1 else [1, 2]


class Sampling:
    def __init__(self, **kw):
        self.kw = kw


class FakeLlm:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def generate(self, requests, sampling):
        self.calls.append((requests, sampling))
        code = self.answers.pop(0)
        return [type("O", (), {"outputs": [type("T", (), {"token_ids": [ord(code)]})()]})()]


QUESTIONS = {"drive": "Should the car go?", "phase": "Which?", "region": "Where is the white van?", "speed": "Speed?", "warn": "Warn?", "lane": "Lane?"}


def vlm(pilot, answers, scene=None):
    llm = FakeLlm(answers)
    return fl.VlmBackend(llm, Tok(), Sampling, lambda text: "<img>" + text, pilot, QUESTIONS, scene), llm


def test_vlm_decodes_one_token_restricted_to_the_enum_codes():
    backend, llm = vlm("B2", ["C"])
    assert backend.decide("frame", 0.0) == "BRAKE"
    request, sampling = llm.calls[0][0][0], llm.calls[0][1]
    assert sampling.kw == {"max_tokens": 1, "temperature": 0.0, "allowed_token_ids": [ord("A"), ord("B"), ord("C")]}
    assert request["multi_modal_data"] == {"image": "frame"} and "A) GO B) SLOW C) BRAKE" in request["prompt"] and request["prompt"].startswith("<img>")


def test_vlm_two_head_pilots_decode_each_head_and_a1_lists_the_approaches():
    backend, llm = vlm("C1", ["B", "C"])
    assert backend.decide("f", 0.0) == "CENTER|SLOW_DOWN" and len(llm.calls) == 2
    assert llm.calls[1][1].kw["allowed_token_ids"] == [ord("A"), ord("B"), ord("C")]       # speed has 3 options, region 4
    assert llm.calls[0][1].kw["allowed_token_ids"] == [ord("A"), ord("B"), ord("C"), ord("D")]
    a1, _ = vlm("A1", ["C"], SCENE)
    assert a1.decide("f", 0.0) == "PREEMPT_N"


def test_a_multi_token_code_is_refused():
    class Bad(Tok):
        def encode(self, text, add_special_tokens=False):
            return [1, 2]
    with pytest.raises(AssertionError):
        fl.VlmBackend(FakeLlm([]), Bad(), Sampling, str, "A2", QUESTIONS)


# ---- the Arm contract
class Slow:
    def __init__(self):
        self.gate, self.seen = threading.Event(), []

    def decide(self, frame, t_capture):
        self.seen.append(frame)
        self.gate.wait(2.0)
        return "GO"


def arm_with(backend, name="det"):
    arm = fl.Arm(name, lambda pilot, built: backend)
    arm.reset({"pilot": "B2", "actions": ["GO", "SLOW", "BRAKE"]}, 1, "stop")
    return arm


def wait_for(arm, n, timeout=2.0):
    out, end = [], time.time() + timeout
    while len(out) < n and time.time() < end:
        out += arm.poll(0.0); time.sleep(0.005)
    return out


def test_the_newest_frame_wins_and_skips_are_counted():
    backend = Slow(); arm = arm_with(backend)
    arm.on_frame("front", 0.0, "f0")
    for _ in range(200):                                              # the worker has taken f0 and waits at the gate
        if backend.seen: break
        time.sleep(0.005)
    for i, f in enumerate(("f1", "f2", "f3"), 1):                     # f1 and f2 are overwritten while the model is busy
        arm.on_frame("front", i * 0.1, f)
    backend.gate.set()
    out = wait_for(arm, 2); arm.close()
    assert [d["frame_id"] for d in out] == [0, 3] and backend.seen == ["f0", "f3"]
    assert out[1]["skipped"] == 2 and out[1]["t_capture"] == pytest.approx(0.3) and out[1]["action"] == "GO"
    assert out[1]["t_output"] >= out[1]["t_input"]


def test_other_cameras_are_ignored_and_a1_listens_to_the_pole():
    backend = Slow(); backend.gate.set(); arm = arm_with(backend)
    arm.on_frame("pole", 0.0, "p"); arm.on_frame("front", 0.1, "f")
    assert [d["t_capture"] for d in wait_for(arm, 1)] == [0.1] and arm.skipped == 0
    arm.close()
    a1 = fl.Arm("det", lambda pilot, built: backend)
    a1.reset({"pilot": "A1", "actions": ["KEEP", "HOLD_WALK"]}, 1, "walker")
    a1.on_frame("front", 0.2, "f"); a1.on_frame("pole", 0.3, "p")
    assert [d["t_capture"] for d in wait_for(a1, 1)] == [0.3]
    a1.close()


def test_det_arm_end_to_end_with_a_fake_detector():
    arm = fl.make_arm("det", detector=lambda frame: [PERSON_IN_LANE])
    arm.reset({"pilot": "B1", "actions": ["GO", "SLOW", "BRAKE"], "scene": SCENE}, 1, "step_out")
    arm.on_frame("front", 1.5, "frame")
    out = wait_for(arm, 1); arm.close()
    assert out[0]["action"] == "BRAKE" and out[0]["t_capture"] == 1.5


def test_pilot_must_be_given_when_the_enum_is_shared():
    with pytest.raises(ValueError):
        fl.pilot_of({"actions": ["GO", "SLOW", "BRAKE"]})
    assert fl.pilot_of({"actions": ["GO", "SLOW", "BRAKE"], "pilot": "B3"}) == "B3"


# ---- DET+HUMAN and SimLingo
def human(t_human, dets):
    arm_det = fl.DetBackend(lambda frame: dets[0], "B2", SCENE)
    return fl.DetHumanBackend(arm_det, lambda t: "SLOW", t_human), dets


def test_det_human_acts_like_det_until_something_happens_then_waits_then_follows_the_oracle():
    backend, dets = human(30, [[]])
    assert backend.decide("f", 0.0) == "GO"
    dets[0] = [PERSON_IN_LANE]                                        # the rule fires at t=10: stop and wait 30 s of simulation time
    assert backend.decide("f", 10.0) == "BRAKE" and backend.decide("f", 39.9) == "BRAKE"
    dets[0] = []                                                      # whatever DET sees now, the human has been called
    assert backend.decide("f", 40.0) == "SLOW" and backend.assumed == {"t_human_s": 30.0, "label": "assumed, not measured"}


def test_det_human_zero_applies_the_oracle_at_once_and_an_unsure_detection_calls_the_human():
    backend, dets = human(0, [[PERSON_IN_LANE]])
    assert backend.decide("f", 5.0) == "SLOW"
    unsure, _ = human(30, [[det("person", (50, 400, 80, 480), 0.3)]])    # outside the lane (the rule says GO) but low confidence
    assert unsure.decide("f", 1.0) == "BRAKE"


def test_make_arm_builds_the_human_arms_with_their_delay():
    arm = fl.make_arm("det_human30", detector=lambda f: [])
    arm.reset({"pilot": "B2", "actions": ["GO", "SLOW", "BRAKE"], "scene": SCENE, "oracle": lambda t: "BRAKE"}, 1, "stop")
    assert arm.backend.t_human == 30.0
    arm.close()
    with pytest.raises(ValueError):
        fl.make_arm("nope").reset({"pilot": "B2", "actions": []}, 1, "x")


def test_simlingo_gets_the_decision_as_language():
    assert fl.instruction("C1", "LEFT|HOLD") == "Follow the vehicle on the left and keep your speed."
    assert fl.instruction("C1", "NONE|SLOW_DOWN") == "Drive on the road and slow down."
    assert fl.instruction("C2", "SHIFT_LEFT|SPEED_UP") == "Move to the left lane and speed up."
    texts = []
    inner = type("I", (), {"decide": lambda self, f, t: "CENTER|SPEED_UP"})()
    backend = fl.SimLingoBackend(lambda frame, text: texts.append(text) or "KEEP_LANE|HOLD", "C1", inner)
    assert backend.decide("f", 0.0) == "KEEP_LANE|HOLD" and texts == ["Follow the vehicle ahead and speed up."]
