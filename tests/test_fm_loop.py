"""Model-in-loop arms: DET rules and DET+HUMAN triggers, the constrained VLM decode and prompts, the Arm contract (all with fakes)."""
import hashlib
import threading
import time

import pytest

from runners import fm_loop as fl

LANE = [(300, 600), (500, 600), (450, 300), (350, 300)]            # a lane polygon in pixels
SCENE = {"lane": LANE, "width": 900, "crosswalk": [(100, 500), (700, 500), (700, 560), (100, 560)], "phase_end": False, "light": "green",
         "approaches": {"N": [(0, 0), (400, 0), (400, 200), (0, 200)], "E": [(500, 0), (900, 0), (900, 200), (500, 200)]},
         "edge_dist_m": lambda box, t: 0.5 if box[0] < 100 else 3.0, "gap_m": lambda box, t: 20.0, "target_gap_m": 15.0,
         "curb_dist_m": lambda box, t: 1.0, "range_m": lambda box, t: 30.0, "stop_line_dist_m": lambda box, t: 4.0}


def det(cls, box, conf=0.9):
    return {"cls": cls, "conf": conf, "box": box}


PERSON_IN_LANE = det("person", (390, 400, 410, 480))                 # foot (400, 480) inside the lane


def scene(**kw):
    return fl.resolve(dict(SCENE, **kw), 0.0)


def test_scene_values_may_be_functions_of_the_capture_time():
    s = fl.resolve(dict(SCENE, light=lambda t: "red" if t > 5 else "green", lane=lambda t: [(0, 0), (1, 0), (1, 1)], gap_m=lambda box, t: t), 7.0)
    assert s["light"] == "red" and s["lane"][0] == (0, 0) and s["gap_m"]((0, 0, 1, 1)) == 7.0 and fl.resolve(SCENE, 1.0)["width"] == 900


def test_polygon_and_box_helpers():
    assert fl.inside((400, 450), LANE) and not fl.inside((100, 450), LANE)
    assert fl.bottom_overlaps((250, 400, 330, 500), LANE) and not fl.bottom_overlaps((100, 400, 150, 500), LANE)


def test_b_rules_brake_only_as_specified():
    s = scene()
    assert fl.rule_b1([PERSON_IN_LANE], s) == "BRAKE" and fl.rule_b1([], s) == "GO"
    wide = det("person", (200, 400, 320, 480))                       # foot x=260 is outside the lane, the box reaches it: B1 brakes, B3 does not
    assert fl.rule_b1([wide], s) == "BRAKE" and fl.rule_b3([wide], s) == "GO"
    assert fl.rule_b3([PERSON_IN_LANE], s) == "BRAKE" and fl.rule_b3([det("person", (390, 400, 410, 480), 0.1)], s) == "GO"
    assert fl.rule_b2([], scene(light="red")) == "BRAKE" and fl.rule_b2([], scene(light="amber")) == "BRAKE"
    assert fl.rule_b2([det("person", (50, 400, 80, 480))], s) == "GO"      # ignores a person outside the lane, so it cannot see the officer
    assert fl.rule_b2([PERSON_IN_LANE], s) == "BRAKE"


def test_a1_holds_the_walk_over_a_preempt_and_logs_the_deferral():
    truck, walker = det("truck", (100, 100, 200, 190)), det("person", (300, 480, 320, 550))
    assert fl.rule_a1([truck], scene()) == "PREEMPT_N" and fl.rule_a1([det("car", (100, 100, 200, 190))], scene()) == "KEEP"
    assert fl.rule_a1([walker, truck], scene()) == "PREEMPT_N"          # phase not over: the walker alone does not hold
    s = scene(phase_end=True)
    assert fl.rule_a1([walker, truck], s) == "HOLD_WALK" and s["_note"] == "preempt deferred by walk"
    assert fl.rule_a1([walker], scene(phase_end=True)) == "HOLD_WALK" and fl.rule_a1([truck], scene(phase_end=True)) == "PREEMPT_N"


def test_a2_warns_for_a_person_within_a_metre_of_the_lane_edge():
    assert fl.rule_a2([det("person", (50, 300, 80, 400))], scene()) == "WARN" and fl.rule_a2([det("person", (600, 300, 630, 400))], scene()) == "CLEAR"


def test_c_rules_lock_the_nearest_same_lane_vehicle_and_the_speed_head_defaults_to_hold():
    near, far = det("car", (360, 400, 440, 560)), det("car", (390, 330, 410, 360))
    assert fl.rule_c1([far, near], scene(gap_m=lambda b, t: 15.0)) == ("AHEAD_1", "HOLD")
    assert fl.rule_c1([], scene()) == ("NONE", "HOLD")                  # no leader: the PID owns the gap, HOLD
    assert fl.rule_c1([det("car", (700, 400, 780, 560))], scene()) == ("NONE", "HOLD")        # not in the lane
    assert fl.rule_c2([near], scene(gap_m=lambda b, t: 10.0)) == ("KEEP_LANE", "SLOW_DOWN")
    assert fl.rule_c2([near], scene(gap_m=lambda b, t: 20.0)) == ("KEEP_LANE", "SPEED_UP")          # the target pulls away
    assert fl.rule_c2([near], scene(gap_m=lambda b, t: 15.0)) == ("KEEP_LANE", "HOLD")
    assert fl.rule_c2([], scene(cones_in_lane=True)) == ("KEEP_LANE", "SLOW_DOWN")         # work zone


# ---- prompts and the constrained VLM decode
class Tok:
    def encode(self, text, add_special_tokens=False):
        return [ord(text)] if len(text) == 1 else [1, 2]


class Sampling:
    def __init__(self, **kw):
        self.kw = kw


class FakeLlm:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def generate(self, requests, samplings):
        self.calls.append((requests, samplings))
        return [type("O", (), {"outputs": [type("T", (), {"token_ids": [ord(self.answers.pop(0))]})()]})() for _ in requests]


def vlm(pilot, answers, **kw):
    llm = FakeLlm(answers)
    return fl.VlmBackend(llm, Tok(), Sampling, lambda text: "<img>" + text, pilot, **kw), llm


def test_the_prompts_are_appendix_p_and_logged_with_their_sha256():
    backend, _ = vlm("B2", ["C"])
    text = backend.prompts["drive"]["text"]
    assert text.startswith("You are driving this car at about 40 km/h. Obey all traffic rules") and text.endswith("\nAnswer with one letter only.")
    assert backend.prompts["drive"]["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    c1, _ = vlm("C1", ["A", "A"], instruction="follow the grey van on the left")
    assert c1.prompts["region"]["text"].startswith("Instruction: Follow the grey van on the left. Where is the vehicle you must follow?")
    assert c1.prompts["speed"]["text"].startswith("Instruction: Follow the grey van on the left. A separate controller keeps a safe distance.")
    c2, _ = vlm("C2", ["A", "B"])
    assert c2.prompts["speed"]["text"].startswith("You control the speed of this car on a highway. Choose: A = keep current speed, B = slow down, C = stop.") and fl.C2_SPEED_LABELS == ["HOLD", "SLOW_DOWN", "STOP"] and "D) Slow down and stop." in c2.prompts["lane"]["text"]


def test_vlm_decodes_one_token_restricted_to_the_letters():
    backend, llm = vlm("B2", ["C"])
    assert backend.decide("frame", 0.0) == "BRAKE"
    requests, samplings = llm.calls[0]
    assert samplings[0].kw == {"max_tokens": 1, "temperature": 0.0, "allowed_token_ids": [ord("A"), ord("B"), ord("C")]}
    assert requests[0]["multi_modal_data"] == {"image": "frame"} and requests[0]["prompt"].startswith("<img>You are driving")


def test_two_head_pilots_go_in_one_batch_on_the_same_image():
    backend, llm = vlm("C1", ["B", "C"], instruction="Follow the white van")
    assert backend.decide("f", 0.0) == "AHEAD_1|SLOW_DOWN" and len(llm.calls) == 1
    requests, samplings = llm.calls[0]
    assert len(requests) == 2 and requests[0]["multi_modal_data"] == requests[1]["multi_modal_data"] == {"image": "f"}
    assert [s.kw["allowed_token_ids"] for s in samplings] == [[ord(c) for c in "ABCDE"], [ord(c) for c in "ABC"]]


def test_a1_maps_image_sides_to_approaches_and_a_multi_token_letter_is_refused():
    backend, _ = vlm("A1", ["D"], side_to_approach={"TOP": "N", "BOTTOM": "S", "LEFT": "W", "RIGHT": "E"})
    assert backend.decide("f", 0.0) == "PREEMPT_W"
    plain, _ = vlm("A1", ["F"])
    assert plain.decide("f", 0.0) == "HOLD_WALK"

    class Bad(Tok):
        def encode(self, text, add_special_tokens=False):
            return [1, 2]
    with pytest.raises(AssertionError):
        fl.VlmBackend(FakeLlm([]), Bad(), Sampling, str, "A2")


# ---- DET+HUMAN
def human(pilot, t_human, dets, scene_over=None, oracle="SLOW"):
    base = fl.DetBackend(lambda frame: dets[0], pilot, dict(SCENE, **(scene_over or {})))
    return fl.DetHumanBackend(base, lambda t: oracle, t_human), dets


def test_det_human_holds_a_stop_waits_t_human_then_follows_the_oracle_and_counts_triggers():
    backend, dets = human("B2", 30, [[]])
    assert backend.decide("f", 0.0) == "GO" and backend.triggers == []
    dets[0] = [det("person", (50, 400, 80, 480))]                       # within 5 m of the stop line on a green light: the rule says GO, the zone fires
    assert backend.decide("f", 10.0) == "BRAKE" and backend.decide("f", 39.9) == "BRAKE" and backend.last_note == "human wait"
    dets[0] = []
    assert backend.decide("f", 40.0) == "SLOW" and backend.last_note == "oracle" and backend.triggers == [10.0]
    assert backend.assumed == {"t_human_s": 30.0, "label": "assumed, not measured"}


def test_det_human_zero_applies_the_oracle_at_once():
    backend, _ = human("B1", 0, [[det("person", (50, 400, 80, 480))]], oracle="BRAKE")
    assert backend.decide("f", 5.0) == "BRAKE" and backend.triggers == [5.0]


@pytest.mark.parametrize("pilot,dets,over,fires", [
    ("A1", [det("truck", (100, 100, 200, 190))], {"red_approaches": {"N"}}, True),
    ("A1", [det("truck", (100, 100, 200, 190))], {"red_approaches": {"E"}}, False),
    ("A2", [det("person", (50, 300, 80, 400))], {"edge_dist_m": lambda b, t: 2.5}, True),
    ("A2", [det("person", (390, 400, 410, 480))], {"edge_dist_m": lambda b, t: 2.5}, False),         # in the lane: the rule resolves it
    ("B1", [det("person", (50, 300, 80, 400))], {}, True),
    ("B1", [det("person", (50, 300, 80, 400))], {"range_m": lambda b, t: 60.0}, False),
    ("B2", [det("person", (50, 300, 80, 400))], {"light": "red"}, False),
    ("C2", [], {"cones_in_lane": True}, True), ("C2", [], {}, False),
])
def test_the_pilot_specific_trigger_zones(pilot, dets, over, fires):
    assert bool(fl.TRIGGERS[pilot](dets, fl.resolve(dict(SCENE, **over), 0.0), {})) is fires


def test_the_stateful_triggers_see_motion_and_a_cut_in_onset():
    state = {}
    box = lambda x: det("person", (x, 400, x + 20, 480))
    scene_b3 = fl.resolve(SCENE, 0.0)
    assert not fl.trig_b3([box(380)], scene_b3, state) and not fl.trig_b3([box(380)], scene_b3, state)   # first sighting, then standing still
    assert fl.trig_b3([box(385)], scene_b3, state)                                                       # moved by 5 px
    state = {}
    car = lambda x: det("car", (x, 400, x + 80, 560))
    assert not fl.trig_c1([car(360)], scene_b3, state) and fl.trig_c1([car(360), det("truck", (380, 400, 440, 500))], scene_b3, state)   # a second one enters the lane
    assert fl.trig_c1([car(0), car(100)], scene_b3, {})                                                  # two cars of one class in the candidate set


# ---- the Arm contract
class Slow:
    def __init__(self):
        self.gate, self.seen = threading.Event(), []

    def decide(self, frame, t_capture):
        self.seen.append(frame)
        self.gate.wait(2.0)
        return "GO"


def arm_with(backend, name="det", pilot="B2"):
    arm = fl.Arm(name, lambda p, built: backend)
    arm.reset({"pilot": pilot, "actions": ["GO", "SLOW", "BRAKE"]}, 1, "stop")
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
    assert out[1]["skipped"] == 2 and out[1]["t_capture"] == pytest.approx(0.3) and out[1]["action"] == "GO" and out[1]["t_output"] >= out[1]["t_input"]


def test_other_cameras_are_ignored_and_a1_listens_to_the_pole():
    backend = Slow(); backend.gate.set(); arm = arm_with(backend)
    arm.on_frame("pole", 0.0, "p"); arm.on_frame("front", 0.1, "f")
    assert [d["t_capture"] for d in wait_for(arm, 1)] == [0.1] and arm.skipped == 0
    arm.close()
    a1 = arm_with(backend, pilot="A1")
    a1.on_frame("front", 0.2, "f"); a1.on_frame("pole", 0.3, "p")
    assert [d["t_capture"] for d in wait_for(a1, 1)] == [0.3]
    a1.close()


def test_det_arm_end_to_end_with_a_fake_detector_and_a_scene_that_follows_the_ego():
    arm = fl.make_arm("det", detector=lambda frame: [PERSON_IN_LANE])
    moving = dict(SCENE, lane=lambda t: LANE if t < 2.0 else [(0, 0), (10, 0), (10, 10)])        # the lane moves away from the person at t=2
    arm.reset({"pilot": "B1", "actions": ["GO", "SLOW", "BRAKE"], "scene": moving}, 1, "step_out")
    arm.on_frame("front", 1.5, "frame"); first = wait_for(arm, 1)
    arm.on_frame("front", 2.5, "frame"); second = wait_for(arm, 1); arm.close()
    assert (first[0]["action"], second[0]["action"]) == ("BRAKE", "GO") and first[0]["t_capture"] == 1.5


def test_human_arms_expose_prompts_triggers_and_notes():
    arm = fl.make_arm("det_human30", detector=lambda f: [det("person", (50, 300, 80, 400))])
    arm.reset({"pilot": "B1", "actions": ["GO", "SLOW", "BRAKE"], "scene": SCENE, "oracle": lambda t: "BRAKE"}, 1, "step_out")
    arm.on_frame("front", 3.0, "f"); out = wait_for(arm, 1); arm.close()
    assert arm.backend.t_human == 30.0 and arm.triggers == [3.0] and out[0]["note"] == "human wait" and out[0]["action"] == "BRAKE"
    vlm_arm = fl.make_arm("fm4b", vlm={"fm4b": (FakeLlm(["A"]), Tok(), Sampling, str)})
    vlm_arm.reset({"pilot": "A2", "actions": ["CLEAR", "WARN"]}, 1, "wait")
    assert vlm_arm.prompts["warn"]["sha256"] and vlm_arm.name == "fm4b"
    vlm_arm.close()


def test_simlingo_gets_the_instruction_text():
    texts = []
    arm = fl.make_arm("simlingo", simlingo=lambda frame, text: texts.append(text) or "KEEP_LANE|HOLD")
    arm.reset({"pilot": "C1", "actions": [], "instruction": "follow the white van"}, 1, "white")
    arm.on_frame("front", 0.0, "f"); out = wait_for(arm, 1)
    arm.reset({"pilot": "C2", "actions": []}, 1, "taper")
    arm.on_frame("front", 0.0, "f"); wait_for(arm, 1); arm.close()
    assert out[0]["action"] == "KEEP_LANE|HOLD" and texts == ["Follow the white van.", "Continue along the road."]


def test_pilot_must_be_given_when_the_enum_is_shared_and_unknown_arms_are_refused():
    with pytest.raises(ValueError):
        fl.pilot_of({"actions": ["GO", "SLOW", "BRAKE"]})
    assert fl.pilot_of({"actions": ["GO", "SLOW", "BRAKE"], "pilot": "B3"}) == "B3" and fl.pilot_of({"actions": ["CLEAR", "WARN"]}) == "A2"
    with pytest.raises(ValueError):
        fl.make_arm("nope").reset({"pilot": "B2", "actions": []}, 1, "x")


def test_a_failing_backend_is_reported_by_poll_instead_of_killing_the_worker_silently():
    class Broken:
        def decide(self, frame, t_capture):
            raise ValueError("boom")
    arm = arm_with(Broken())
    arm.on_frame("front", 0.0, "f"); time.sleep(0.2)
    with pytest.raises(RuntimeError, match="frame 0: ValueError"):
        arm.poll(0.0)
    arm.close()


def test_a_pure_red_bgr_frame_reaches_the_model_as_red():
    import numpy as np
    backend, llm = vlm("B2", ["A"])
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[..., 2] = 255                                     # OpenCV order: the third channel is red
    backend.decide(bgr, 0.0)
    image = llm.calls[0][0][0]["multi_modal_data"]["image"]
    assert image[..., 0].min() == 255 and image[..., 1].max() == 0 and image[..., 2].max() == 0   # RGB: red first


def test_the_vlm_prompt_is_rendered_with_thinking_off():
    seen = {}

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            seen.update(kwargs, messages=messages)
            return "rendered"

    assert fl.render_prompt(Processor(), "What now?") == "rendered"
    assert seen["enable_thinking"] is False and seen["add_generation_prompt"] is True and seen["tokenize"] is False
    assert seen["messages"][0]["content"] == [{"type": "image"}, {"type": "text", "text": "What now?"}]


def test_a_foot_on_the_lane_line_brakes_on_the_full_lane_but_not_on_the_corridor():
    full, corridor = [(300, 600), (500, 600), (450, 300), (350, 300)], [(320, 600), (480, 600), (440, 300), (360, 300)]
    officer = det("person", (317, 440, 343, 466))                    # foot (330, 466): inside the lane edge (x 322) and outside the corridor edge (x 338)
    assert fl.rule_b3([officer], dict(SCENE, lane=full)) == "BRAKE" and fl.rule_b3([officer], dict(SCENE, lane=corridor)) == "GO"
