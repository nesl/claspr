"""C1's five lane classes, the tracker lock in DET (no instruction input), the colour classifier and the DET+ATTR 3-part stack."""
import hashlib
import inspect

import numpy as np
import pytest

from runners import fm_loop as fl

LANE = [(300, 720), (340, 400), (460, 400), (500, 720)]          # the ego lane: wide at the bottom, narrow at the horizon


def det(cls, box, conf=0.9):
    return {"cls": cls, "conf": conf, "box": box}


def scene(**kw):
    return fl.resolve(dict({"lane": LANE, "width": 800, "target_gap_m": 25.0, "gap_m": lambda box, t: 25.0}, **kw), 0.0)


NEAR = det("car", (370, 560, 430, 650))          # foot (400, 650): in the lane, the nearest
FAR = det("car", (385, 430, 415, 470))           # foot (400, 470): in the lane, further ahead
LEFT = det("car", (100, 500, 200, 600))          # foot x 150: left of the lane
RIGHT = det("car", (600, 500, 700, 600))


def test_enum_and_prompt_v2_have_five_lane_classes_and_a_version():
    assert fl.ENUMS["C1"]["region"] == ["LEFT", "AHEAD_1", "AHEAD_2", "RIGHT", "NONE"]
    text, labels = fl.prompt_texts("C1", "follow the white van")["region"]
    assert labels == ["LEFT", "AHEAD_1", "AHEAD_2", "RIGHT", "NONE"] and "thirds" not in text and "third" not in text
    for line in ("A) The lane to our left.", "B) Our lane, the vehicle directly ahead of us.", "C) Our lane, further ahead, behind another vehicle.",
                 "D) The lane to our right.", "E) Not visible.", "Answer with one letter only."):
        assert line in text
    assert "v2-lanes5" in fl.PROMPT_VERSION["C1.region"]


def test_lane_classes():
    s = scene()
    cars = [NEAR, FAR, LEFT, RIGHT]
    assert [fl.lane_class(d["box"], s, cars) for d in cars] == ["AHEAD_1", "AHEAD_2", "LEFT", "RIGHT"]
    assert fl.lane_class(FAR["box"], s, [FAR]) == "AHEAD_1"           # alone in the lane it is the vehicle directly ahead


def test_det_locks_the_nearest_same_lane_vehicle_and_keeps_it_when_it_leaves_the_lane():
    state = {}
    s = lambda: dict(scene(), _state=state)
    assert fl.rule_c1([NEAR, FAR], s())[0] == "AHEAD_1" and state["lock"] == NEAR["box"]
    # the locked car drifts right out of the lane (IoU with last tick stays high) while the far car is now the nearest in lane
    near_overlap = det("car", (470, 560, 550, 650))                  # foot x 510 is outside the lane (right edge 491 at y 650)
    state["lock"] = (440, 560, 500, 650)
    assert fl.rule_c1([near_overlap, FAR], s())[0] == "RIGHT"        # still tracking the locked car, now right of the lane
    assert state["lock"] == near_overlap["box"]
    state["lock"] = None
    assert fl.rule_c1([near_overlap, FAR], s())[0] == "AHEAD_1"      # no lock: the nearest in lane is FAR (near_overlap is outside)
    assert fl.rule_c1([], s()) == ("NONE", "HOLD") and state["lock"] is None
    # the stateless form (no scene state) is the plain nearest in lane
    assert fl.rule_c1([FAR, NEAR], scene()) == ("AHEAD_1", "HOLD")


def test_the_det_arm_gets_no_instruction_input():
    seen = []
    built = {"pilot": "C1", "actions": [], "scene": {"lane": LANE, "width": 800, "target_gap_m": 25.0, "gap_m": lambda b, t: 25.0},
             "instruction": "follow the white van", "oracle": lambda t: ("AHEAD_1", "HOLD")}

    def detector(frame):
        seen.append(frame)
        return [NEAR, FAR]
    outs = {}
    for instruction in ("follow the white van", "follow the grey van on the left", None):
        arm = fl.make_arm("det", detector=detector)
        arm.reset(dict(built, instruction=instruction), 1, "x")
        arm.on_frame("front", 0.0, "frame")
        out = []
        import time
        end = time.monotonic() + 3
        while not out and time.monotonic() < end:
            out = arm.poll(0.0)
            time.sleep(0.01)
        arm.close()
        outs[instruction] = out[0]["action"]
    assert len(set(outs.values())) == 1                              # the action does not depend on the instruction
    backend = fl.DetBackend(detector, "C1", built["scene"])
    assert "instruction" not in vars(backend) and "instruction" not in inspect.getsource(fl.DetBackend)
    assert "instruction" not in built["scene"] and "correct_van" not in built["scene"]
    body = inspect.getsource(fl.rule_c1).split('"""')[2]
    assert "instruction" not in body                                                   # the rule body never reads one


def frame_with(boxes_colours, shape=(720, 800, 3)):
    f = np.full(shape, 90, dtype=np.uint8)
    for (x0, y0, x1, y1), c in boxes_colours:
        f[y0:y1, x0:x1] = {"white": (235, 235, 235), "grey": (110, 110, 110), "red": (30, 30, 220), "black": (5, 5, 5)}[c]
    return f


def test_colour_of_classifies_white_grey_and_other():
    f = frame_with([((370, 560, 430, 650), "white"), ((100, 500, 200, 600), "grey"), ((600, 500, 700, 600), "red"), ((385, 430, 415, 470), "black")])
    assert fl.colour_of(f, (370, 560, 430, 650)) == "white" and fl.colour_of(f, (100, 500, 200, 600)) == "grey"
    assert fl.colour_of(f, (600, 500, 700, 600)) == "other" and fl.colour_of(f, (385, 430, 415, 470)) == "other"
    assert fl.colour_of(f, (10, 10, 10, 10)) == "other"                      # an empty crop


def attr_action(instruction, dets, frame):
    backend = fl.DetAttrBackend(lambda fr: dets, scene_dict(), instruction)
    return backend.decide(frame, 0.0), backend


def scene_dict():
    return {"lane": LANE, "width": 800, "target_gap_m": 25.0, "gap_m": lambda b, t: 25.0}


def test_det_attr_follows_white_or_the_leftmost_grey_and_is_labelled_a_3_part_stack():
    # grey in front (near, in lane), white behind it in lane, another grey on the left
    near_grey, far_white, left_grey = NEAR, FAR, LEFT
    f = frame_with([(near_grey["box"], "grey"), (far_white["box"], "white"), (left_grey["box"], "grey")])
    dets = [near_grey, far_white, left_grey]
    act, backend = attr_action("follow the white van", dets, f)
    assert act.split("|")[0] == "AHEAD_2" and "3 parts" in backend.stack and "HSV" in backend.stack          # the white van is the second in lane
    act, _ = attr_action("follow the grey van on the left", dets, f)
    assert act.split("|")[0] == "LEFT"                                                 # the leftmost grey
    act, _ = attr_action("follow the white van", [near_grey, left_grey], frame_with([(near_grey["box"], "grey"), (left_grey["box"], "grey")]))
    assert act.split("|")[0] == "NONE"                                                 # no white vehicle visible
    act, _ = attr_action("follow the grey van", dets, f)                               # no side: the nearest grey
    assert act.split("|")[0] == "AHEAD_1"


def test_det_attr_only_for_c1_and_make_arm_wires_it():
    arm = fl.make_arm("det_attr", detector=lambda fr: [NEAR])
    arm.reset({"pilot": "C1", "actions": [], "scene": scene_dict(), "instruction": "follow the white van"}, 1, "white")
    assert arm.backend.stack.startswith("detector") and arm.backend.instruction == "follow the white van"
    arm.close()
    arm = fl.make_arm("det_attr", detector=lambda fr: [])
    with pytest.raises(ValueError):
        arm.reset({"pilot": "B1", "actions": [], "scene": scene_dict()}, 1, "x")
        arm.on_frame("front", 0.0, "f")
        arm.poll(0.0)
    arm.close()


def test_the_prompt_version_is_in_the_manifest_entry():
    class Llm:
        def generate(self, *a, **k):
            return []
    prompts = fl.prompt_texts("C1", "follow the white van")
    assert prompts["region"][0].startswith("Instruction: Follow the white van. Where is the vehicle you must follow?")


def test_the_region_class_uses_the_full_lane_but_the_leader_the_corridor():
    edge = det("car", (300, 560, 340, 650))          # foot (320, 650): inside the lane (left edge 309), outside the corridor (left edge 337)
    s = scene(lane=[(330, 720), (470, 720), (440, 400), (360, 400)], lane_full=LANE)
    assert fl.lane_class(edge["box"], s, [edge]) == "AHEAD_1" and fl.rule_c1([edge], s)[0] == "NONE"
