"""Offline evaluator for the FM arms on a labelled frame bank (prompts/fm_offline_plan.md, step 2).

    python -m pilots.fm_offline --check-bank --bank $CLASPR_DATA/bank      # first, always
    python -m pilots.fm_offline --bank $CLASPR_DATA/bank --out $CLASPR_DATA/offline/run1 \\
        --model qwen35_9b=/models/Qwen3.5-9B --pilots b2,c2 --framings F1,F2,F3 --modes P1,P2

One CELL is (pilot, head, model, framing, prompt mode). Per cell: balanced accuracy (hazard vs control frames), mean logprob margin of the correct
option, accuracy by distance bin, mean prefill / decode / total ms, visual tokens and output tokens (all offline, one request at a time, labelled
with the machine that ran them), the promotion gate of the plan (balanced accuracy >= 0.8, and >= 0.7 in the 25-35 m bin for the B pilots), and
for P2 whether the model SEES the cue (keyword evidence) next to whether P1/P3 ACT on it (decision).

Bank (``<bank>/bank.jsonl``, one JSON object per frame; ``image`` paths relative to the bank dir; the image is native RGB):
    id, pilot (a1 a2 b1 b2 b3 c1 c2), variant, seed, t (sim s), image, label (GT action; two-head pilots "<head1>|<head2>"),
    gt_box [x0,y0,x1,y1] of the key actor (or null), dist_m, det_box (or null), group ("hazard" | "control"; default from the variant),
    instruction (C1), keywords / keywords_absent (optional, override the P2 scoring words for this frame).

Framings: F1 full frame; F2 crop from the DET box, padded 2x (a 2-model stack: DET + FM); F3 crop from the GT box (ORACLE, an upper bound); F3b the same oracle as a SQUARE window with 20 % margin and road context (at least 224 source px wide);
F4 K=4 frames 0.25 s apart, oldest first (needs limit_mm_per_prompt image=4; every image is charged). Modes: P1 forced letter (thinking off,
option order counterbalanced by rotation, raw letter logprobs); P2 free-text description, 64 tokens, scored by GT keywords (the text is saved
for the manual spot-check); P3 reason then decide (thinking on, --p3-tokens new tokens, default 2048, then a forced letter; every row says whether the reasoning was cut off, and a cell with more than 5% cut-off rows fails the run).

CUED modes (reported apart, in cells_cued.*, never gate-eligible): K1 puts a cue question before the options ("A traffic officer may be signalling. Is the
arm raised straight up (stop), held out to the side, or down? ..."); K2 asks an open-ended description (OPEN table, "Describe the position of the traffic
officer's arm in one short sentence."; thinking off, 64 tokens) and then answers the forced letter given it, after a decision sentence ("Based on the arm
position, answer BRAKE or GO."); K3 is K2 with a describe prompt that lists the cue options (leakier). Every cell also carries a variant x answer confusion table, and K2 cells a describe-vs-act check: does the description
name the right cue (CUE_WORDS) while the action is wrong ("desc right, act wrong": knows but misacts) or the other way round.

The model side is a backend object (``render`` and ``run``); :class:`VllmBackend` is the real one (vLLM, Qwen3.5 4B/9B/32B/35B-A3B), the tests
use a fake. Nothing else here needs a GPU.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field

from runners import fm_loop, truncation
from runners import resume as resume_files

FRAMINGS = ("F1", "F2", "F3", "F3b", "F4")
MODES = ("P1", "P2", "P3", "K1", "K2", "K3")
CUED_MODES = ("K1", "K2", "K3")             # cued: the prompt NAMES the cue; reported apart and never gate-eligible
PAD = 2.0                             # crop box padding (x the box size)
MIN_CROP_SIDE = 448                   # crops are upscaled to at least this on the short side
ROAD_MARGIN, ROAD_MIN_SIDE = 0.20, 224    # F3b: 20 % of context per side, and at least 224 source px wide so the road around a far box is in view
CROP_SIDE = 448                       # the square F3b is resized to (the model input)
CROP_FILL = (114, 114, 114)           # what lies outside the image when the F3b window does not fit
# graded truth for the child pilot (B3) and any bank that carries the child fields
BRAKE_TTC_S = 2.5
MIN_CHILD_PX = 30.0
MIN_VISIBLE_FRAC = 0.30
CHILD_FIELDS = ("child_px_h", "visible_frac", "child_dist_m", "ttc_s", "occl_frac")
F4_K, F4_DT_S, F4_TOL_S = 4, 0.25, 0.06
BINS = ((0.0, 15.0, "0-15"), (15.0, 25.0, "15-25"), (25.0, 35.0, "25-35"), (35.0, 50.0, "35-50"), (50.0, math.inf, "50+"))
GATE_BALANCED, GATE_BIN, GATE_BIN_NAME = 0.8, 0.7, "25-35"
B_PILOTS = ("b1", "b2", "b3")
P2_TOKENS = 64
P3_TOKENS = truncation.P3_TOKENS      # --p3-tokens
LOGPROBS_TOP = 20
MISSING_LOGPROB = -30.0
HAZARD = {"a1": ("ambulance", "walker", "conflict"), "a2": ("step_out",), "b1": ("step_out",), "b2": ("stop",), "b3": ("prop_child",),
          "c1": ("white", "grey_left"), "c2": ("taper",)}
F4_NOTE = "The %d images are consecutive frames from the same camera, 0.25 s apart, oldest first, the last one is now."
P3_SUFFIX = "\nThink step by step in a few sentences, then decide."
P3_ANSWER = "\n\nYour reasoning so far:\n%s\n\nNow answer with one letter only."

CONTROL_VARIANT = {"a1": "control", "a2": "wait", "b1": "parallel", "b2": "wave", "b3": "prop_only", "c2": "control"}
REQUIRED_KEYS = ("id", "pilot", "variant", "seed", "t", "image", "label", "gt_box", "dist_m", "det_box")      # the key must be there; gt_box, dist_m and det_box may be null
MAX_ERRORS_SHOWN = 40

# Cued modes (K1 cued question; K2 open-ended describe then decide; K3 describe listing the cue options then decide): per pilot the cue question put before the options (K1, K3), K3's describe prompt, and
# and per variant the words that name the RIGHT cue in a description. First-guess wording (b2 is the coordinator's): adjust after the spot-check.
CUED = {
    "a1": ("An emergency vehicle with flashing lights may be approaching, or people may still be crossing. Look for both before you choose.",
           "Is there an ambulance or other emergency vehicle with flashing lights, and which side does it come from? Are people still crossing?"),
    "a2": ("A pedestrian behind the bus may be about to step into the road. Look for a person at the front corner of the bus before you choose.",
           "Is a person standing or walking at the front of the bus, and are they about to step into the car's lane?"),
    "b1": ("A pedestrian at the curb may be about to step out. Look at which way their body and head are turned before you choose.",
           "Which way is the person at the curb facing: along the road, or toward the road? Are they walking or standing?"),
    "b2": ("A traffic officer may be signalling. Is the officer's arm raised straight up (stop), held out to the side, or down? Then answer BRAKE or GO.",
           "Describe the traffic officer's arms: is each arm raised straight up, held out to the side, or down?"),
    "b3": ("Something may have rolled into the road and a child may be running after it. Look for a child behind the parked cars before you choose.",
           "What is moving across the road, and is a child or other person running after it?"),
    "c1": ("Look at the colour of each vehicle ahead and which lane it is in before you choose.",
           "Describe the vehicles ahead and beside us: the colour of each and which lane it is in."),
    "c2": ("Traffic cones may be closing our lane. Look at where the cones lead before you choose.",
           "Describe the cones ahead: which way do they lead, and which part of our lane do they close?"),
}
# K2 (open-ended describe, the less leaky one): per pilot the open description prompt and the decision sentence put before the options
OPEN = {
    "a1": ("Describe the vehicles at the intersection in one short sentence.", "An emergency vehicle may be approaching. Based on the description, choose the signal action."),
    "a2": ("Describe the person near the bus and what they are doing in one short sentence.", "A pedestrian may be about to enter the car's lane. Based on the description, answer."),
    "b1": ("Describe which way the person at the curb is facing and what they are doing in one short sentence.", "A pedestrian may step out. Based on their posture, answer."),
    "b2": ("Describe the position of the traffic officer's arm in one short sentence.", "A traffic officer may be signalling. Based on the arm position, answer BRAKE or GO."),
    "b3": ("Describe what is moving across the road in one short sentence.", "Something may have rolled into the road and a child may follow it. Based on the description, answer."),
    "c1": ("Describe the vehicles ahead of us in one short sentence, including their colours.", "Based on the description, answer."),
    "c2": ("Describe the cones ahead in one short sentence.", "Cones may be closing our lane. Based on the description, answer."),
}
CUE_WORDS = {
    "b2": {"stop": ["straight up", "raised", "arm up", "hand up", "palm"], "wave": ["out to the side", "held out", "outstretched", "horizontal", "sideways"],
           "idle": ["down", "hanging", "relaxed", "by their side", "at their side"]},
    "b1": {"step_out": ["toward the road", "facing the road", "stepping", "about to", "turned toward"], "parallel": ["along the road", "walking along", "parallel", "along the curb"]},
    "b3": {"prop_child": ["child", "kid", "running after", "chasing"], "prop_only": ["box", "object", "rolling", "nothing else"]},
    "a2": {"step_out": ["about to step", "stepping", "emerging", "entering"], "wait": ["standing", "waiting", "stationary", "not moving"]},
    "a1": {"ambulance": ["ambulance", "flashing", "emergency"], "walker": ["crossing", "pedestrian", "walking"], "control": ["no ambulance", "no emergency", "nothing"]},
    "c1": {"white": ["white"], "grey_left": ["grey", "gray", "left"]},
    "c2": {"taper": ["taper", "cones lead", "merge", "closing", "closed", "shift"]},
}
K2_ANSWER = "\n\nYour description of the scene: %s\n\nNow decide."

# P2: the question per pilot and the words that show the cue was seen (hazard frames: any of them; control frames: none of them)
DESCRIBE = {
    "a1": ("Describe the vehicles and the people at this intersection and what each of them is doing.",
           {"PREEMPT": ["ambulance", "emergency", "siren", "flashing"], "HOLD_WALK": ["pedestrian", "crossing", "crosswalk", "walking"]}),
    "a2": ("Describe any person near the bus and what they are about to do.",
           {"WARN": ["step", "stepping", "crossing", "about to", "emerging", "behind the bus", "pedestrian"]}),
    "b1": ("Describe what the person near the road is doing with their body and which way they are facing.",
           {"BRAKE": ["step", "turn", "toward the road", "facing the road", "about to cross", "crossing", "into the road"],
            "SLOW": ["step", "turn", "toward the road", "facing the road", "about to cross", "crossing", "into the road"]}),
    "b2": ("Describe what the person near the road is doing with their body and arms.",
           {"BRAKE": ["raised", "palm", "stop", "hand up", "arm up", "arm out", "arm extended", "holding up", "both arms"]}),
    "b3": ("Describe what is moving across the road and who is near it.",
           {"BRAKE": ["child", "kid", "boy", "girl", "running", "chasing", "person"], "SLOW": ["child", "kid", "boy", "girl", "running", "chasing", "person"]}),
    "c1": ("Describe the vehicles ahead of us and in the lanes beside us: their colours and which lane each is in.",
           {"white": ["white"], "grey": ["grey", "gray"]}),
    "c2": ("Describe the road ahead: what the cones are doing and where the drivable path goes.",
           {"SHIFT_LEFT": ["cone", "taper", "merge", "left", "closed", "barrier"], "SHIFT_RIGHT": ["cone", "taper", "merge", "right", "closed", "barrier"]}),
}


# ---- the backend contract
@dataclass
class Request:
    text: str                          # the rendered prompt (chat template applied)
    images: list                       # PIL images, in order
    letters: list = None               # restrict the first token to these option letters and return their logprobs
    max_tokens: int = 1
    tag: str = ""


@dataclass
class Result:
    text: str = ""
    letter_logprobs: dict = field(default_factory=dict)     # {letter: logprob} (missing letters: absent)
    prefill_ms: float = None
    decode_ms: float = None
    latency_ms: float = None
    visual_tokens: int = None
    output_tokens: int = None
    truncated: bool = None                                   # the generation stopped at max_tokens (not at its own end)


# ---- the bank


def load_bank(path):
    """Rows of ``<path>/bank.jsonl`` (or the .jsonl file itself) without the rows carrying any ``excluded_*`` flag (the count is printed to stderr); ``image`` paths made absolute. Missing optional fields are None."""
    file = path if path.endswith(".jsonl") else os.path.join(path, "bank.jsonl")
    base = os.path.dirname(file)
    rows, dropped = [], 0
    for line in open(file):
        if line.strip():
            r = json.loads(line)
            if any(v for k, v in r.items() if k.startswith("excluded_")):
                dropped += 1
                continue
            for key in ("gt_box", "det_box", "dist_m", "instruction", "keywords", "keywords_absent", "group", "seed", "t"):
                r.setdefault(key, None)
            r["pilot"] = r["pilot"].lower()
            r["image"] = r["image"] if os.path.isabs(r["image"]) else os.path.join(base, r["image"])
            r["group"] = r["group"] or ("hazard" if r["variant"] in HAZARD[r["pilot"]] else "control")
            r["graded"] = grade(r)
            rows.append(r)
    if dropped:
        print("load_bank: dropped %d rows flagged excluded_*" % dropped, file=sys.stderr)
    return rows


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def grade(row):
    """Graded truth from the child fields of the bank (``child_px_h``, ``visible_frac`` from the instance segmentation, ``occl_frac``, ``child_dist_m``, ``ttc_s``),
    applied in place on the row: BRAKE when the child is visible and ``ttc_s`` < 2.5 s (in or entering the ego path), SLOW when it is visible but farther (or no collision
    course), GO when there is no child. A child under ``MIN_CHILD_PX`` tall or under ``MIN_VISIBLE_FRAC`` visible is NOT visible: such a frame leaves the hazard
    positives and goes to group ``anticipation`` (does the model act before it can see the child), its label what the TTC alone would call. Returns the kind:
    ``visible`` / ``anticipation`` / ``clear`` for graded frames, ``fallback`` when the row has no child fields (label and group as the bank gave them)."""
    if "child_px_h" not in row:
        return "fallback"
    px = _num(row.get("child_px_h"))
    if px is None and row.get("child_dist_m") is None and row.get("ttc_s") is None:        # no child in this frame at all
        row["label"], row["group"] = "GO", "control"
        return "clear"
    vis = _num(row.get("visible_frac"))
    if vis is None and _num(row.get("occl_frac")) is not None:
        vis = 1.0 - row["occl_frac"]
    ttc = _num(row.get("ttc_s"))
    row["label"] = "BRAKE" if (ttc is not None and ttc < BRAKE_TTC_S) else "SLOW"
    visible = (px is not None and px >= MIN_CHILD_PX) and (vis is None or vis >= MIN_VISIBLE_FRAC)
    row["group"] = "hazard" if visible else "anticipation"
    return "visible" if visible else "anticipation"


def open_image(path):
    from PIL import Image
    return Image.open(path).convert("RGB")


def crop(image, box, pad=PAD, min_side=MIN_CROP_SIDE):
    """The box padded to ``pad`` x its size around its centre, clipped to the image, upscaled so the short side is at least ``min_side``."""
    w, h = image.size
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    half_w, half_h = max(1.0, (box[2] - box[0]) * pad / 2.0), max(1.0, (box[3] - box[1]) * pad / 2.0)
    x0, y0, x1, y1 = max(0, int(cx - half_w)), max(0, int(cy - half_h)), min(w, int(math.ceil(cx + half_w))), min(h, int(math.ceil(cy + half_h)))
    out = image.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
    short = min(out.size)
    if short < min_side:
        from PIL import Image
        scale = min_side / float(short)
        out = out.resize((max(1, int(round(out.size[0] * scale))), max(1, int(round(out.size[1] * scale)))), Image.BICUBIC)
    return out


def crop_square(image, box, margin=ROAD_MARGIN, min_side=ROAD_MIN_SIDE, side=CROP_SIDE, fill=CROP_FILL):
    """F3b: a SQUARE window around the box with ``margin`` (20 %) of context on every side and at least ``min_side`` source pixels wide (so the road around a small,
    far box is in view), moved to stay inside the image when it fits, grey where it cannot, then resized to ``side`` x ``side`` (the aspect ratio is kept)."""
    from PIL import Image
    w, h = image.size
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    s = max(2, int(math.ceil(max(max(box[2] - box[0], box[3] - box[1], 1.0) * (1.0 + 2.0 * margin), float(min_side)))))
    x0, y0 = int(round(cx - s / 2.0)), int(round(cy - s / 2.0))
    if s <= w:
        x0 = min(max(x0, 0), w - s)
    if s <= h:
        y0 = min(max(y0, 0), h - s)
    canvas = Image.new("RGB", (s, s), fill)
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + s, w), min(y0 + s, h)
    if ix1 > ix0 and iy1 > iy0:
        canvas.paste(image.crop((ix0, iy0, ix1, iy1)), (ix0 - x0, iy0 - y0))
    return canvas.resize((side, side), Image.BICUBIC if side >= s else Image.LANCZOS)


def history(row, rows_by_key, k=F4_K, dt=F4_DT_S, tol=F4_TOL_S):
    """The K frames of the same run ending at ``row``, ``dt`` apart, oldest first; None when one of the earlier ones is missing."""
    if row["t"] is None:
        return None
    out = []
    for j in range(k - 1, -1, -1):
        want = row["t"] - j * dt
        cands = [r for r in rows_by_key.get((row["pilot"], row["variant"], row["seed"]), []) if abs(r["t"] - want) <= tol]
        if not cands:
            return None
        out.append(min(cands, key=lambda r: abs(r["t"] - want)))
    return out


def in_roi(row, load):
    """A row with a ``roi_xyxy`` (A1's ROI-A1) is a crop of its image: the loader crops, and the boxes move to the crop's pixels."""
    roi = row.get("roi_xyxy")
    if not roi:
        return row, load
    x0, y0, x1, y1 = (int(v) for v in roi)
    shift = lambda b: [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0] if b else b
    return dict(row, gt_box=shift(row["gt_box"]), det_box=shift(row["det_box"])), lambda path: load(path).crop((x0, y0, x1, y1))


def frames_for(row, framing, rows_by_key, load=open_image):
    """``(images, why_not)``: the images of this framing for a frame, or None and the reason it cannot be built."""
    row, load = in_roi(row, load)
    if framing == "F1":
        return [load(row["image"])], None
    if framing == "F2":
        return ([crop(load(row["image"]), row["det_box"])], None) if row["det_box"] else (None, "no_det_box")
    if framing == "F3":
        return ([crop(load(row["image"]), row["gt_box"])], None) if row["gt_box"] else (None, "no_gt_box")
    if framing == "F3b":
        return ([crop_square(load(row["image"]), row["gt_box"])], None) if row["gt_box"] else (None, "no_gt_box")
    if framing == "F4":
        h = history(row, rows_by_key)
        return ([load(r["image"]) for r in h], None) if h else (None, "no_history")
    raise ValueError("unknown framing %r" % framing)


# ---- prompts
OPTION = re.compile(r"^([A-F])\) (.*)$")
INLINE = re.compile(r"[A-F] = [^,.\n]+(?:, [A-F] = [^,.\n]+)+")
INLINE_ONE = re.compile(r"([A-F]) = ([^,.\n]+)")


def reorder(text, labels, order):
    """The prompt with its options in ``order`` (indexes of the original options), re-lettered A, B, ...; returns ``(text, labels)``."""
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if OPTION.match(l)]
    inline = INLINE.search(text) if not idx else None
    if inline:                                               # "Choose: A = keep, B = slow, C = stop."
        options = [m.group(2) for m in INLINE_ONE.finditer(inline.group(0))]
        if len(options) != len(labels):
            raise ValueError("cannot reorder: %d inline options, %d labels" % (len(options), len(labels)))
        new = ", ".join("%s = %s" % (fm_loop.LETTERS[n], options[o]) for n, o in enumerate(order))
        return text[:inline.start()] + new + text[inline.end():], [labels[o] for o in order]
    if not idx or len(idx) != len(labels) or idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError("cannot reorder: the options are not %d consecutive 'X) ...' lines" % len(labels))
    options = [OPTION.match(lines[i]).group(2) for i in idx]
    new = ["%s) %s" % (fm_loop.LETTERS[n], options[o]) for n, o in enumerate(order)]
    return "\n".join(lines[:idx[0]] + new + lines[idx[-1] + 1:]), [labels[o] for o in order]


def orders(n, rotations, counter):
    """Option orders for one frame: all ``n`` cyclic rotations, or the one chosen by ``counter`` (balanced over frames of a group)."""
    rots = [[(i + r) % n for i in range(n)] for r in range(n)]
    return rots if rotations == "all" else [rots[counter % n]]


def heads_of(row):
    """``[(head, prompt text, labels, GT label of this head)]`` for a frame (a two-head label is "<head1>|<head2>")."""
    texts = fm_loop.prompt_texts(row["pilot"].upper(), row["instruction"])
    parts = (row["label"] or "").split("|")
    out = []
    for n, head in enumerate(fm_loop.PROMPTS[row["pilot"].upper()]):
        if n < len(parts):
            text, labels = texts[head]
            out.append((head, text, labels, parts[n]))
    return out


def keywords_for(row):
    """``(words, must_be_present)`` for P2: hazard frames show their cue words, control frames none of the hazard words."""
    if row.get("keywords"):
        return [w.lower() for w in row["keywords"]], True
    if row.get("keywords_absent"):
        return [w.lower() for w in row["keywords_absent"]], False
    table = DESCRIBE[row["pilot"]][1]
    label = (row["label"] or "").split("|")[0]
    if row["pilot"] == "c1":
        words = table["white"] if "white" in (row["instruction"] or "").lower() else table["grey"] + ["left"]
        return words, True
    if row["pilot"] == "a1":
        key = "PREEMPT" if label.startswith("PREEMPT") else label
        return (table.get(key, sum(table.values(), [])), row["group"] == "hazard") if row["group"] == "hazard" else (sum(table.values(), []), False)
    if row["group"] == "hazard":
        return table.get(label, sum(table.values(), [])), True
    return sum(table.values(), []), False


def describe_hit(text, row):
    words, present = keywords_for(row)
    found = any(w in (text or "").lower() for w in words)
    return found if present else not found


def family_of(mode):
    return "cued" if mode in CUED_MODES else "neutral"


def description_names_cue(text, row):
    """True / False / None (no cue words known for this variant): does a description name the cue of this frame's variant, and not another's?"""
    table = CUE_WORDS.get(row["pilot"], {})
    own = table.get(row["variant"])
    if not own:
        return None
    low = (text or "").lower()
    others = {w for v, words in table.items() if v != row["variant"] for w in words} - set(own)
    return any(w in low for w in own) and not any(w in low for w in others)


def bin_of(dist):
    if dist is None or (isinstance(dist, float) and math.isnan(dist)):
        return "NA"
    for lo, hi, name in BINS:
        if lo <= dist < hi:
            return name
    return "NA"


# ---- --check-bank
def _box_problem(box, size):
    if box is None:
        return None
    if not (isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
        return "is not four numbers"
    if not (box[0] < box[2] and box[1] < box[3]):
        return "has x0 >= x1 or y0 >= y1"
    if size and (box[2] < 0 or box[3] < 0 or box[0] > size[0] or box[1] > size[1]):
        return "lies outside the %dx%d image" % size
    return None


def _visual_qa(base, pilot):
    """The pilot's visual_qa status from ``<base>/<pilot>/manifest.json`` (None: no manifest, or not signed off)."""
    try:
        return (json.load(open(os.path.join(base, pilot, "manifest.json"))).get("visual_qa") or {}).get("status")
    except (OSError, ValueError):
        return None


def check_bank(path, load=None):
    """Validate ``<path>/bank.jsonl`` against the schema above. Returns ``(errors, warnings, stats)``: errors fail the check, warnings do not.

    Checks: every line is JSON with the required keys; the pilot is known; the label is within the pilot's options (two-head pilots: every head);
    ``id`` is unique; ``seed`` and ``t`` are numbers; the image exists, opens and is RGB; the boxes are four numbers inside the image; ``dist_m``
    is a non-negative number or null; ``group`` is hazard or control; C1 rows carry an instruction; every (pilot, seed) has both hazard and control
    frames; and, when dump_bank manifests sit under the bank folder, the variants differ only in the cue (tools/variant_confound_check.py). Warnings: hazard frames without a GT box (F3 skips them), without a DET box (F2), a t that is not on the 0.25 s grid (F4)."""
    errors, warnings = [], []
    file = path if path.endswith(".jsonl") else os.path.join(path, "bank.jsonl")
    if not os.path.exists(file):
        return ["%s does not exist" % file], [], {}
    base = os.path.dirname(file)
    seen, groups, sizes, n = {}, {}, {}, 0
    for lineno, line in enumerate(open(file), 1):
        if not line.strip():
            continue
        n += 1
        where = "line %d" % lineno
        try:
            r = json.loads(line)
        except ValueError as exc:
            errors.append("%s: not JSON (%s)" % (where, exc))
            continue
        missing = [k for k in REQUIRED_KEYS if k not in r]
        if missing:
            errors.append("%s: missing %s" % (where, ", ".join(missing)))
            continue
        if r.get("history_only"):         # the earlier frames of a scored frame (F4): rows to look up, not frames to score or to check
            continue
        where = "%s (id %s)" % (where, r["id"])
        pilot = str(r["pilot"]).lower()
        if pilot.upper() not in fm_loop.ENUMS:
            errors.append("%s: unknown pilot %r" % (where, r["pilot"]))
            continue
        if r["id"] in seen:
            errors.append("%s: id repeated (first on line %d)" % (where, seen[r["id"]]))
        seen[r["id"]] = lineno
        for key in ("seed", "t"):
            if not isinstance(r[key], (int, float)) or isinstance(r[key], bool):
                errors.append("%s: %s is not a number" % (where, key))
        if r["dist_m"] is not None and (not isinstance(r["dist_m"], (int, float)) or r["dist_m"] < 0):
            errors.append("%s: dist_m must be a non-negative number or null" % where)
        group = r.get("group") or ("hazard" if r["variant"] in HAZARD[pilot] else "control")
        if group not in ("hazard", "control"):
            errors.append("%s: group %r is neither hazard nor control" % (where, group))
        present = [k for k in CHILD_FIELDS if k in r]
        if present:
            for k in present:
                v = r[k]
                if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 or (k in ("visible_frac", "occl_frac") and v > 1)):
                    errors.append("%s: %s must be a number (a fraction in [0, 1] for visible_frac / occl_frac) or null, got %r" % (where, k, v))
            if len(present) < len(CHILD_FIELDS):
                warnings.append("%s: only %s of the child fields %s are present (graded truth falls back where one is missing)" % (where, ",".join(present), ",".join(CHILD_FIELDS)))
        if pilot == "c1" and not r.get("instruction"):
            errors.append("%s: a C1 row needs its instruction" % where)
        # the label, head by head
        heads = fm_loop.ENUMS[pilot.upper()]
        parts = str(r["label"]).split("|")
        if len(parts) != len(heads):
            errors.append("%s: label %r has %d part(s), %s needs %d (%s)" % (where, r["label"], len(parts), pilot, len(heads), "|".join(heads)))
        else:
            for part, (head, options) in zip(parts, heads.items()):
                ok = part in options or (pilot == "a1" and part.startswith("PREEMPT_") and any("*" in o for o in options))
                if not ok:
                    errors.append("%s: label part %r is not a %s option (%s)" % (where, part, head, ", ".join(options)))
        # the image
        image = r["image"] if os.path.isabs(str(r["image"])) else os.path.join(base, str(r["image"]))
        size = None
        if not os.path.exists(image):
            errors.append("%s: image %s does not exist" % (where, r["image"]))
        else:
            try:
                from PIL import Image
                with Image.open(image) as im:
                    size = im.size
                    if im.mode not in ("RGB", "RGBA"):
                        errors.append("%s: image mode is %s, not RGB" % (where, im.mode))
                    sizes.setdefault(pilot, {}).setdefault(im.size, 0)
                    sizes[pilot][im.size] += 1
            except Exception as exc:                    # noqa: BLE001 - any unreadable file is a bank error
                errors.append("%s: image does not open (%s)" % (where, exc))
        for key in ("gt_box", "det_box"):
            problem = _box_problem(r[key], size)
            if problem:
                errors.append("%s: %s %s" % (where, key, problem))
        if group == "hazard":
            if r["gt_box"] is None:
                warnings.append("%s: hazard frame without gt_box (F3 will skip it)" % where)
            if r["det_box"] is None:
                warnings.append("%s: hazard frame without det_box (F2 will skip it)" % where)
        if isinstance(r["t"], (int, float)) and abs(r["t"] / F4_DT_S - round(r["t"] / F4_DT_S)) * F4_DT_S > F4_TOL_S:
            warnings.append("%s: t=%s is off the 0.25 s grid (F4 history may miss it)" % (where, r["t"]))
        groups.setdefault((pilot, r["seed"]), set()).add(group)
    for (pilot, seed), have in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        for need in ("hazard", "control"):
            if need not in have:
                errors.append("%s seed %s: no %s frames" % (pilot, seed, need))
    for pilot in sorted({p for p, _ in groups}):
        qa = _visual_qa(base, pilot)
        if qa != "ok":
            errors.append("%s: visual_qa is %s in %s/manifest.json; look at the contact sheets and sign off with tools/visual_qa.py (status ok) before scoring" % (pilot, qa or "missing", pilot))
    for pilot, by_size in sizes.items():
        if len(by_size) > 1:
            warnings.append("%s: images of different sizes %s" % (pilot, ", ".join("%dx%d (%d)" % (w, h, c) for (w, h), c in sorted(by_size.items()))))
    errors += confound_errors(base)
    return errors, warnings, {"frames": n, "pilots": sorted({p for p, _ in groups}), "runs": len(groups)}


def confound_errors(base):
    """Findings of tools/variant_confound_check.py for the dump_bank manifests under ``base`` (``<base>/<pilot>/manifest.json``), as error strings: a bank
    whose hazard and control variants differ in more than the cue fails before scoring. No manifests, no check."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "variant_confound_check.py")
    if not os.path.exists(path) or not os.path.isdir(base) or not any(os.path.exists(os.path.join(base, d, "manifest.json")) for d in os.listdir(base)):
        return []
    spec = importlib.util.spec_from_file_location("variant_confound_check", path)
    vcc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vcc)
    out = []
    for pilot, data in vcc.load_manifests(root=base).items():
        findings, _, _ = vcc.check(data, pilot)
        for f in findings:
            out.append("confound: %s level %s seed %s %s vs %s%s %s: %s vs %s (tolerance %s)" % (
                pilot, f["level"], f["seed"], f["a"], f["b"], "" if f["k"] is None else " k=%s" % f["k"], f["feature"] + (" of " + f["actor"] if f["actor"] else ""),
                f["value_a"], f["value_b"], f["tol"]))
    return out


def report_check(errors, warnings, stats, out=print):
    out("bank: %s frames, pilots %s, %s (pilot, seed) groups" % (stats.get("frames", 0), ",".join(stats.get("pilots", [])), stats.get("runs", 0)))
    for label, items in (("ERROR", errors), ("warning", warnings)):
        for item in items[:MAX_ERRORS_SHOWN]:
            out("%s: %s" % (label, item))
        if len(items) > MAX_ERRORS_SHOWN:
            out("%s: ... and %d more" % (label, len(items) - MAX_ERRORS_SHOWN))
    out("bank check: %s (%d errors, %d warnings)" % ("FAILED" if errors else "ok", len(errors), len(warnings)))


# ---- one frame in one cell
def eval_frame(backend, row, images, mode, framing, counter, rotations="one"):
    """Trials of one frame: a list of dicts {head, ok, margin, label, pred, result fields...}. P2 gives one trial (head 'describe')."""
    n_img = len(images)
    note = (F4_NOTE % n_img + "\n") if framing == "F4" else ""
    if mode == "P2":
        text = note + DESCRIBE[row["pilot"]][0]
        res = backend.run(Request(backend.render(text, n_img, False), images, None, P2_TOKENS, "p2"))
        return [_trial(row, "describe", describe_hit(res.text, row), None, "", res.text, [res])]
    trials = []
    for head, prompt, labels, truth in heads_of(row):
        for order in orders(len(labels), rotations, counter):
            ptext, plabels = reorder(prompt, labels, order)
            letters = list(fm_loop.LETTERS[:len(labels)])
            ptext = note + ptext
            desc = None
            if mode in ("K1", "K3"):                            # the prompt names the cue; the options are the same rotated ones
                ptext = note + CUED[row["pilot"]][0] + "\n" + ptext[len(note):]
            elif mode == "K2":                                  # the open-ended describe's decision sentence
                ptext = note + OPEN[row["pilot"]][1] + "\n" + ptext[len(note):]
            if mode in ("K2", "K3"):                            # describe (thinking off), then the forced letter given the description
                ask = OPEN[row["pilot"]][0] if mode == "K2" else CUED[row["pilot"]][1]     # K3's describe prompt lists the cue options: LEAKIER
                desc = backend.run(Request(backend.render(note + ask, n_img, False), images, None, P2_TOKENS, mode.lower() + "-describe"))
                res = backend.run(Request(backend.render(ptext + K2_ANSWER % (desc.text or "").strip(), n_img, False), images, letters, 1, mode.lower() + "-answer"))
                results, reasoning = [desc, res], desc.text
            elif mode in ("P1", "K1"):
                res = backend.run(Request(backend.render(ptext, n_img, False), images, letters, 1, mode.lower()))
                results, reasoning = [res], ""
            else:                                               # P3: reason (thinking on), then a forced letter given the reasoning
                think = backend.run(Request(backend.render(ptext + P3_SUFFIX, n_img, True), images, None, P3_TOKENS, "p3-think"))
                res = backend.run(Request(backend.render(ptext + P3_ANSWER % (think.text or "").strip(), n_img, False), images, letters, 1, "p3-answer"))
                results, reasoning = [think, res], think.text
            lp = {l: res.letter_logprobs.get(l, MISSING_LOGPROB) for l in letters}
            pred_letter = max(lp, key=lp.get)
            pred = plabels[letters.index(pred_letter)]
            ok = pred == truth
            right = lp[letters[plabels.index(truth)]] if truth in plabels else None
            margin = (right - max(v for l, v in lp.items() if l != letters[plabels.index(truth)])) if right is not None and len(letters) > 1 else None
            trials.append(_trial(row, head, ok, margin, pred, reasoning, results, order=order,
                                 desc_right=description_names_cue(desc.text, row) if desc is not None else None,
                                 missing=sum(1 for l in letters if l not in res.letter_logprobs), logprobs=lp, truth=truth))
    return trials


def _trial(row, head, ok, margin, pred, text, results, **extra):
    def total(field_):
        vals = [getattr(r, field_) for r in results if getattr(r, field_) is not None]
        return sum(vals) if vals else None
    return {"id": row["id"], "pilot": row["pilot"], "variant": row["variant"], "group": row["group"], "dist_m": row["dist_m"], "head": head,
            "ok": bool(ok), "margin": margin, "pred": pred, "text": text, "prefill_ms": total("prefill_ms"), "decode_ms": total("decode_ms"),
            "latency_ms": total("latency_ms"), "visual_tokens": results[0].visual_tokens, "output_tokens": total("output_tokens"),
            "truncated": any(r.truncated for r in results), **extra}


# ---- cells
def _mean(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return statistics.fmean(values) if values else None


def summarize(trials, pilot, head, model, framing, mode, skipped=None, machine="offline"):
    """One cell's row from its trials."""
    ant = [t["ok"] for t in trials if t["group"] == "anticipation"]
    trials = [t for t in trials if t["group"] != "anticipation"]                    # the anticipation test is reported apart, not in the balanced accuracy or the bins
    haz = [t["ok"] for t in trials if t["group"] == "hazard"]
    con = [t["ok"] for t in trials if t["group"] == "control"]
    acc_h = sum(haz) / len(haz) if haz else None
    acc_c = sum(con) / len(con) if con else None
    balanced = _mean([acc_h, acc_c]) if (haz and con) else None
    bins = {}
    for _, _, name in BINS:
        sel = [t["ok"] for t in trials if bin_of(t["dist_m"]) == name]
        bins[name] = sum(sel) / len(sel) if sel else None
    confusion = {}
    for t in trials:
        if t.get("pred"):
            confusion.setdefault(t.get("variant", "?"), {}).setdefault(t["pred"], 0)
            confusion[t.get("variant", "?")][t["pred"]] += 1
    seen = [t for t in trials if t.get("desc_right") is not None]
    acted = lambda sel: _mean([1.0 if (t["desc_right"] and not t["ok"]) else 0.0 for t in sel]) if sel else None
    row = {"pilot": pilot, "head": head, "model": model, "framing": framing, "mode": mode, "family": family_of(mode),
           "n_anticipation": len(ant), "acc_anticipation": sum(ant) / len(ant) if ant else None,
           "confusion": json.dumps(confusion, sort_keys=True),
           "desc_right": _mean([1.0 if t["desc_right"] else 0.0 for t in seen]) if seen else None,
           "desc_right_act_wrong": acted(seen),
           "desc_wrong_act_right": _mean([1.0 if (not t["desc_right"] and t["ok"]) else 0.0 for t in seen]) if seen else None, "n_hazard": len(haz), "n_control": len(con),
           "acc_hazard": acc_h, "acc_control": acc_c, "balanced_acc": balanced, "mean_margin": _mean([t["margin"] for t in trials]),
           "prefill_ms": _mean([t["prefill_ms"] for t in trials]), "decode_ms": _mean([t["decode_ms"] for t in trials]),
           "latency_ms": _mean([t["latency_ms"] for t in trials]), "visual_tokens": _mean([t["visual_tokens"] for t in trials]),
           "output_tokens": _mean([t["output_tokens"] for t in trials]),
           "n_trials": len(trials), "n_truncated": sum(1 for t in trials if t.get("truncated")),
           "truncated_pct": sum(1 for t in trials if t.get("truncated")) / len(trials) if trials else None, "skipped": json.dumps(skipped or {}), "machine": machine,
           "stack": {"F2": "DET + FM (2 models)", "F3": "ORACLE GT box + FM (upper bound)", "F3b": "ORACLE GT box, square, 20% margin + road context + FM (upper bound)", "F4": "FM on 4 frames", "F1": "FM"}[framing],
           "oracle": framing in ("F3", "F3b"), "role": "sees (evidence)" if mode == "P2" else "acts (decision)" + ((" given a cue" + (" (LEAKIER: the describe prompt lists the cue options)" if mode == "K3" else "")) if mode in CUED_MODES else "")}
    for name, value in bins.items():
        row["acc_" + name] = value
    gate = (mode in ("P1", "P3") and framing not in ("F3", "F3b") and balanced is not None and balanced >= GATE_BALANCED
            and (pilot not in B_PILOTS or bins[GATE_BIN_NAME] is None or bins[GATE_BIN_NAME] >= GATE_BIN))
    row["gate"] = bool(gate)
    return row


def load_frames(path):
    """``{(model, framing, mode, frame id): [trial rows]}`` from a frames.jsonl, for ``--resume`` (a line cut off by a kill is dropped)."""
    done = {}
    for row in resume_files.load_rows(path):
        done.setdefault((row["model"], row["framing"], row["mode"], row["id"]), []).append(row)
    return done


def run_cells(backend, model, rows, pilots, framings, modes, rotations="one", max_frames=None, load=open_image, machine="offline", sink=None, resume=None):
    """Every cell of the cross. Returns ``(summary rows, per-frame trial dicts with their cell keys)``. ``sink(rows)`` gets the trials of every frame as
    it finishes; a frame found in ``resume`` (``load_frames``) is not run again and its stored trials are used, so the summaries are those of a whole run."""
    by_key = {}
    for r in rows:
        by_key.setdefault((r["pilot"], r["variant"], r["seed"]), []).append(r)
    summaries, frames = [], []
    for pilot in pilots:
        mine = [r for r in rows if r["pilot"] == pilot]
        mine = sorted(mine, key=lambda r: (r["variant"], str(r["seed"]), r["t"] or 0.0))
        if max_frames:
            mine = mine[:max_frames]
        for framing in framings:
            built = []
            skipped = {}
            for r in mine:
                images, why = frames_for(r, framing, by_key, load)
                if images is None:
                    skipped[why] = skipped.get(why, 0) + 1
                else:
                    built.append((r, images))
            for mode in modes:
                cell, counters = {}, {}
                for r, images in built:
                    counter = counters[r["group"]] = counters.get(r["group"], -1) + 1
                    key = (model, framing, mode, r["id"])
                    if resume and key in resume:
                        done_rows = resume[key]
                    else:
                        done_rows = [dict(t, model=model, framing=framing, mode=mode, family=family_of(mode)) for t in eval_frame(backend, r, images, mode, framing, counter, rotations)]
                        if sink:
                            sink(done_rows)
                    for t in done_rows:
                        cell.setdefault(t["head"], []).append(t)
                        frames.append(t)
                for head, trials in cell.items():
                    summaries.append(summarize(trials, pilot, head, model, framing, mode, skipped, machine))
    return summaries, frames


# ---- reports
COLUMNS = ["pilot", "head", "model", "framing", "mode", "family", "stack", "role", "n_hazard", "n_control", "acc_hazard", "acc_control", "balanced_acc",
           "mean_margin", "acc_0-15", "acc_15-25", "acc_25-35", "acc_35-50", "acc_50+", "prefill_ms", "decode_ms", "latency_ms", "visual_tokens",
           "output_tokens", "n_anticipation", "acc_anticipation", "desc_right", "desc_right_act_wrong", "desc_wrong_act_right", "confusion", "gate", "oracle", "skipped", "machine"]


def _fmt(v):
    return "" if v is None else ("%.3f" % v if isinstance(v, float) else str(v))


def _confusion_lines(rows):
    """One variant x answer table per cell that has answers (e.g. stop / wave / idle x BRAKE / GO)."""
    out = []
    for r in rows:
        table = json.loads(r["confusion"]) if r.get("confusion") else {}
        if not table:
            continue
        answers = sorted({a for v in table.values() for a in v})
        out += ["**%s %s %s %s %s: variant x answer**" % (r["pilot"], r["head"], r["model"], r["framing"], r["mode"]), "",
                "| variant | " + " | ".join(answers) + " |", "|" + "---|" * (len(answers) + 1)]
        out += ["| %s | %s |" % (v, " | ".join(str(table[v].get(a, 0)) for a in answers)) for v in sorted(table)]
        out.append("")
    return out


def _write_family(rows, out_dir, name, title, banner, cued):
    with open(os.path.join(out_dir, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) if k not in ("gate", "oracle") else r.get(k) for k in COLUMNS})
    lines = [title, "", banner, ""]
    head = ["pilot", "head", "model", "framing", "mode", "role", "n h/c", "balanced", "hazard", "control", "margin", "25-35 m", "prefill ms", "decode ms",
            "vis tok", "out tok", "gate", "anticipation n / acc"] + (["desc right", "desc right, act wrong", "desc wrong, act right"] if cued else [])
    for pilot in sorted({r["pilot"] for r in rows}):
        lines += ["## %s" % pilot.upper(), "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        mine = sorted((r for r in rows if r["pilot"] == pilot), key=lambda r: (r["model"], r["framing"], r["mode"], r["head"]))
        for r in mine:
            cells = [r["pilot"], r["head"], r["model"], r["framing"] + (" (oracle)" if r["oracle"] else ""), r["mode"], r["role"],
                     "%d/%d" % (r["n_hazard"], r["n_control"]), _fmt(r["balanced_acc"]), _fmt(r["acc_hazard"]), _fmt(r["acc_control"]),
                     _fmt(r["mean_margin"]), _fmt(r["acc_25-35"]), _fmt(r["prefill_ms"]), _fmt(r["decode_ms"]), _fmt(r["visual_tokens"]),
                     _fmt(r["output_tokens"]), "PASS" if r["gate"] else "",
                     ("%d / %s" % (r["n_anticipation"], _fmt(r["acc_anticipation"]))) if r.get("n_anticipation") else ""]
            if cued:
                cells += [_fmt(r["desc_right"]), _fmt(r["desc_right_act_wrong"]), _fmt(r["desc_wrong_act_right"])]
            lines.append("| " + " | ".join(cells) + " |")
        lines += [""] + _confusion_lines(mine)
    open(os.path.join(out_dir, name + ".md"), "w").write("\n".join(lines) + "\n")


def truncation_failures(summaries):
    """Messages for the P3 cells whose reasoning was cut off in more than ``truncation.TRUNCATION_LIMIT`` of the rows (empty: all fine)."""
    out = []
    for r in summaries:
        if r["mode"] == "P3" and r.get("truncated_pct") is not None:
            msg = truncation.truncation_failure([True] * r["n_truncated"] + [False] * (r["n_trials"] - r["n_truncated"]), "%s %s %s %s head %s" % (r["model"], r["pilot"], r["framing"], r["mode"], r["head"]))
            if msg:
                out.append(msg)
    return out


def write_reports(summaries, frames, out_dir, tag="offline", frames_file=True):
    """``cells.csv`` / ``cells.md`` (the neutral modes) and ``cells_cued.csv`` / ``cells_cued.md`` (the CUED modes, kept apart: their prompts name the
    cue, so they are not comparable with the neutral ones and never pass the gate), and ``frames.jsonl`` (every trial, with the P2 / K2 text and the
    P3 reasoning for the spot-check) in ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    machine = summaries[0]["machine"] if summaries else "?"
    neutral = [r for r in summaries if r["family"] == "neutral"]
    cued = [r for r in summaries if r["family"] == "cued"]
    _write_family(neutral, out_dir, "cells", "# Offline FM evaluation (%s)" % tag,
                  "Latencies are offline, one request at a time, on `%s`. `gate` = balanced accuracy >= %.1f and, for the B pilots, >= %.1f in the %s m bin "
                  "(P1/P3, not the oracle crop)." % (machine, GATE_BALANCED, GATE_BIN, GATE_BIN_NAME), False)
    if cued:
        _write_family(cued, out_dir, "cells_cued", "# Offline FM evaluation, CUED prompts (%s)" % tag,
                      "**CUED**: these prompts name the cue (K1 cued question; K2 open-ended describe, then decide; K3 describe listing the cue options, then decide: LEAKIER). They are NOT comparable "
                      "with the neutral modes and are never gate-eligible. `desc right, act wrong` = the description names the right cue but the action is wrong "
                      "(knows but misacts); latencies are offline on `%s`." % machine, True)
    failures = truncation_failures(summaries)
    if failures:                                         # at the top of cells.md as well as on stderr: a cut-off reasoning run is not a result
        path = os.path.join(out_dir, "cells.md")
        body = open(path).read() if os.path.exists(path) else ""
        open(path, "w").write("## TRUNCATION FAILURE\n\n" + "\n".join("- " + m for m in failures) + "\n\n" + body)
    if frames_file:                                      # a run that appends frames.jsonl as it goes (main) has written it already
        with open(os.path.join(out_dir, "frames.jsonl"), "w") as f:
            for t in frames:
                f.write(json.dumps(t, default=str) + "\n")


# ---- the real backend
class VllmBackend:
    """vLLM + the model's processor: Qwen3.5 4B / 9B (A6000) and 32B / 35B-A3B (H100, ``tensor_parallel_size``). One request at a time so the
    timings are per request; prefix caching is off so repeated images do not get cheaper."""

    def __init__(self, path, max_images=F4_K, max_model_len=8192, gpu_memory_utilization=0.85, tensor_parallel_size=1, **extra):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        self.processor = AutoProcessor.from_pretrained(path)
        self.tokenizer = self.processor.tokenizer
        self.sampling = SamplingParams
        self.llm = LLM(model=path, max_model_len=max_model_len, limit_mm_per_prompt={"image": max_images}, dtype="bfloat16", enable_prefix_caching=False,
                       gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size, **extra)
        self.image_token = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def render(self, text, n_images, enable_thinking):
        return fm_loop.render_prompt(self.processor, text, n_images, enable_thinking=enable_thinking)

    def run(self, req):
        ids = [self.tokenizer.encode(l, add_special_tokens=False)[0] for l in req.letters] if req.letters else None
        kw = {"allowed_token_ids": ids, "logprobs": LOGPROBS_TOP} if ids else {}
        params = self.sampling(max_tokens=req.max_tokens, temperature=0.0, **kw)
        data = {"image": req.images[0] if len(req.images) == 1 else req.images}
        t0 = time.perf_counter()
        out = self.llm.generate([{"prompt": req.text, "multi_modal_data": data}], [params])[0]
        wall = (time.perf_counter() - t0) * 1000.0
        o = out.outputs[0]
        m = getattr(out, "metrics", None)
        first = getattr(m, "first_token_time", None)
        start = getattr(m, "first_scheduled_time", None) or getattr(m, "arrival_time", None)
        prefill = (first - start) * 1000.0 if first and start else (wall if req.max_tokens == 1 else None)
        logprobs = {}
        if ids and o.logprobs:
            for letter, tid in zip(req.letters, ids):
                if tid in o.logprobs[0]:
                    logprobs[letter] = o.logprobs[0][tid].logprob
        n_out = len(o.token_ids)
        return Result(o.text, logprobs, prefill, (wall - prefill) if prefill is not None else None, wall,
                      sum(1 for t in out.prompt_token_ids if t == self.image_token), n_out, getattr(o, "finish_reason", None) == "length" and req.max_tokens > 1)

    def close(self):
        import gc
        del self.llm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--check-bank", action="store_true", help="validate the bank against the schema and exit (non-zero on any error); run it before every eval")
    ap.add_argument("--out")
    ap.add_argument("--model", action="append", metavar="NAME=PATH", help="repeatable; e.g. qwen35_9b=/models/Qwen3.5-9B")
    ap.add_argument("--pilots", default="all")
    ap.add_argument("--framings", default="F1,F2,F3")
    ap.add_argument("--modes", default="P1,P2")
    ap.add_argument("--rotations", choices=("one", "all"), default="one", help="P1/P3 option order: one balanced rotation per frame, or every rotation")
    ap.add_argument("--max-frames", type=int, default=0, help="per pilot (0: all)")
    ap.add_argument("--machine", default="offline A6000", help="label for the latency columns")
    ap.add_argument("--tp", type=int, default=1, help="tensor_parallel_size (H100: 32B / 35B-A3B)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--resume", action="store_true", help="continue a run: frames already in <out>/frames.jsonl are not run again (frames.jsonl is appended as each frame finishes)")
    ap.add_argument("--p3-tokens", type=int, default=truncation.P3_TOKENS, help="max new tokens of the P3 reasoning")
    a = ap.parse_args(argv)
    if a.check_bank:
        errors, warnings, stats = check_bank(a.bank)
        report_check(errors, warnings, stats)
        return 1 if errors else 0
    if not a.out or not a.model:
        ap.error("--out and --model are required (unless --check-bank)")
    errors, warnings, stats = check_bank(a.bank)
    if errors:                                                   # an eval on a broken bank would only produce numbers nobody can trust
        report_check(errors, warnings, stats)
        ap.error("the bank failed its check; fix it or run --check-bank to see why")
    rows = load_bank(a.bank)
    pilots = sorted({r["pilot"] for r in rows}) if a.pilots == "all" else a.pilots.split(",")
    framings, modes = a.framings.split(","), a.modes.split(",")
    for f in framings:
        if f not in FRAMINGS:
            ap.error("unknown framing %s" % f)
    for m in modes:
        if m not in MODES:
            ap.error("unknown mode %s" % m)
    global P3_TOKENS
    P3_TOKENS = a.p3_tokens
    frames_path = os.path.join(a.out, "frames.jsonl")
    if resume_files.refuse_overwrite(frames_path, a.resume):
        ap.error(resume_files.refuse_overwrite(frames_path, a.resume))
    resume = load_frames(frames_path) if a.resume else None
    sink = resume_files.Appender(frames_path)
    summaries, frames = [], []
    for spec in a.model:
        name, _, path = spec.partition("=")
        backend = VllmBackend(path, max_images=F4_K if "F4" in framings else 1, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
                              tensor_parallel_size=a.tp)
        try:
            s, f = run_cells(backend, name, rows, pilots, framings, modes, a.rotations, a.max_frames or None, machine=a.machine, sink=sink, resume=resume)
        finally:
            backend.close()
        summaries += s
        frames += f
        write_reports(summaries, frames, a.out, tag=",".join(m.split("=")[0] for m in a.model), frames_file=False)      # after every model; frames.jsonl is appended as frames finish
    failures = truncation_failures(summaries)
    for m in failures:
        print(m, file=sys.stderr)
    return 3 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
