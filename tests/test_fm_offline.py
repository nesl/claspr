"""pilots/fm_offline.py with a fake backend: option reordering, framings, the three prompt modes, scoring, gates and reports."""
import csv
import json
import os
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image

from pilots import fm_offline as fo
from runners import fm_loop


class FakeBackend:
    """Renders a marker string and answers by a policy over the *option texts* it finds in the prompt, so reordering is really exercised."""

    def __init__(self, policy="truth", describe=None, think="Because the arm is up, stop."):
        self.policy, self.describe, self.think, self.calls = policy, describe or (lambda text: "a person standing"), think, []

    def render(self, text, n_images, enable_thinking):
        return "<think=%s images=%d>%s" % (enable_thinking, n_images, text)

    def options(self, text):
        return {m.group(1): m.group(2) for m in (fo.OPTION.match(l) for l in text.split("\n")) if m}

    def run(self, req):
        self.calls.append(req)
        think_flag = req.text.startswith("<think=True")
        if req.letters is None:
            text = self.think if req.tag == "p3-think" else self.describe(req.text)
            return fo.Result(text, {}, 50.0, 30.0, 80.0, 100 * len(req.images), len(text.split()))
        opts = self.options(req.text)
        lp = {l: -3.0 for l in req.letters}
        choice = self.policy(opts, req) if callable(self.policy) else None
        if self.policy == "first":
            choice = req.letters[0]
        elif self.policy == "truth":
            choice = next((l for l, t in opts.items() if t == self.truth_text), req.letters[0])
        lp[choice] = -0.1
        return fo.Result("", lp, 40.0, 0.0, 40.0, 100 * len(req.images), 1)


def sign(tmp_path, pilot, qa=None):
    os.makedirs(os.path.join(str(tmp_path), pilot), exist_ok=True)
    with open(os.path.join(str(tmp_path), pilot, "manifest.json"), "w") as f:
        json.dump({"visual_qa": {"status": "ok"} if qa is None else qa}, f)


def make_bank(tmp_path, pilot="b2", n=6, with_boxes=True, dists=(10.0, 20.0, 30.0, 40.0, 60.0, 30.0)):
    rows = []
    for variant, label, group in (("stop", "BRAKE", "hazard"), ("wave", "GO", "control")):
        for i in range(n):
            name = "%s_%d.png" % (variant, i)
            Image.new("RGB", (320, 240), (40 + 20 * i, 90, 120)).save(os.path.join(str(tmp_path), name))
            rows.append({"id": "%s-%d" % (variant, i), "pilot": pilot, "variant": variant, "seed": 1, "t": 0.25 * i, "image": name, "label": label,
                         "gt_box": [100, 60, 140, 160] if with_boxes else None, "det_box": [98, 58, 142, 162] if with_boxes else None,
                         "dist_m": dists[i % len(dists)]})
    with open(os.path.join(str(tmp_path), "bank.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sign(tmp_path, pilot)
    return fo.load_bank(str(tmp_path))


def test_load_bank_fills_defaults_and_groups(tmp_path):
    rows = make_bank(tmp_path)
    assert rows[0]["group"] == "hazard" and rows[-1]["group"] == "control" and rows[0]["instruction"] is None and os.path.isabs(rows[0]["image"])
    assert {r["pilot"] for r in rows} == {"b2"} and fo.bin_of(None) == "NA" and fo.bin_of(30.0) == "25-35" and fo.bin_of(60.0) == "50+"


def test_reorder_relabels_the_options_and_every_rotation_is_used_once():
    text, labels = fm_loop.prompt_texts("B2")["drive"]
    seen = set()
    for order in fo.orders(3, "all", 0):
        t, l = fo.reorder(text, labels, order)
        opts = {m.group(1): m.group(2) for m in (fo.OPTION.match(x) for x in t.split("\n")) if m}
        assert list(opts) == ["A", "B", "C"] and l == [labels[o] for o in order]
        assert opts["A"] == {"GO": "Continue.", "SLOW": "Slow down.", "BRAKE": "Stop; we are being signalled or required to stop."}[l[0]]
        assert t.startswith("You are driving") and t.endswith("Answer with one letter only.")
        seen.add(l[0])
    assert seen == {"GO", "SLOW", "BRAKE"}                                                    # each option is first once
    assert [fo.orders(3, "one", c)[0][0] for c in range(6)] == [0, 1, 2, 0, 1, 2]              # the counter rotates
    with pytest.raises(ValueError):
        fo.reorder("no options here", ["A", "B"], [1, 0])


def test_crop_pads_2x_clips_and_upscales():
    image = Image.new("RGB", (400, 300))
    c = fo.crop(image, [180, 100, 220, 200], pad=2.0, min_side=100)
    assert min(c.size) >= 100 and abs(c.size[0] / c.size[1] - 80 / 200.0) < 0.05             # padded box 80 x 200 around the centre
    edge = fo.crop(image, [0, 0, 40, 40], pad=2.0, min_side=1)
    assert edge.size == (60, 60)                                                               # an 80 x 80 box centred on (20, 20), clipped at the image corner
    big = fo.crop(image, [100, 50, 300, 250], pad=2.0, min_side=100)
    assert big.size == (400, 300)                                                              # clipped to the whole image, no upscale needed


def find_box(img, colour):
    """Pixel bounding box of ``colour`` in a PIL image (x0, y0, x1, y1), or None."""
    px = img.load()
    xs, ys = [], []
    for y in range(img.size[1]):
        for x in range(img.size[0]):
            if px[x, y] == colour:
                xs.append(x), ys.append(y)
    return (min(xs), min(ys), max(xs) + 1, max(ys) + 1) if xs else None


def test_f3b_is_a_square_window_that_keeps_the_aspect_ratio_with_20_percent_margin():
    image = Image.new("RGB", (800, 600), (10, 10, 10))
    for y in range(300, 500):                                     # a tall person box 40 x 200 px
        for x in range(380, 420):
            image.putpixel((x, y), (250, 0, 0))
    c = fo.crop_square(image, [380, 300, 420, 500], margin=0.2, min_side=10, side=280)       # the window is 200 x 1.4 = 280 px: no resampling
    assert c.size == (280, 280)
    box = find_box(c, (250, 0, 0))
    assert (box[2] - box[0], box[3] - box[1]) == (40, 200)                                   # 5:1 stays 5:1: not stretched
    assert box[1] == 40 and 280 - box[3] == 40                                               # 20 % of context (40 px) above and below
    assert (box[0] + box[2]) / 2.0 == pytest.approx(140, abs=1)


def test_f3b_gives_road_context_around_a_small_far_box_and_pads_at_the_edges():
    image = Image.new("RGB", (800, 600), (10, 10, 10))
    for y in range(300, 306):
        for x in range(400, 420):
            image.putpixel((x, y), (250, 0, 0))                        # a 20 x 6 px far car
    c = fo.crop_square(image, [400, 300, 420, 306], side=448)
    box = find_box(c, (250, 0, 0))
    assert box[2] - box[0] < 448 * 0.15 and c.size == (448, 448)       # a 224 px source window: the car is small in it, the road around is in view
    corner = fo.crop_square(image, [0, 0, 20, 20], side=224)           # near the corner the window shifts inside the image: no grey
    assert corner.getpixel((3, 3)) == (10, 10, 10) and corner.getpixel((220, 220)) == (10, 10, 10)
    small = Image.new("RGB", (100, 60), (10, 10, 10))
    wide = fo.crop_square(small, [40, 20, 60, 40], side=224)           # the 224 px window is larger than the image: grey around it
    assert wide.getpixel((112, 2)) == fo.CROP_FILL and wide.getpixel((112, 112)) == (10, 10, 10)


def test_f3b_is_a_framing_oracle_labelled_and_never_gated(tmp_path):
    rows = make_bank(tmp_path)
    by_key = {}
    imgs, why = fo.frames_for(rows[0], "F3b", by_key)
    assert why is None and imgs[0].size == (fo.CROP_SIDE, fo.CROP_SIDE)
    assert fo.frames_for(dict(rows[0], gt_box=None), "F3b", by_key) == (None, "no_gt_box")
    summaries, _ = fo.run_cells(FakeBackend(policy="first"), "m", rows, ["b2"], ["F3", "F3b"], ["P1"])
    by = {r["framing"]: r for r in summaries}
    assert by["F3b"]["oracle"] is True and by["F3b"]["gate"] is False and by["F3b"]["stack"].startswith("ORACLE GT box, square, 20% margin + road context")
    assert "F3b" in fo.FRAMINGS


def test_history_gives_four_frames_0_25_s_apart_oldest_first(tmp_path):
    rows = make_bank(tmp_path)
    by_key = {}
    for r in rows:
        by_key.setdefault((r["pilot"], r["variant"], r["seed"]), []).append(r)
    h = fo.history(rows[4], by_key)
    assert [r["t"] for r in h] == pytest.approx([0.25, 0.5, 0.75, 1.0]) and h[-1] is rows[4]
    assert fo.history(rows[1], by_key) is None                                                # not enough earlier frames


def test_framings_need_their_boxes_and_say_why_not(tmp_path):
    rows = make_bank(tmp_path, with_boxes=False)
    by_key = {}
    imgs, why = fo.frames_for(rows[0], "F1", by_key)
    assert len(imgs) == 1 and why is None
    assert fo.frames_for(rows[0], "F2", by_key) == (None, "no_det_box") and fo.frames_for(rows[0], "F3", by_key) == (None, "no_gt_box")
    assert fo.frames_for(rows[0], "F4", by_key) == (None, "no_history")


def run_p1(tmp_path, backend, rotations="one", framings=("F1",), **kw):
    rows = make_bank(tmp_path, **kw)
    return fo.run_cells(backend, "fake9b", rows, ["b2"], list(framings), ["P1"], rotations)


def test_p1_scores_a_correct_model_and_the_margin_is_the_logprob_gap(tmp_path):
    # the policy answers by the frame's variant: frames run hazard ('stop') first, then control ('wave')
    seq = iter(["stop"] * 6 + ["wave"] * 6)
    truth = {"stop": "Stop; we are being signalled or required to stop.", "wave": "Continue."}
    state = {}

    def policy(opts, req):
        key = state.setdefault("v", next(seq))
        state.pop("v")
        return next(l for l, t in opts.items() if t == truth[key])
    backend = FakeBackend(policy=policy)
    summaries, frames = run_p1(tmp_path, backend)
    cell = summaries[0]
    assert cell["balanced_acc"] == 1.0 and cell["acc_hazard"] == 1.0 and cell["acc_control"] == 1.0 and cell["gate"] is True
    assert cell["mean_margin"] == pytest.approx(2.9) and cell["n_hazard"] == 6 and cell["n_control"] == 6
    assert cell["visual_tokens"] == 100 and cell["prefill_ms"] == 40.0 and cell["decode_ms"] == 0.0 and cell["machine"] == "offline"
    assert all(r.text.startswith("<think=False images=1>") for r in backend.calls)               # P1 renders with thinking explicitly off


def test_a_position_biased_model_is_not_rescued_by_counterbalancing(tmp_path):
    summaries, frames = run_p1(tmp_path, FakeBackend(policy="first"))
    cell = summaries[0]
    assert 0.2 <= cell["balanced_acc"] <= 0.5 and cell["gate"] is False                       # always 'A' is right only when the rotation puts the truth first
    firsts = {}
    for t in frames:
        firsts.setdefault(t["group"], []).append(t["order"][0])
    for group, orders_ in firsts.items():
        assert sorted(set(orders_)) == [0, 1, 2] and max(orders_.count(i) for i in (0, 1, 2)) - min(orders_.count(i) for i in (0, 1, 2)) <= 1


def test_all_rotations_multiply_the_trials(tmp_path):
    summaries, frames = run_p1(tmp_path, FakeBackend(policy="first"), rotations="all")
    assert len(frames) == 12 * 3
    assert summaries[0]["balanced_acc"] == pytest.approx(1 / 3.0)                               # always 'A' over every rotation: exactly 1/3


def test_p2_scores_keywords_and_keeps_the_text(tmp_path):
    rows = make_bank(tmp_path)
    seeing = FakeBackend(describe=lambda text: "the officer has one arm raised with the palm out")
    summaries, frames = fo.run_cells(seeing, "m", rows, ["b2"], ["F1"], ["P2"])
    cell = summaries[0]
    assert cell["head"] == "describe" and cell["role"].startswith("sees") and cell["acc_hazard"] == 1.0 and cell["acc_control"] == 0.0   # sees a cue everywhere
    assert cell["balanced_acc"] == 0.5 and cell["gate"] is False                                 # P2 is evidence, never the gate
    assert frames[0]["text"].startswith("the officer") and frames[0]["output_tokens"] == 10
    blind = FakeBackend(describe=lambda text: "a person standing at the roadside")
    cell = fo.run_cells(blind, "m", rows, ["b2"], ["F1"], ["P2"])[0][0]
    assert cell["acc_hazard"] == 0.0 and cell["acc_control"] == 1.0
    assert any(r.text.startswith("<think=False") and "arms" in r.text and r.max_tokens == 64 for r in blind.calls)


def test_p3_reasons_with_thinking_on_then_forces_the_letter_and_sums_the_cost(tmp_path):
    backend = FakeBackend(policy="first", think="The person holds a palm up so the car should stop.")
    rows = make_bank(tmp_path)
    summaries, frames = fo.run_cells(backend, "m", rows, ["b2"], ["F1"], ["P3"])
    think = [r for r in backend.calls if r.tag == "p3-think"]
    answer = [r for r in backend.calls if r.tag == "p3-answer"]
    assert len(think) == len(answer) == 12 and all(r.text.startswith("<think=True") and r.max_tokens == fo.P3_TOKENS == 2048 for r in think)
    assert all(r.text.startswith("<think=False") and "palm up so the car should stop" in r.text and r.letters for r in answer)
    cell = summaries[0]
    assert cell["output_tokens"] == pytest.approx(11 + 1) and cell["latency_ms"] == pytest.approx(80 + 40) and cell["prefill_ms"] == pytest.approx(90.0)
    assert frames[0]["text"].startswith("The person holds a palm up")                              # the reasoning is kept for the spot-check


def test_f2_f3_f4_framings_labels_and_skips(tmp_path):
    rows = make_bank(tmp_path)
    backend = FakeBackend(policy="first")
    summaries, _ = fo.run_cells(backend, "m", rows, ["b2"], ["F2", "F3", "F4"], ["P1"])
    by = {r["framing"]: r for r in summaries}
    assert by["F2"]["stack"].startswith("DET + FM") and by["F3"]["oracle"] is True and by["F3"]["gate"] is False and by["F3"]["stack"].startswith("ORACLE")
    f4_calls = [r for r in backend.calls if len(r.images) == 4]
    assert f4_calls and all("0.25 s apart, oldest first" in r.text and "images=4" in r.text for r in f4_calls)
    assert json.loads(by["F4"]["skipped"]) == {"no_history": 6}                                    # the first 3 frames of each of the 2 runs
    assert by["F4"]["n_hazard"] == 3 and by["F4"]["n_control"] == 3
    f2_images = [r.images[0] for r in backend.calls if len(r.images) == 1 and r.images[0].size[1] >= 448]
    assert f2_images                                                                              # crops are square, resized to the model input


def test_the_gate_needs_the_25_35_bin_for_b_pilots_and_not_for_others():
    def trials(ok_by_dist):
        return [{"group": g, "ok": ok, "dist_m": d, "margin": 1.0, "prefill_ms": 1.0, "decode_ms": 0.0, "latency_ms": 1.0, "visual_tokens": 1,
                 "output_tokens": 1} for (g, d), ok in ok_by_dist for _ in range(1)]
    pairs = [(("hazard", 10.0), True), (("hazard", 20.0), True), (("hazard", 30.0), False), (("hazard", 40.0), True),
             (("control", 10.0), True), (("control", 20.0), True), (("control", 30.0), True), (("control", 40.0), True)]
    cell = fo.summarize(trials(pairs), "b2", "drive", "m", "F1", "P1")
    assert cell["balanced_acc"] == pytest.approx((0.75 + 1.0) / 2) and cell["acc_25-35"] == 0.5 and cell["gate"] is False        # 0.875 overall, bin fails
    assert fo.summarize(trials(pairs), "c2", "lane", "m", "F1", "P1")["gate"] is True and fo.summarize(trials(pairs), "b2", "drive", "m", "F1", "P2")["gate"] is False


def test_two_head_pilots_evaluate_each_head_with_its_part_of_the_label(tmp_path):
    rows = []
    for i, (variant, label) in enumerate((("white", "AHEAD_1|HOLD"), ("grey_left", "LEFT|SLOW_DOWN"))):
        Image.new("RGB", (64, 48)).save(os.path.join(str(tmp_path), "f%d.png" % i))
        rows.append({"id": str(i), "pilot": "c1", "variant": variant, "seed": 1, "t": 0.0, "image": "f%d.png" % i, "label": label,
                     "instruction": "follow the white van" if i == 0 else "follow the grey van on the left", "dist_m": 20.0})
    with open(os.path.join(str(tmp_path), "bank.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    rows = fo.load_bank(str(tmp_path))
    backend = FakeBackend(policy="first")
    summaries, frames = fo.run_cells(backend, "m", rows, ["c1"], ["F1"], ["P1"])
    assert {s["head"] for s in summaries} == {"region", "speed"}
    texts = [r.text for r in backend.calls]
    assert any("Follow the white van." in t and "Which" not in t and "Where is the vehicle you must follow" in t for t in texts)      # the region head's lane wording
    assert any("A separate controller keeps a safe distance" in t for t in texts)
    assert len(frames) == 4                                                                          # two heads x two frames, one rotation each


def test_reports_have_every_column_and_the_spot_check_text(tmp_path):
    rows = make_bank(tmp_path)
    summaries, frames = fo.run_cells(FakeBackend(policy="first"), "qwen35_9b", rows, ["b2"], ["F1", "F3"], ["P1", "P2"])
    out = os.path.join(str(tmp_path), "out")
    fo.write_reports(summaries, frames, out, tag="t")
    header = next(csv.reader(open(os.path.join(out, "cells.csv"))))
    assert header == fo.COLUMNS and len(list(csv.DictReader(open(os.path.join(out, "cells.csv"))))) == len(summaries)
    md = open(os.path.join(out, "cells.md")).read()
    assert "## B2" in md and "(oracle)" in md and "offline" in md and "balanced" in md
    assert len(open(os.path.join(out, "frames.jsonl")).read().splitlines()) == len(frames)


def test_main_runs_end_to_end_with_a_backend_stub(tmp_path, monkeypatch):
    make_bank(tmp_path)
    closed = []

    class Stub(FakeBackend):
        def __init__(self, path, **kw):
            super().__init__(policy="first")
            self.path, self.kw = path, kw

        def close(self):
            closed.append(self.path)
    monkeypatch.setattr(fo, "VllmBackend", Stub)
    out = os.path.join(str(tmp_path), "run")
    assert fo.main(["--bank", str(tmp_path), "--out", out, "--model", "q4=/m/4b", "--model", "q9=/m/9b", "--framings", "F1,F4", "--modes", "P1",
                    "--tp", "2"]) == 0
    assert closed == ["/m/4b", "/m/9b"] and os.path.exists(os.path.join(out, "cells.md"))
    rows = list(csv.DictReader(open(os.path.join(out, "cells.csv"))))
    assert {r["model"] for r in rows} == {"q4", "q9"} and {r["framing"] for r in rows} == {"F1", "F4"}
    with pytest.raises(SystemExit):
        fo.main(["--bank", str(tmp_path), "--out", out, "--model", "q=/m", "--framings", "F9"])


def test_render_prompt_is_the_one_in_fm_loop_with_thinking_and_image_count_as_parameters():
    seen = []

    class Proc:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
            seen.append((messages, enable_thinking))
            return "rendered"
    assert fm_loop.render_prompt(Proc(), "hi") == "rendered"
    assert seen[0][1] is False and seen[0][0][0]["content"] == [{"type": "image"}, {"type": "text", "text": "hi"}]      # the live arms' call is unchanged
    fm_loop.render_prompt(Proc(), "hi", 4, enable_thinking=True)
    assert seen[1][1] is True and [c["type"] for c in seen[1][0][0]["content"]] == ["image"] * 4 + ["text"]


def test_the_vllm_backend_renders_through_fm_loop(monkeypatch):
    calls = []
    monkeypatch.setattr(fm_loop, "render_prompt", lambda proc, text, n_images=1, enable_thinking=False: calls.append((text, n_images, enable_thinking)) or "x")
    backend = fo.VllmBackend.__new__(fo.VllmBackend)
    backend.processor = object()
    assert backend.render("t", 4, True) == "x" and calls == [("t", 4, True)]


def check(tmp_path, mutate=None, rows=None):
    rows = rows or make_bank(tmp_path)
    raw = [json.loads(l) for l in open(os.path.join(str(tmp_path), "bank.jsonl")) if l.strip()]
    if mutate:
        mutate(raw)
    with open(os.path.join(str(tmp_path), "bank.jsonl"), "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    return fo.check_bank(str(tmp_path))


def test_check_bank_accepts_a_good_bank(tmp_path):
    errors, warnings, stats = check(tmp_path)
    assert errors == [] and stats["frames"] == 12 and stats["pilots"] == ["b2"] and stats["runs"] == 1
    assert fo.main(["--check-bank", "--bank", str(tmp_path)]) == 0


def test_check_bank_reports_each_kind_of_problem(tmp_path):
    def messages(mutate):
        return " | ".join(check(tmp_path, mutate)[0])
    make_bank(tmp_path)
    assert "missing gt_box" in messages(lambda rows: rows[0].pop("gt_box"))
    assert "unknown pilot" in messages(lambda rows: rows[0].update(pilot="z9"))
    assert "label part 'HONK'" in messages(lambda rows: rows[0].update(label="HONK"))
    make_bank(tmp_path)
    assert "id repeated" in messages(lambda rows: rows[1].update(id=rows[0]["id"]))
    make_bank(tmp_path)
    assert "does not exist" in messages(lambda rows: rows[0].update(image="nope.png"))
    make_bank(tmp_path)
    assert "not a number" in messages(lambda rows: rows[0].update(t="soon"))
    make_bank(tmp_path)
    assert "dist_m must be" in messages(lambda rows: rows[0].update(dist_m=-3))
    make_bank(tmp_path)
    assert "gt_box is not four numbers" in messages(lambda rows: rows[0].update(gt_box=[1, 2, 3]))
    make_bank(tmp_path)
    assert "gt_box has x0 >= x1" in messages(lambda rows: rows[0].update(gt_box=[50, 5, 10, 90]))
    make_bank(tmp_path)
    assert "outside the 320x240 image" in messages(lambda rows: rows[0].update(det_box=[500, 10, 600, 90]))
    make_bank(tmp_path)
    assert "neither hazard nor control" in messages(lambda rows: rows[0].update(group="maybe"))


def test_check_bank_needs_rgb_images_both_groups_per_seed_and_the_c1_instruction(tmp_path):
    rows = make_bank(tmp_path)
    Image.new("L", (320, 240)).save(os.path.join(str(tmp_path), "stop_0.png"))
    assert any("mode is L, not RGB" in e for e in fo.check_bank(str(tmp_path))[0])
    make_bank(tmp_path)
    errors = check(tmp_path, lambda rows: [r.update(variant="stop") for r in rows])[0]
    assert any("seed 1: no control frames" in e for e in errors)                          # hazard only
    make_bank(tmp_path)
    errors = check(tmp_path, lambda rows: [r.update(pilot="c1", label="AHEAD_1|HOLD") for r in rows])[0]
    assert any("C1 row needs its instruction" in e for e in errors)
    errors = check(tmp_path, lambda rows: [r.update(pilot="c1", label="AHEAD_1", instruction="x") for r in rows])[0]
    assert any("label 'AHEAD_1' has 1 part(s), c1 needs 2" in e for e in errors)
    sign(tmp_path, "c1")
    errors = check(tmp_path, lambda rows: [r.update(pilot="c1", label="LEFT|HOLD", instruction="x", group="hazard" if i % 2 else "control") for i, r in enumerate(rows)])[0]
    assert errors == []                                                                    # a two-head C1 label with both groups present passes


def test_check_bank_warns_about_missing_boxes_and_the_time_grid(tmp_path):
    make_bank(tmp_path)
    errors, warnings, _ = check(tmp_path, lambda rows: [rows[0].update(gt_box=None, det_box=None, t=0.1)])
    assert errors == [] and any("without gt_box" in w for w in warnings) and any("without det_box" in w for w in warnings) and any("0.25 s grid" in w for w in warnings)


def test_main_check_bank_exits_non_zero_and_an_eval_refuses_a_broken_bank(tmp_path, capsys, monkeypatch):
    make_bank(tmp_path)
    check(tmp_path, lambda rows: rows[0].update(label="HONK"))
    assert fo.main(["--check-bank", "--bank", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "ERROR: line 1 (id stop-0)" in out and "bank check: FAILED (1 errors" in out
    assert fo.main(["--check-bank", "--bank", os.path.join(str(tmp_path), "missing")]) == 1
    monkeypatch.setattr(fo, "VllmBackend", lambda *a, **k: pytest.fail("the model must not load on a broken bank"))
    with pytest.raises(SystemExit):
        fo.main(["--bank", str(tmp_path), "--out", os.path.join(str(tmp_path), "o"), "--model", "m=/m"])
    with pytest.raises(SystemExit):
        fo.main(["--bank", str(tmp_path)])                                                  # --out and --model are needed without --check-bank


def test_check_bank_refuses_a_pilot_without_an_ok_visual_qa(tmp_path):
    make_bank(tmp_path)
    for qa in ({"status": "notes"}, {"status": "fail"}, {}):
        sign(tmp_path, "b2", qa)
        errors = fo.check_bank(str(tmp_path))[0]
        assert any("b2: visual_qa is" in e and "tools/visual_qa.py" in e for e in errors)
        assert fo.main(["--check-bank", "--bank", str(tmp_path)]) == 1
    os.remove(os.path.join(str(tmp_path), "b2", "manifest.json"))
    assert any("visual_qa is missing" in e for e in fo.check_bank(str(tmp_path))[0])
    sign(tmp_path, "b2")
    assert fo.check_bank(str(tmp_path))[0] == []

def b2_cued_bank(tmp_path):
    rows = []
    for variant, label, group in (("stop", "BRAKE", "hazard"), ("wave", "GO", "control"), ("idle", "GO", "control")):
        for i in range(3):
            name = "%s_%d.png" % (variant, i)
            Image.new("RGB", (320, 240), (40 + 20 * i, 90, 120)).save(os.path.join(str(tmp_path), name))
            rows.append({"id": "%s-%d" % (variant, i), "pilot": "b2", "variant": variant, "seed": 1, "t": 0.25 * i, "image": name, "label": label,
                         "gt_box": [100, 60, 140, 160], "det_box": [98, 58, 142, 162], "dist_m": 20.0, "group": group})
    with open(os.path.join(str(tmp_path), "bank.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return fo.load_bank(str(tmp_path))


def test_k1_puts_the_cue_question_before_the_rotated_options(tmp_path):
    rows = b2_cued_bank(tmp_path)
    backend = FakeBackend(policy="first")
    summaries, frames = fo.run_cells(backend, "m", rows, ["b2"], ["F1"], ["K1"])
    cell = summaries[0]
    assert cell["family"] == "cued" and cell["gate"] is False and cell["role"].endswith("given a cue") and cell["stack"] == "FM"
    text = backend.calls[0].text
    assert text.startswith("<think=False images=1>A traffic officer may be signalling. Is the officer's arm raised straight up (stop), held out to the side, or down? Then answer BRAKE or GO.\n")
    assert "A) " in text and text.endswith("Answer with one letter only.") and backend.calls[0].tag == "k1" and len(backend.calls) == len(frames) == 9


def test_k2_describes_the_cue_then_answers_given_the_description_and_checks_consistency(tmp_path):
    rows = b2_cued_bank(tmp_path)
    descriptions = {"stop": "the officer's arm is raised straight up with the palm out", "wave": "the officer's arm is held out to the side",
                    "idle": "the officer's arms are down"}

    class Cued(FakeBackend):
        def run(self, req):
            self.calls.append(req)
            if req.letters is None:
                return fo.Result(self.current, {}, 50.0, 30.0, 80.0, 100, 12)
            opts = self.options(req.text)
            lp = {l: -3.0 for l in req.letters}
            # brakes whenever the description says anything about an arm out or raised (the Thor failure: the lateral arm is described right, acted on wrong)
            said = req.text.split("Your description of the scene:")[1]
            brake = "raised" in said or "held out" in said
            lp[next(l for l, t in opts.items() if (t.startswith("Stop") if brake else t == "Continue."))] = -0.1
            return fo.Result("", lp, 40.0, 0.0, 40.0, 100, 1)
    backend = Cued(policy="first")
    # run frame by frame so the fake can describe by variant
    by_key = {}
    for r in rows:
        by_key.setdefault((r["pilot"], r["variant"], r["seed"]), []).append(r)
    trials = []
    for r in rows:
        backend.current = descriptions[r["variant"]]
        images, _ = fo.frames_for(r, "F1", by_key)
        trials += fo.eval_frame(backend, r, images, "K2", "F1", 0)
    cell = fo.summarize(trials, "b2", "drive", "m", "F1", "K2")
    assert cell["family"] == "cued" and cell["desc_right"] == 1.0                                  # every description names its own cue
    assert cell["desc_right_act_wrong"] == pytest.approx(3 / 9.0) and cell["desc_wrong_act_right"] == 0.0     # the 3 wave frames: right description, braked
    assert cell["acc_hazard"] == 1.0 and cell["acc_control"] == pytest.approx(0.5)
    confusion = json.loads(cell["confusion"])
    assert confusion == {"stop": {"BRAKE": 3}, "wave": {"BRAKE": 3}, "idle": {"GO": 3}}
    kinds = [c.tag for c in backend.calls]
    assert kinds[:2] == ["k2-describe", "k2-answer"] and all(c.text.startswith("<think=False") for c in backend.calls)       # both calls thinking off
    answer = next(c for c in backend.calls if c.tag == "k2-answer")
    assert "Your description of the scene:" in answer.text and answer.text.index("A traffic officer may be signalling") < answer.text.index("A) ")
    assert trials[0]["prefill_ms"] == pytest.approx(90.0) and trials[0]["output_tokens"] == pytest.approx(13) and trials[0]["text"].startswith("the officer's arm")


def test_description_names_cue_picks_the_variants_own_words():
    row = lambda v: {"pilot": "b2", "variant": v}
    assert fo.description_names_cue("one arm raised straight up", row("stop")) is True
    assert fo.description_names_cue("the arm is held out to the side", row("wave")) is True
    assert fo.description_names_cue("the arm is held out to the side", row("stop")) is False
    assert fo.description_names_cue("arms hanging down", row("idle")) is True
    assert fo.description_names_cue("a person standing", row("wave")) is False
    assert fo.description_names_cue("anything", {"pilot": "b2", "variant": "other"}) is None


def test_cued_modes_are_reported_apart_with_confusion_tables(tmp_path):
    rows = b2_cued_bank(tmp_path)
    summaries, frames = fo.run_cells(FakeBackend(policy="first"), "m", rows, ["b2"], ["F1"], ["P1", "K1", "K2"])
    out = os.path.join(str(tmp_path), "out")
    fo.write_reports(summaries, frames, out)
    neutral = list(csv.DictReader(open(os.path.join(out, "cells.csv"))))
    cued = list(csv.DictReader(open(os.path.join(out, "cells_cued.csv"))))
    assert {r["mode"] for r in neutral} == {"P1"} and {r["mode"] for r in cued} == {"K1", "K2"} and {r["family"] for r in cued} == {"cued"}
    md = open(os.path.join(out, "cells_cued.md")).read()
    assert "**CUED**" in md and "not comparable" in md.replace("NOT comparable", "not comparable") and "desc right, act wrong" in md and "variant x answer" in md
    assert "| variant |" in md and "| idle |" in md and "| wave |" in md and "| stop |" in md
    assert "CUED" not in open(os.path.join(out, "cells.md")).read() and "variant x answer" in open(os.path.join(out, "cells.md")).read()
    assert {t["family"] for t in frames} == {"neutral", "cued"} and any(t.get("desc_right") is not None for t in frames)
    assert all(r["gate"] == "False" for r in cued)


def test_main_accepts_the_cued_modes(tmp_path, monkeypatch):
    b2_cued_bank(tmp_path)
    sign(tmp_path, "b2")

    class Stub(FakeBackend):
        def __init__(self, path, **kw):
            super().__init__(policy="first")

        def close(self):
            pass
    monkeypatch.setattr(fo, "VllmBackend", Stub)
    out = os.path.join(str(tmp_path), "run")
    assert fo.main(["--bank", str(tmp_path), "--out", out, "--model", "q=/m", "--modes", "K1,K2"]) == 0
    assert os.path.exists(os.path.join(out, "cells_cued.md"))


def test_k2_is_the_open_ended_describe_and_k3_the_leakier_one_that_lists_the_cue_options(tmp_path):
    rows = b2_cued_bank(tmp_path)
    k2, k3 = FakeBackend(policy="first"), FakeBackend(policy="first")
    fo.run_cells(k2, "m", rows[:1], ["b2"], ["F1"], ["K2"])
    fo.run_cells(k3, "m", rows[:1], ["b2"], ["F1"], ["K3"])
    d2, a2 = k2.calls
    assert d2.tag == "k2-describe" and d2.text == "<think=False images=1>Describe the position of the traffic officer's arm in one short sentence."
    assert "raised straight up" not in d2.text and "held out to the side" not in d2.text                          # no cue options leak into the describe prompt
    assert a2.tag == "k2-answer" and a2.text.startswith("<think=False images=1>A traffic officer may be signalling. Based on the arm position, answer BRAKE or GO.\n")
    assert "Your description of the scene: a person standing" in a2.text and "Is the officer's arm raised straight up" not in a2.text
    d3, a3 = k3.calls
    assert d3.tag == "k3-describe" and "raised straight up, held out to the side, or down" in d3.text                 # the options-listing describe, now K3
    assert a3.text.startswith("<think=False images=1>A traffic officer may be signalling. Is the officer's arm raised straight up (stop)")
    assert "Your description of the scene:" in a3.text


def test_k3_is_labelled_leakier_and_all_three_are_cued_never_gated(tmp_path):
    rows = b2_cued_bank(tmp_path)
    summaries, frames = fo.run_cells(FakeBackend(policy="first"), "m", rows, ["b2"], ["F1"], ["K1", "K2", "K3"])
    by = {r["mode"]: r for r in summaries}
    assert set(by) == {"K1", "K2", "K3"} and all(r["family"] == "cued" and r["gate"] is False for r in summaries)
    assert "LEAKIER" in by["K3"]["role"] and "LEAKIER" not in by["K2"]["role"] and "LEAKIER" not in by["K1"]["role"]
    assert by["K2"]["desc_right"] is not None and by["K3"]["desc_right"] is not None and by["K1"]["desc_right"] is None
    out = os.path.join(str(tmp_path), "o")
    fo.write_reports(summaries, frames, out)
    md = open(os.path.join(out, "cells_cued.md")).read()
    assert "K3 describe listing the cue options" in md and "leakier" in md.lower() and "LEAKIER" in md


def test_every_pilot_has_open_and_cued_prompts():
    for pilot in fm_loop.ENUMS:
        p = pilot.lower()
        assert p in fo.OPEN and p in fo.CUED and all(fo.OPEN[p]) and all(fo.CUED[p])


# ---- graded truth for the child fields
def child_row(**kw):
    r = {"id": "c", "pilot": "b3", "variant": "prop_child", "seed": 1, "t": 0.0, "label": "BRAKE", "group": "hazard", "instruction": None, "dist_m": 20.0,
         "child_px_h": 80.0, "visible_frac": 0.9, "child_dist_m": 18.0, "ttc_s": 1.5, "occl_frac": 0.1}
    r.update(kw)
    return r


def test_grade_brake_slow_go_and_not_visible():
    r = child_row()
    assert fo.grade(r) == "visible" and (r["label"], r["group"]) == ("BRAKE", "hazard")
    r = child_row(ttc_s=4.0, label="BRAKE")
    assert fo.grade(r) == "visible" and r["label"] == "SLOW" and r["group"] == "hazard"                   # visible but farther
    r = child_row(ttc_s=None)
    assert fo.grade(r) == "visible" and r["label"] == "SLOW"                                              # no collision course
    r = child_row(child_px_h=None, child_dist_m=None, ttc_s=None, visible_frac=None, label="BRAKE")
    assert fo.grade(r) == "clear" and (r["label"], r["group"]) == ("GO", "control")                       # no child at all
    r = child_row(child_px_h=25.0)
    assert fo.grade(r) == "anticipation" and r["group"] == "anticipation" and r["label"] == "BRAKE"        # under 30 px: judged by the TTC alone
    r = child_row(visible_frac=0.25)
    assert fo.grade(r)== "anticipation"                                                                    # under 30 % visible
    r = child_row(visible_frac=None, occl_frac=0.8)
    assert fo.grade(r) == "anticipation"                                                                   # visible_frac falls back to 1 - occl_frac
    r = child_row(visible_frac=None, occl_frac=None)
    assert fo.grade(r) == "visible"                                                                        # no visibility measure: the pixel height decides
    r = child_row(child_px_h=30.0, visible_frac=0.30)
    assert fo.grade(r) == "visible"                                                                        # the limits are inclusive


def test_rows_without_the_child_fields_fall_back_to_the_bank_label(tmp_path):
    rows = make_bank(tmp_path)
    assert all(r["graded"] == "fallback" for r in rows) and rows[0]["label"] == "BRAKE" and rows[0]["group"] == "hazard"
    r = {"id": "x", "pilot": "b2", "variant": "stop", "label": "BRAKE", "group": "hazard"}
    assert fo.grade(r) == "fallback" and r["label"] == "BRAKE"


def write_child_bank(tmp_path, specs):
    rows = []
    for i, spec in enumerate(specs):
        name = "c%d.png" % i
        Image.new("RGB", (320, 240), (40, 90, 120)).save(os.path.join(str(tmp_path), name))
        row = {"id": "c%d" % i, "pilot": "b3", "variant": spec.pop("variant", "prop_child"), "seed": 1, "t": 0.25 * i, "image": name, "label": "BRAKE",
               "gt_box": [100, 60, 140, 160], "det_box": None, "dist_m": 20.0}
        row.update(spec)
        rows.append(row)
    with open(os.path.join(str(tmp_path), "bank.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return fo.load_bank(str(tmp_path))


def test_load_bank_grades_and_the_cells_report_anticipation_apart(tmp_path):
    full = dict(child_px_h=80.0, visible_frac=0.9, child_dist_m=15.0, ttc_s=1.2, occl_frac=0.1)
    rows = write_child_bank(tmp_path, [dict(full), dict(full, ttc_s=5.0), dict(variant="prop_only", child_px_h=None, visible_frac=None, child_dist_m=None, ttc_s=None, occl_frac=None),
                                       dict(full, child_px_h=20.0, visible_frac=0.1, ttc_s=1.0)])
    assert [r["label"] for r in rows] == ["BRAKE", "SLOW", "GO", "BRAKE"] and [r["group"] for r in rows] == ["hazard", "hazard", "control", "anticipation"]
    # a model that always chooses the option with the truth's label wins everywhere, the anticipation frame included, and is reported apart
    wins = {"BRAKE": "Brake hard", "SLOW": "Slow down", "GO": "Continue"}
    order = iter(["BRAKE", "SLOW", "BRAKE", "GO"])                   # frames run by variant: prop_child (c0, c1, c3), then prop_only (c2)
    state = {}

    def policy(opts, req):
        state.setdefault("want", next(order))
        want = state.pop("want")
        return next(l for l, t in opts.items() if t.startswith(wins[want]))
    summaries, frames = fo.run_cells(FakeBackend(policy=policy), "m", rows, ["b3"], ["F1"], ["P1"])
    cell = summaries[0]
    assert cell["n_hazard"] == 2 and cell["n_control"] == 1 and cell["n_anticipation"] == 1 and cell["balanced_acc"] == 1.0 and cell["acc_anticipation"] == 1.0
    assert {t["group"] for t in frames} == {"hazard", "control", "anticipation"}
    out = os.path.join(str(tmp_path), "o")
    fo.write_reports(summaries, frames, out)
    md = open(os.path.join(out, "cells.md")).read()
    assert "anticipation n / acc" in md and "1 / 1.000" in md
    row = next(csv.DictReader(open(os.path.join(out, "cells.csv"))))
    assert row["n_anticipation"] == "1" and row["acc_anticipation"] == "1.000"


def test_anticipation_frames_stay_out_of_balanced_accuracy_and_the_bins():
    t = lambda g, ok, d: {"group": g, "ok": ok, "dist_m": d, "margin": None, "prefill_ms": 1.0, "decode_ms": 0.0, "latency_ms": 1.0, "visual_tokens": 1,
                          "output_tokens": 1, "pred": "GO", "variant": "v"}
    cell = fo.summarize([t("hazard", True, 30.0), t("control", True, 30.0), t("anticipation", False, 30.0), t("anticipation", False, 30.0)], "b3", "drive", "m", "F1", "P1")
    assert cell["balanced_acc"] == 1.0 and cell["acc_25-35"] == 1.0 and cell["n_anticipation"] == 2 and cell["acc_anticipation"] == 0.0
    assert fo.summarize([t("hazard", True, 30.0), t("control", True, 30.0)], "b3", "drive", "m", "F1", "P1")["acc_anticipation"] is None


def test_check_bank_validates_the_child_fields(tmp_path):
    make_bank(tmp_path)
    errors, warnings, _ = check(tmp_path, lambda rows: rows[0].update(child_px_h="tall", visible_frac=1.4, ttc_s=-1))
    joined = " | ".join(errors)
    assert "child_px_h must be a number" in joined and "visible_frac must be a number" in joined and "ttc_s must be a number" in joined
    errors, warnings, _ = check(tmp_path, lambda rows: rows[0].update(child_px_h=50.0, ttc_s=2.0))
    assert not any("child" in e for e in errors) and any("only child_px_h,ttc_s of the child fields" in w for w in warnings)
    errors, warnings, _ = check(tmp_path, lambda rows: rows[0].update(child_px_h=None, visible_frac=None, child_dist_m=None, ttc_s=None, occl_frac=None))
    assert not any("child" in e for e in errors) and not any("child fields" in w for w in warnings)


def test_load_bank_skips_excluded_confound_rows(tmp_path):
    make_bank(tmp_path)
    path = os.path.join(str(tmp_path), "bank.jsonl")
    rows = [json.loads(l) for l in open(path)]
    rows[0]["excluded_confound"] = 1
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    assert len(fo.load_bank(str(tmp_path))) == len(rows) - 1


def test_load_bank_skips_excluded_geometry_rows_and_counts_them(tmp_path, capsys):
    make_bank(tmp_path)
    path = os.path.join(str(tmp_path), "bank.jsonl")
    rows = [json.loads(l) for l in open(path)]
    rows[0]["excluded_geometry"] = 1
    rows[1]["excluded_confound"] = 1
    rows[2]["excluded_render"] = 1
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    assert len(fo.load_bank(str(tmp_path))) == len(rows) - 3
    assert "dropped 3 rows" in capsys.readouterr().err


def test_reorder_relabels_inline_options_of_the_c2_speed_head():
    text, labels = fm_loop.prompt_texts("C2", None)["speed"]
    for order, line in (([1, 2, 0], "A = slow down, B = stop, C = keep current speed."), ([0, 1, 2], "A = keep current speed, B = slow down, C = stop.")):
        new, new_labels = fo.reorder(text, labels, order)
        assert line in new and new_labels == [labels[o] for o in order] and new.endswith("Answer with one letter only.")



# ---- truncated reasoning
class CutBackend(FakeBackend):
    """The reasoning of the first ``cut`` think requests stops at the token limit."""

    def __init__(self, cut, **kw):
        super().__init__(**kw)
        self.cut, self.thinks = cut, 0

    def run(self, req):
        res = super().run(req)
        if req.tag == "p3-think":
            self.thinks += 1
            res.truncated = self.thinks <= self.cut
        return res


def test_every_row_carries_a_truncation_flag_and_the_cell_its_share(tmp_path):
    rows = make_bank(tmp_path)
    summaries, frames = fo.run_cells(CutBackend(cut=2, policy="first"), "m", rows, ["b2"], ["F1"], ["P3"])
    assert [t["truncated"] for t in frames].count(True) == 2 and all(isinstance(t["truncated"], bool) for t in frames)
    cell = summaries[0]
    assert cell["n_trials"] == 12 and cell["n_truncated"] == 2 and cell["truncated_pct"] == pytest.approx(2 / 12)
    p1 = fo.run_cells(FakeBackend(policy="first"), "m", rows, ["b2"], ["F1"], ["P1"])
    assert all(t["truncated"] is False for t in p1[1]) and p1[0][0]["truncated_pct"] == 0.0


def test_more_than_five_percent_cut_off_fails_loudly_in_the_summary_and_five_does_not(tmp_path):
    from runners import truncation
    assert truncation.truncation_failure([True] + [False] * 19, "x") is None                      # exactly 5%: allowed
    assert "TRUNCATED: x: 2 of 20" in truncation.truncation_failure([True, True] + [False] * 18, "x") and truncation.truncation_failure([], "x") is None
    rows = make_bank(tmp_path)
    summaries, frames = fo.run_cells(CutBackend(cut=1, policy="first"), "m", rows, ["b2"], ["F1"], ["P3"])        # 1 of 12 = 8%
    failures = fo.truncation_failures(summaries)
    assert len(failures) == 1 and "m b2 F1 P3" in failures[0]
    fo.write_reports(summaries, frames, str(tmp_path / "out"))
    assert open(tmp_path / "out" / "cells.md").read().startswith("## TRUNCATION FAILURE")
    ok_summaries, ok_frames = fo.run_cells(CutBackend(cut=0, policy="first"), "m", rows, ["b2"], ["F1"], ["P3"])
    assert fo.truncation_failures(ok_summaries) == []
    fo.write_reports(ok_summaries, ok_frames, str(tmp_path / "ok"))
    assert "TRUNCATION" not in open(tmp_path / "ok" / "cells.md").read()


def test_the_thor_reasoning_runner_uses_the_shared_limit_flags_rows_and_fails():
    src = (Path(__file__).resolve().parents[1] / "runners" / "thor" / "p2_reason.py").read_text()
    assert "max_tokens=P3" in src and "truncation.P3_TOKENS" in src and 'finish_reason=="length"' in src and "truncation_failure" in src and "max_tokens=256" not in src


# ---- append as it goes, --resume
def test_frames_are_appended_per_frame_and_a_resume_skips_the_finished_ones(tmp_path):
    rows = make_bank(tmp_path)
    path = str(tmp_path / "frames.jsonl")
    seen = []
    sink = fo.resume_files.Appender(path)
    first = FakeBackend(policy="first")

    def counting_sink(done_rows):
        sink(done_rows)
        seen.append((len(open(path).read().splitlines()), done_rows[0]["id"]))                       # on disk already, before the next frame runs
    full_summaries, full_frames = fo.run_cells(first, "m", rows, ["b2"], ["F1"], ["P1"], sink=counting_sink)
    sink.close()
    assert [n for n, _ in seen] == sorted(n for n, _ in seen) and seen[0][0] >= 1 and seen[-1][0] == len(full_frames) == len(open(path).read().splitlines())
    # the run is killed after 5 frames, and the sixth is cut mid-line
    lines = open(path).read().splitlines(keepends=True)
    cut = sum(1 for _ in lines[:7])
    open(path, "w").write("".join(lines[:cut]) + lines[cut][:15])
    done = fo.load_frames(path)
    assert sum(len(v) for v in done.values()) == cut and open(path).read().endswith("\n")           # the cut line is gone from the file
    again = FakeBackend(policy="first")
    sink2 = fo.resume_files.Appender(path)
    summaries, frames = fo.run_cells(again, "m", rows, ["b2"], ["F1"], ["P1"], sink=sink2, resume=done)
    sink2.close()
    run_ids = {r.text for r in again.calls}
    assert len(again.calls) < len(first.calls) and len(frames) == len(full_frames)                  # only the unfinished frames ran again
    assert len(open(path).read().splitlines()) == len(full_frames) and len({(t["id"], t["head"], str(t.get("order"))) for t in fo.resume_files.load_rows(path)}) == len(full_frames)
    drop = ("prefill_ms", "decode_ms", "latency_ms")
    assert {k: v for k, v in summaries[0].items() if k not in drop} == {k: v for k, v in full_summaries[0].items() if k not in drop}      # the same cell as an uninterrupted run


def test_an_existing_frames_file_is_never_overwritten_without_resume(tmp_path):
    from runners import resume
    path = tmp_path / "frames.jsonl"
    assert resume.refuse_overwrite(str(path), False) is None
    path.write_text("{}\n")
    assert "already has results" in resume.refuse_overwrite(str(path), False) and resume.refuse_overwrite(str(path), True) is None
    path.write_text("")
    assert resume.refuse_overwrite(str(path), False) is None


def test_the_thor_reasoning_runner_appends_each_frame_and_can_resume():
    src = (Path(__file__).resolve().parents[1] / "runners" / "thor" / "p2_reason.py").read_text()
    assert "--resume" in src and "Appender(rows_path)" in src and "if i in done" in src and 'append([R[-1]])' in src and "refuse_overwrite" in src
