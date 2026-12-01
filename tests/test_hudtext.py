"""HUD level and EXP % readers (maplebrain/perception/hudtext.py) on crops of recorded Mac frames.

tests/fixtures/hudtext/: native 1366x768 crops (y 736-759, x 300-879) cut by tools/hudtext/cut_fixtures.py from
msc-trainer's sessions - the lossless 2026-11-28 session (level 18) and lossy video (9, 11, 12, across an 11 -> 12
level-up) - with the level read by eye and exp_pct from the session labels or by eye (labels.json), plus perturbed
copies (blob on a glyph, JPEG q60, 0.9x rescale, 1 px shift) that must read right or abstain.
"""
import json
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception import hud, hudtext

FIX = Path(__file__).parent / "fixtures"
HUDTEXT = FIX / "hudtext"
LABELS = json.loads((HUDTEXT / "labels.json").read_text())
CLEAN = [n for n, lab in LABELS.items() if "perturbed" not in lab]
PERTURBED = [n for n, lab in LABELS.items() if "perturbed" in lab]
DIMMED = {"003031_f000064010.png", "003031_f000318005.png"}    # the map-change fade: may abstain, never misread


def frame_of(name: str) -> np.ndarray:
    crop = cv2.imread(str(HUDTEXT / name))
    f = np.zeros((768, 1366, 3), np.uint8)
    f[736:736 + crop.shape[0], 300:300 + crop.shape[1]] = crop
    return f


def test_reading_has_the_shared_fields():
    """hud.py gets an identical Reading in a sibling change; keep the fields the same so the two can merge."""
    assert [f.name for f in fields(hudtext.Reading)] == ["value", "score", "margin", "why"]


@pytest.mark.parametrize("name", CLEAN)
def test_reads_every_labelled_fixture(name):
    lab, f = LABELS[name], frame_of(name)
    lv, pct = hudtext.read_level(f), hudtext.read_exp_pct(f)
    if name in DIMMED:
        assert lv.value in (None, lab["level"]) and pct.value in (None, lab["exp_pct"])
    else:
        assert lv.value == lab["level"], lv
        assert pct.value == lab["exp_pct"], pct


@pytest.mark.parametrize("name", PERTURBED)
def test_perturbed_reads_right_or_abstains(name):
    lab, f = LABELS[name], frame_of(name)
    assert hudtext.read_level(f).value in (None, lab["level"])
    assert hudtext.read_exp_pct(f).value in (None, lab["exp_pct"])


def test_a_1px_shift_and_a_blob_off_the_level_digits_still_read():
    """Not just abstaining: a 1 px shift keeps both readings; the level survives a blob on the % and vice versa."""
    f = frame_of("perturbed/170219_f002814000_shift1.png")
    assert (hudtext.read_level(f).value, hudtext.read_exp_pct(f).value) == (12, 0.34)
    assert hudtext.read_level(frame_of("perturbed/003031_f000000000_blob_pct.png")).value == 18
    assert hudtext.read_exp_pct(frame_of("perturbed/003031_f000000000_blob_level.png")).value == 70.87


def test_rescaled_hud_abstains():
    """0.9x: the boxes no longer fill a whole number of 12 px cells, the brackets no 'd.dd%' layout."""
    for base in ("003031_f000000000", "170219_f002814000", "144603_f000000000"):
        f = frame_of(f"perturbed/{base}_scale090.png")
        assert hudtext.read_level(f).value is None and hudtext.read_exp_pct(f).value is None


def test_level_up_across_two_frames():
    """2026-11-27 17-02-19: f002812000 is the last frame at level 11 (99.36 %), f002814000 the first at 12 (0.34 %)."""
    before, after = frame_of("170219_f002812000.png"), frame_of("170219_f002814000.png")
    assert (hudtext.read_level(before).value, hudtext.read_exp_pct(before).value) == (11, 99.36)
    assert (hudtext.read_level(after).value, hudtext.read_exp_pct(after).value) == (12, 0.34)


def test_no_hud_abstains_with_a_reason():
    black = np.zeros((768, 1366, 3), np.uint8)
    lv, pct = hudtext.read_level(black), hudtext.read_exp_pct(black)
    assert lv.value is None and pct.value is None and lv.why and pct.why


def test_windows_fixtures_never_misread_the_level():
    """The older Windows frames (rescaled by the capture, mostly JPEG) show digits 0-6 and 9: right or abstain."""
    spec = json.loads((HUDTEXT / "windows_levels.json").read_text())
    reads = wrong = 0
    for pat, level in spec.items():
        if pat.startswith("_"):
            continue
        for p in sorted(FIX.glob(pat)):
            im = cv2.imread(str(p))
            if im is None or im.shape[:2] != (768, 1366):
                continue
            v = hudtext.read_level(im).value
            reads += v is not None
            wrong += v is not None and v != level
    # 27 of 82 read on 2026-11-29; 24 since the 1, 8 and 9 templates come from lossless frames only (2026-11-30):
    # three blurry JPEG '2's now lead their runner-up by 0.48 < 0.5 and abstain. The blurriest JPEGs abstain.
    assert wrong == 0 and reads >= 24


def _level_frame(cells: list[str]) -> np.ndarray:
    """The live Lv 19 fixture with its two level boxes repainted: each cell an 11x11 '#' (white) / ' ' picture."""
    f = frame_of("live_195150_lv19.png").copy()
    y = hudtext.LV_ROWS[0] + 1
    for x, rows in zip((329, 341), cells):
        box = f[y:y + 11, x:x + 11]
        bg = box[0, 0].copy()
        box[:] = bg
        box[np.array([[ch == "#" for ch in r] for r in rows])] = 255
    return f


SEVEN = ["           ", "           ", "  #######  ", "       ##  ", "      ##   ", "     ##    ", "     ##    ",
         "    ##     ", "    ##     ", "           ", "           "]


def test_a_drawn_seven_reads():
    """No recorded frame shows a '7': its template is drawn (tools/hudtext/make_templates.py DRAWN). Painted into a
    lossless frame it reads; the 1 and 9 of the same frame still read."""
    one = [r for r in (hudtext.level_cell(frame_of("live_195150_lv19.png"), 329) > 128)]
    one = ["".join("#" if v else " " for v in r) for r in one]
    assert hudtext.read_level(_level_frame([one, SEVEN])).value == 17
    assert hudtext.read_level(_level_frame([SEVEN, SEVEN])).value == 77


def test_the_online_seventy_seven_never_misreads():
    """The screenshot the 7 was fitted to (rescaled 1280x720 -> 1366x768, compressed): too blurred to pass the gates
    as a whole, like the blurriest Windows fixtures; it must not read as anything but 77."""
    crop = cv2.imread(str(HUDTEXT / "online_lv77_rescaled.png"))
    f = np.zeros((768, 1366, 3), np.uint8)
    f[736:760, 300:360] = crop
    assert hudtext.read_level(f).value in (None, 77)


def test_a_digit_without_a_template_abstains(monkeypatch):
    """A digit with neither a frame nor a drawing abstains. Stand-in: take the '9' template away and read a
    level-9 frame."""
    t = dict(hudtext._templates())
    lv = t["level"].copy()
    lv[9] = np.nan
    t.update(level=lv, level_sep=hudtext._separation(lv))
    monkeypatch.setattr(hudtext, "_tpl", t)
    assert hudtext.read_level(frame_of("144603_f000000000.png")).value is None


def test_off_centre_level_boxes_abstain():
    f = frame_of("003031_f000000000.png")
    shifted = np.zeros_like(f)
    shifted[:, 3:] = f[:, :-3]                      # 3 px: the boxes are no longer centred under "LV."
    assert hudtext.read_level(shifted).value is None


@pytest.mark.parametrize("name", ["003031_f000000000.png", "170219_f002640000.png", "144603_f000000000.png"])
def test_blob_sweep_never_misreads_the_level(name):
    """A 1-2 px dot (grey, dark or white) anywhere on the level boxes: the right level or nothing."""
    f, truth = frame_of(name), LABELS[name]["level"]
    for colour in ((90, 90, 90), (30, 30, 30), (255, 255, 255)):
        for r in (1, 2):
            for y in range(745, 756):
                for x in range(328, 353):
                    g = f.copy()
                    cv2.circle(g, (x, y), r, colour, -1)
                    assert hudtext.read_level(g).value in (None, truth), (x, y, r, colour)


@pytest.mark.parametrize("name", ["003031_f000414006.png", "170219_f002640000.png"])
def test_blob_sweep_on_the_pct(name):
    """White dots and 2 px grey dots on the % text: the right value or nothing - except where a dot hides exactly
    the one pixel that turns an '8' into a '3' (the known limit, hudtext's docstring), which is listed here."""
    f, truth = frame_of(name), LABELS[name]["exp_pct"]
    wrong = []
    for colour, r in (((255, 255, 255), 1), ((255, 255, 255), 2), ((90, 90, 90), 2)):
        for y in range(739, 748):
            for x in range(750, 860):
                g = f.copy()
                cv2.circle(g, (x, y), r, colour, -1)
                v = hudtext.read_exp_pct(g).value
                if v not in (None, truth):
                    wrong.append((x, y, r, v))
    def eight_to_three(v):
        a, b = f"{truth:.2f}", f"{v:.2f}"
        return len(a) == len(b) and [(p, q) for p, q in zip(a, b) if p != q] == [("8", "3")]
    eights_to_threes = [w for w in wrong if eight_to_three(w[3])]
    assert len(wrong) == len(eights_to_threes) <= 4, wrong


def test_exp_pct_agrees_with_the_points_on_every_fixture():
    """Within a level, points / % is the EXP to the next level: 13,716 at 18, 2,360 at 11, 3,216 at 12, 1,242 at 9
    (tools/hudtext/measure.py, every frame of 4 sessions); 16,679 at 19 (9,954 at 59.68 %, the live mirror frame).
    The fixtures agree to the % shown (2 decimals)."""
    needed = {18: 13716, 11: 2360, 12: 3216, 9: 1242, 19: 16679}
    for name in CLEAN:
        f = frame_of(name)
        lv, pct, pts = hudtext.read_level(f).value, hudtext.read_exp_pct(f).value, hud.exp_points(f)
        if None in (lv, pct, pts):
            continue
        assert abs(pts / needed[lv] * 100 - pct) < 0.0151, (name, pts, pct)
