

def test_exp_points_reads_every_labelled_hud_number():
    """perion6: the EXP bar moves 1 px per ~15 points (a Stump gives ~3) - 16 EXP gains in 3 min, 5 'kills'.
    The HUD text 'EXP. 885 [51.57%]' is exact: 36 labelled numbers from recorded frames (every digit)."""
    import numpy as np
    from pathlib import Path
    from maplebrain.perception import hud
    d = np.load(Path(__file__).parent / "fixtures" / "exp_points.npz")
    x0, y0 = hud.EXP_TEXT
    for strip, label in zip(d["strips"], d["labels"]):
        frame = np.zeros((768, 1366, 3), np.uint8)
        frame[y0 - 2:y0 + 9, x0 - 4:x0 + 50] = strip
        assert hud.exp_points(frame) == int(label)


def test_exp_points_is_none_without_the_hud_text():
    import numpy as np
    from maplebrain.perception import hud
    assert hud.exp_points(np.zeros((768, 1366, 3), np.uint8)) is None


def test_exp_points_reads_thousands_with_a_comma():
    """perion7: from 1,000 the HUD writes 'EXP. 1,012 [58.97%]' - the old reader saw nothing past 996, so 14 of
    our kills were logged as 'killed by someone else'. The ',' takes 5 px; labels checked by eye (1,012 / 1,052)."""
    import numpy as np
    from pathlib import Path
    from maplebrain.perception import hud
    d = np.load(Path(__file__).parent / "fixtures" / "exp_points_comma.npz")
    x0, y0 = hud.EXP_TEXT
    for strip, label in zip(d["strips"], d["labels"]):
        frame = np.zeros((768, 1366, 3), np.uint8)
        frame[y0 - 2:y0 + 9, x0 - 4:x0 + 64] = strip
        assert hud.exp_points(frame) == int(label)


def test_minimap_dot_with_party_members_on_the_map():
    """rain1 (2026-11-02, in a party): the party members' orange minimap dots leak 2-5 px of 'yellow' - the
    'exactly one dot' rule saw two and the bot had no minimap position for the whole 3-min run. Ours is 16-24 px."""
    import cv2
    import numpy as np
    from pathlib import Path
    from maplebrain.perception import hud
    frame = np.zeros((768, 1366, 3), np.uint8)
    frame[40:200, 0:260] = cv2.imread(str(Path(__file__).parent / "fixtures" / "minimap_party_rain.png"))
    dot = hud.minimap_dot(frame)
    assert dot is not None and abs(dot[0] - 94.4) < 1 and abs(dot[1] - 38.4) < 1


def test_minimap_dot_ignores_a_party_dots_yellowish_rim_in_a_raw_frame():
    """rain2 live (raw frames, not JPEG): the party members' orange dots (hue 18-19) have rims up to hue ~20-22 big
    enough to pass as a 2nd 'dot' -> only 23 of 1903 ticks had a position. Ours is hue 26-28."""
    import cv2
    import numpy as np
    from maplebrain.perception import hud
    hsv = np.zeros((768, 1366, 3), np.uint8)
    hsv[:, :] = (110, 200, 90)                                         # dark blue minimap background
    cv2.circle(hsv, (100, 100), 3, (21, 230, 240), -1)                 # party dot: yellowish rim (raw frame)
    cv2.circle(hsv, (100, 100), 1, (18, 240, 250), -1)                 # ...orange core
    for y, row in enumerate(hud._DOT):                                  # us: the game's sprite (hud._DOT)
        for x, c in enumerate(row):
            if c != ".":
                hsv[96 + y, 56 + x] = {"Y": (27, 222, 255), "y": (30, 197, 153), "#": (0, 0, 51)}[c]
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    dot = hud.minimap_dot(frame)
    assert dot is not None and abs(dot[0] - (60 - hud.MINIMAP_BOX[0])) < 1


# ---------------------------------------------------------------- HUD numbers: match the truth or abstain
# Status-bar crops of lossless Mac frames (tests/fixtures/hud, labels.json), pasted back into a blank 1366x768
# frame where they were cut from, then damaged the ways the HUD gets damaged: something over a glyph, JPEG,
# a rescaled capture, a 1 px offset. Every reader must give the truth or None, never another number.
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception import hud

HUD_DIR = Path(__file__).parent / "fixtures" / "hud"


def hud_crops():
    meta = json.loads((HUD_DIR / "labels.json").read_text())
    return meta["origin"], [(name, cv2.imread(str(HUD_DIR / f"{name}.png")), truth)
                            for name, truth in meta["crops"].items()]


def paste(crop, origin, dy=0):
    frame = np.zeros((768, 1366, 3), np.uint8)
    (ox, oy), (h, w) = origin, crop.shape[:2]
    frame[oy + dy:oy + dy + h, ox:ox + w] = crop
    return frame


def readings(frame):
    return hud.read_pair(frame, hud.HP_TEXT), hud.read_pair(frame, hud.MP_TEXT), hud.exp_points(frame)


def truths(t):
    return tuple(t["hp"]), tuple(t["mp"]), t["exp"]


def glyph_cells(crop, origin, truth):
    """{(where, which): frame x} of the cells to cover: the first digit, a middle digit and the '/' of HP and MP,
    the first and a middle digit of EXP."""
    f = paste(crop, origin)
    out = {}
    for name, span in (("hp", hud.HP_TEXT), ("mp", hud.MP_TEXT), ("exp", None)):
        if span:
            x = hud._brackets(f, *span)[0][0] + hud.OPEN_PAD
            text = "{:,}/{:,}".format(*truth[name])
        else:
            x, text = hud.EXP_TEXT[0], f"{truth[name]:,}"
        xs = []
        for ch in text:
            xs.append((ch, x))
            x += hud.EXP_COMMA if ch == "," else hud.EXP_CELL
        digits = [(i, x) for i, (ch, x) in enumerate(xs) if ch.isdigit()]
        out[(name, "first")] = digits[0][1]
        out[(name, "middle")] = min(digits, key=lambda d: abs(d[0] - len(xs) // 2))[1]
        if span:
            out[(name, "slash")] = next(x for ch, x in xs if ch == "/")
    return out


def damaged(crop, origin, truth):
    """(label, frame) of every damaged copy of a crop."""
    ox, oy = origin
    y = hud.NUM_Y - oy
    for (name, which), fx in glyph_cells(crop, origin, truth).items():
        x = fx - ox
        for colour in ("erase", "ink"):
            c = crop.copy()
            if colour == "erase":              # the bar's own colour, row by row (a glyph cell's 6th column is blank)
                c[y:y + 7, x:x + 5] = c[y:y + 7, x + 5:x + 6]
            else:
                c[y:y + 7, x:x + 5] = 255
            yield f"{colour} 5x7 on {name} {which}", paste(c, origin)
    ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 60])
    yield "jpeg 60", paste(cv2.imdecode(jpg, cv2.IMREAD_COLOR), origin)
    for s in (0.9, 1.1):
        yield f"rescaled {s}x", paste(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR), origin)
    for dy in (-1, 1):
        yield f"shifted {dy:+d} px", paste(crop, origin, dy)


def test_hud_crops_read_their_labels():
    origin, crops = hud_crops()
    for name, crop, truth in crops:
        assert readings(paste(crop, origin)) == truths(truth), name


def test_damaged_hud_crops_read_the_truth_or_nothing():
    """The review's cases: an erased first digit read 630/630 as 30/630 (a cell blank on top passed as a comma),
    a 0.9x capture read EXP 12,462 as 12,482 (6 vs 8 at 0.88 with no margin asked)."""
    origin, crops = hud_crops()
    wrong = []
    for name, crop, truth in crops:
        for label, frame in damaged(crop, origin, truth):
            for got, want, what in zip(readings(frame), truths(truth), ("hp", "mp", "exp")):
                if got is not None and got != want:
                    wrong.append(f"{name} {label}: {what} {got} != {want}")
    assert not wrong, "\n".join(wrong)


def test_an_erased_first_digit_is_not_a_comma():
    origin, crops = hud_crops()
    name, crop, truth = next(c for c in crops if c[0] == "f000068005")          # HP [630/630]
    x = glyph_cells(crop, origin, truth)[("hp", "first")] - origin[0]
    y = hud.NUM_Y - origin[1]
    crop = crop.copy()
    crop[y:y + 7, x:x + 5] = crop[y:y + 7, x + 5:x + 6]
    r = hud.read_pair_reading(paste(crop, origin), hud.HP_TEXT)
    assert r.value is None and r.why != "ok"


def test_reading_api():
    origin, crops = hud_crops()
    name, crop, truth = crops[0]
    f = paste(crop, origin)
    r = hud.read_pair_reading(f, hud.HP_TEXT)
    assert isinstance(r, hud.Reading) and r.value == tuple(truth["hp"]) and r.why == "ok"
    assert r.score >= hud.MIN_SCORE and r.margin >= hud.MIN_MARGIN
    e = hud.exp_points_reading(f)
    assert e.value == truth["exp"] and e.why == "ok"
    blank = np.zeros((768, 1366, 3), np.uint8)
    for r in (hud.read_pair_reading(blank, hud.MP_TEXT), hud.exp_points_reading(blank)):
        assert r.value is None and r.why != "ok"


def test_number_layouts_put_commas_at_thousands_only():
    assert hud._number(3) == ["d"] * 3
    assert hud._number(4) == ["d", ",", "d", "d", "d"]
    assert hud._number(7) == ["d", ",", "d", "d", "d", ",", "d", "d", "d"]
    assert hud._width(hud._number(5)) == 35                                   # "10,451": 5 x 6 + 5


def test_ui_layout_mac_leaves_the_area_above_the_chat_line_as_world():
    from maplebrain.perception import hud
    try:
        assert hud.ui_mask((768, 1366))[650, 500] == 0          # upstream (Windows) chat box
        hud.set_ui_layout("mac")
        assert hud.ui_mask((768, 1366))[650, 500] == 1          # Mac: the chat line starts at y~700
        assert hud.ui_mask((768, 1366))[740, 500] == 0          # the status bar is UI on both
        with pytest.raises(ValueError):
            hud.set_ui_layout("linux")
    finally:
        hud.set_ui_layout("windows")
