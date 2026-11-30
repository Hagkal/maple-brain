"""hud.find_mob_bars on msc-trainer frames (native 1366x768; labels.json checked by eye). Full frames for the leafy
maps, crops (pasted back where they were cut from) for the bars. sessions_truth.json: every real bar on the 319
labeled frames of the four msc-trainer sessions + 5 live snaps, for re-measuring against the frames."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception import hud

FX = Path(__file__).parent / "fixtures" / "mob_bars"
LABELS = json.loads((FX / "labels.json").read_text())


def frame(lab):
    f = np.zeros((768, 1366, 3), np.uint8)
    crop = cv2.imread(str(FX / lab["file"]))
    x, y = lab["offset"]
    f[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return f


@pytest.mark.parametrize("lab", LABELS, ids=[lab["file"][:-4] for lab in LABELS])
def test_exactly_the_labeled_bars(lab):
    assert sorted(hud.find_mob_bars(frame(lab))) == sorted(tuple(b) for b in lab["bars"])


def test_leaves_are_green_candidates_but_no_bars():
    """The leaves pass the colour and size test by the hundred; only the bar's frame tells them apart."""
    lab = next(lab for lab in LABELS if lab["file"] == "field_ellinia_leaves.png")
    f = frame(lab)
    assert len(hud.find_mob_bars(f)) == 1
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] >= 55) & (hsv[..., 0] <= 65) & (hsv[..., 1] > 235) & (hsv[..., 2] > 180)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(green & hud.ui_mask(f.shape))
    assert sum(1 for i in range(1, n) if 2 <= st[i][3] <= 4 and 3 <= st[i][2] <= 70) > 200


def test_a_bar_with_half_its_frame_covered_is_still_a_bar():
    """A damage number over the bar's left half: the median over its columns still sees the frame."""
    lab = next(lab for lab in LABELS if lab["file"] == "dungeon_bar.png")
    f = frame(lab)
    x, y, w, h = lab["bars"][0]
    f[y - 8:y, x:x + w // 2 - 1] = (0, 140, 255)                      # over the frame, above and below
    f[y + h:y + h + 8, x:x + w // 2 - 1] = (0, 140, 255)
    assert hud.find_mob_bars(f) == [tuple(lab["bars"][0])]


def test_green_without_the_frame_is_no_bar():
    f = np.zeros((768, 1366, 3), np.uint8)
    f[400:403, 600:630] = (3, 255, 0)
    assert hud.find_mob_bars(f) == []
    f[397, 598:632] = f[406, 598:632] = 255           # white rows with nothing dark around: still no frame
    f[399, 598:632] = f[404, 598:632] = 255
    assert hud.find_mob_bars(f) == []


def test_precomputed_hsv_gives_the_same_bars():
    for lab in LABELS:
        f = frame(lab)
        assert hud.find_mob_bars(f, hsv=cv2.cvtColor(f, cv2.COLOR_BGR2HSV)) == hud.find_mob_bars(f)
