"""tags.find_tags on lossless msc-trainer frames (session 2026-11-28 and live mirror snaps): crops pasted back where
they were cut (labels.json, checked by eye). The JPEG frames of tests/test_drops.py cover lossy captures."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception import hud
from maplebrain.perception.tags import find_tag_boxes, find_tags

FX = Path(__file__).parent / "fixtures" / "tags"
LABELS = json.loads((FX / "labels.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def mac_layout():
    hud.set_ui_layout("mac")
    yield
    hud.set_ui_layout("windows")


def frame(lab):
    f = np.zeros((768, 1366, 3), np.uint8)
    crop = cv2.imread(str(FX / lab["file"]))
    x, y = lab["offset"]
    f[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return f


def near(a, b, tol=1):
    return all(abs(u - v) <= tol for u, v in zip(a, b))


@pytest.mark.parametrize("lab", LABELS, ids=[lab["file"][:-4] for lab in LABELS])
def test_the_labeled_tags_and_nothing_else(lab):
    got = find_tags(frame(lab))
    want = [tuple(t) for t in lab["tags"]]
    assert len(got) == len(want), got
    for w in want:
        assert any(near(g, w) for g in got), (w, got)


def test_overlapping_tags_are_two_boxes_marked_overlapped():
    lab = next(lab for lab in LABELS if lab["file"] == "kerning_overlap.png")
    tags = [t for t in find_tag_boxes(frame(lab)) if t.box[0] < 800]
    assert len(tags) == 2 and all(t.overlapped and t.how == "edges" for t in tags)
    (a, b) = sorted(t.box for t in tags)
    assert a[0] < b[0] < a[0] + a[2] < b[0] + b[2]                   # they overlap, neither holds the other


def test_rows_band_and_precomputed_hsv_give_the_same_tags():
    lab = next(lab for lab in LABELS if lab["file"] == "sleepywood_live_snap.png")
    f = frame(lab)
    whole = find_tags(f)
    assert find_tags(f, hsv=cv2.cvtColor(f, cv2.COLOR_BGR2HSV)) == whole
    assert find_tags(f, rows=(500, 600)) == whole
    assert find_tags(f, rows=(500, 600), hsv=cv2.cvtColor(f, cv2.COLOR_BGR2HSV)) == whole


def test_white_letters_without_a_darkened_box_are_no_tag():
    f = np.full((768, 1366, 3), 150, np.uint8)
    cv2.putText(f, "Kagai", (600, 400), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
    assert find_tags(f) == []


def test_tag_body_unchanged_and_takes_a_box():
    from maplebrain.perception.tags import tag_body
    assert tag_body((100, 200, 40, 16)) == (77, 70, 86, 146)
