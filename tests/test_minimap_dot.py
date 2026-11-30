"""hud.minimap_dot on lossless Mac frames (msc-trainer session 2026-11-28_2026-11-29-00-30-31 and a live snap), each a
crop of the screen's top-left 330x210 (the minimap sits there, so frame coordinates are unchanged). Labels
(labels.json) checked by eye. sessions_truth.json: the dot of all 319 labeled frames of the four msc-trainer
sessions + 5 live snaps, relative to MINIMAP_BOX (null: no dot inside it), for re-measuring against the frames."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception import hud

FX = Path(__file__).parent / "fixtures" / "minimap_dot"
LABELS = json.loads((FX / "labels.json").read_text())


def frame(name):
    f = np.zeros((768, 1366, 3), np.uint8)
    crop = cv2.imread(str(FX / name))
    f[:crop.shape[0], :crop.shape[1]] = crop
    return f


@pytest.mark.parametrize("lab", LABELS, ids=[lab["file"][:-4] for lab in LABELS])
def test_dot_matches_the_label_or_abstains_where_there_is_none(lab):
    got = hud.minimap_dot(frame(lab["file"]))
    if lab["dot"] is None:
        assert got is None
    else:
        assert got is not None and got == pytest.approx(tuple(lab["dot"]), abs=0.5)


def test_a_dot_past_the_box_edge_is_read_whole_in_a_wider_box():
    """The old reader returned the clipped half's centroid (204.67: 1.8 px off); now: none, or the whole dot."""
    f = frame("line1_edge.png")
    assert hud.minimap_dot(f) is None
    assert hud.minimap_dot(f, (4, 66, 300, 186)) == pytest.approx((206.5, 40.5))


def test_yellow_world_pixels_beside_a_narrow_minimap_are_no_second_dot():
    """The Forest of Wisdom's minimap ends at x ~180; the box runs on into the world, where a slime's eye is yellow."""
    f = frame("wisdom_slime_eye.png")
    assert hud.minimap_dot(f) == pytest.approx((74.5, 55.5))
    f[66:186, 4:150] = 0                               # without our dot, the eye alone is still no dot
    assert hud.minimap_dot(f) is None


def test_a_lone_bright_yellow_square_is_not_a_dot():
    f = np.zeros((768, 1366, 3), np.uint8)
    f[100:106, 50:56] = (0, 220, 255)                  # the dot's colour, but no round shape and no outline
    assert hud.minimap_dot(f) is None
