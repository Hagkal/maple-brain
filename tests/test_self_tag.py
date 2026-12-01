"""Our own name tag, per character (CV review 2026-11-29 #10), and the camouflage flag (#4) on our Mac frames.

Fixtures in tests/fixtures/kagai/ come from msc-trainer's lossless session 2026-11-28_2026-11-29-00-30-31 (Mac
Retina 2x, brought to native 1366x768 by game_picture). Our character there is Kagai (Rogue, Lv 18), with a
Brown Puppy pet whose tag is often drawn against ours. Crops are named <what>_<frame>_at_<x0>_<y0>.png.
"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.config import Config
from maplebrain.perception.selfpos import (SelfTagMissing, cut_self_tag, find_self, load_self_tag, self_tag_info,
                                           tag_box_under)
from maplebrain.perception.sprites import SpriteDetector

ROOT = Path(__file__).resolve().parents[1]
FX = Path(__file__).parent / "fixtures"
KG = FX / "kagai"
MCW = ROOT / "assets" / "mcw"
FIELD = 10002010            # The Field South of Ellinia: Stump, Slime, Dark Stump, Green Mushroom


def img(p):
    f = cv2.imread(str(p))
    assert f is not None, p
    return f


@pytest.fixture(scope="module")
def kagai():
    return load_self_tag("Kagai")


# ---------------------------------------------------------------- loading: per character, or refuse
def test_no_template_for_a_character_refuses_to_start(tmp_path):
    with pytest.raises(SelfTagMissing, match="make_self_tag.py"):
        load_self_tag("Nobody", root=tmp_path)
    with pytest.raises(SelfTagMissing):
        load_self_tag("")


def test_find_self_without_a_template_says_so():
    with pytest.raises(ValueError, match="load_self_tag"):
        find_self(img(KG / "line1_f000200008.png"), None)


def test_kagai_template_carries_where_it_came_from(kagai):
    info = self_tag_info("Kagai")
    assert info["frame"].endswith("f000200008.png") and info["box"] == [749, 580, 36, 17]
    assert kagai.shape == (17, 36)


# ---------------------------------------------------------------- finding it
@pytest.mark.parametrize("name, xy", [
    ("line1_f000200008.png", (749, 580)),     # the frame it was cut from
    ("field_f000538005.png", (682, 441)),     # the pet's "Brown P" tag drawn against ours, green forest
])
def test_finds_kagai_on_full_frames(kagai, name, xy):
    me = find_self(img(KG / name), kagai)
    assert me is not None and abs(me[0] - xy[0]) <= 2 and abs(me[1] - xy[1]) <= 2


@pytest.mark.parametrize("name, xy", [
    ("low_pet_f000422003_at_340_561.png", (100, 80)),       # low on screen: upstream's chat-box mask blanks it
    ("pet_overlap_f000396011_at_423_549.png", (100, 80)),   # "Brown PuppKagai"
    ("cursor_over_f000000000_at_537_468.png", (100, 80)),   # the mouse pointer over the tag (0.72)
])
def test_finds_kagai_on_crops(kagai, name, xy):
    f = img(KG / name)
    me = find_self(f, kagai, ui=np.ones(f.shape[:2], np.uint8), edges=False)
    assert me is not None and abs(me[0] - xy[0]) <= 2 and abs(me[1] - xy[1]) <= 2


def test_upstream_template_never_finds_us():
    """The review's re-probe: the original author's JenkinsJob tag found Kagai on 0 of 22 Mac frames."""
    old = np.load(ROOT / "assets" / "self_tag_gray.npy")
    for name in ("line1_f000200008.png", "field_f000538005.png"):
        assert find_self(img(KG / name), old) is None


def test_other_players_tags_are_not_us(kagai):
    """AngelAnarchy stands right under us on f000538005: searching near them finds us or nothing."""
    f = img(KG / "field_f000538005.png")
    r = find_self(f, kagai, near=(672, 528), radius=60, min_score=0.64)
    assert r is None or (abs(r[0] - 682) <= 2 and abs(r[1] - 441) <= 2)


# ---------------------------------------------------------------- cutting one (tools/make_self_tag.py)
def test_tag_under_a_point_is_the_labelled_box():
    f = img(KG / "line1_f000200008.png")
    assert tag_box_under(f, (766, 560)) == (749, 580, 36, 17)
    assert np.array_equal(cut_self_tag(f, (749, 580, 36, 17)), load_self_tag("Kagai"))


def test_make_self_tag_tool_writes_template_and_provenance(tmp_path):
    spec = importlib.util.spec_from_file_location("make_self_tag", ROOT / "tools" / "make_self_tag.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    frame = KG / "line1_f000200008.png"
    assert tool.main(["--frame", str(frame), "--name", "Kagai", "--point", "766,560", "--out", str(tmp_path)]) == 0
    assert np.array_equal(np.load(tmp_path / "Kagai.npy"), load_self_tag("Kagai"))
    meta = json.loads((tmp_path / "Kagai.json").read_text())
    assert meta["box"] == [749, 580, 36, 17] and meta["frame"] == str(frame.resolve())
    assert tool.main(["--frame", str(frame), "--name", "Kagai", "--box", "749,580,36,17",
                      "--out", str(tmp_path)]) == 1              # exists: no silent overwrite
    big = np.zeros((2 * 768 + 56, 2 * 1366, 3), np.uint8)       # a Mac Retina frame: 2x + a 56 px title bar
    big[56:] = cv2.resize(img(frame), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    assert np.array_equal(tool.game_picture(big), img(frame))


# ---------------------------------------------------------------- camouflage (#4)
def test_tree_trunks_on_the_field_are_never_slimes():
    """f000538005 (The Field South of Ellinia): Slime's green covers 29 % of the band, so Slime is scanned by shape;
    trunk bulges peaked at 0.719 there and every scan peak >= 0.65 counted. A colour blob on a trunk matched 0.650.
    Must not detect: no mob is in this band (by eye: Kagai, the pet, AngelAnarchy, Estelle; no monster)."""
    f = img(KG / "field_f000538005.png")
    d = SpriteDetector.for_map(FIELD, MCW, min_score=Config().perception.sprite_score)
    above = int(Config().zones.climb_max + d.max_h + 5)      # the perceiver's band (perceiver.py observe)
    for i in range(d.camo_frames + 5):               # before and after the flag sets (0.7 s in a row at 20 a second)
        assert d.find(f, 441, below=80, above=above, now=i / 20) == [], i
    assert any(m.name == "Slime" and m.mob_id in d.camo_ids for m in d.mobs)   # it was scanned, and found nothing


def _band(share, w=200, h=40):
    """An HSV band with `share` of its pixels in a mob's signature hue (60 = green), the rest grey."""
    hsv = np.zeros((h, w, 3), np.uint8)
    hsv[..., 2] = 128
    n = int(round(share * w * h))
    hsv.reshape(-1, 3)[:n] = (60, 200, 200)
    return hsv


@pytest.fixture
def slime_det():
    """(camouflaged(share) at 20 calls a second, the slime). camo_frames=3 / camo_clear_frames=4: 0.1 s / 0.15 s."""
    d = SpriteDetector.for_map(FIELD, MCW, camo_frames=3, camo_clear_frames=4)
    slime = next(m for m in d.mobs if m.name == "Slime")
    n = iter(range(10 ** 6))
    return lambda share: d.camouflaged(_band(share), slime, now=next(n) / 20)


def test_camouflage_needs_frames_in_a_row(slime_det):
    cam = slime_det
    for share in (0.4, 0.4, 0.05, 0.4, 0.4, 0.05):           # 4 high frames, never 3 in a row
        assert not cam(share)
    assert [cam(0.4) for _ in range(3)] == [False, False, True]


def test_camouflage_holds_in_between_and_decays_when_the_colour_is_gone(slime_det):
    cam = slime_det
    for _ in range(3):
        cam(0.4)
    assert all(cam(0.18) for _ in range(50))                 # half sky on a slope: held
    assert [cam(0.05) for _ in range(4)] == [True, True, True, False]
    assert not cam(0.18)                                     # gone: in between doesn't bring it back
    for _ in range(3):
        cam(0.4)                                             # back (3 in a row)
    for share in (0.05, 0.05, 0.05, 0.4, 0.05, 0.05, 0.05):  # low streaks cut short: no decay
        assert cam(share)


def test_camouflage_streaks_are_seconds_not_calls():
    """The live mirror calls ~5 times a second, not 20: a 15-call streak took 3 s there. Defaults: set after 0.7 s
    over the cut, cleared after 1.95 s under it, however often it is called."""
    d = SpriteDetector.for_map(FIELD, MCW)
    slime = next(m for m in d.mobs if m.name == "Slime")
    assert [d.camouflaged(_band(0.4), slime, now=i * 0.2) for i in range(5)] == [False] * 4 + [True]
    off = [d.camouflaged(_band(0.05), slime, now=1 + i * 0.2) for i in range(12)]
    assert off == [True] * 10 + [False] * 2                  # 1.95 s after the first clear call (at 1.0 s)
    assert SpriteDetector.for_map(FIELD, MCW, camo_s=0.3, camo_clear_s=1.0).camo_s == 0.3
