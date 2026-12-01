"""Our tag and our pet's, by name (selfpos.find_self_and_pet, tagtext.find_name), on the lossless Mac session
2026-11-28 (Kagai with a Brown Puppy). Crops: tests/fixtures/tagtext (labels.json) and tests/fixtures/kagai."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception import selfpos, tagtext
from maplebrain.perception.selfpos import body_box, find_self_and_pet, load_body, load_self_tag, split_tags

FX = Path(__file__).parent / "fixtures"
TT = FX / "tagtext"
PRIVATE = FX / "private" / "kagai"         # other players' names: kept out of git (tests/fixtures/README.md)


def img(p):
    f = cv2.imread(str(p))
    assert f is not None, p
    return f


def ones(f):
    return np.ones(f.shape[:2], np.uint8)


@pytest.fixture(scope="module")
def reader():
    return tagtext.TagReader()


@pytest.mark.parametrize("name", [
    "f000046005_540_547.png",      # "Kagairown Puppy": ours over the pet's, its B greyed under our box
    "f000120004_666_547.png",      # "BrovKagaippy": ours over the middle of the pet's
    "f000352002_664_587.png",      # the same on Ellinia's teal
    "f000548005_364_545.png",      # "IKagai Puppy"
])
def test_both_tags_found_when_ours_is_over_the_pets(reader, name):
    f = img(TT / name)
    sp = find_self_and_pet(f, "Kagai", "Brown Puppy", reader=reader, ui=ones(f))
    assert sp.me_how == "name" and sp.pet is not None and sp.pet_how == "name"
    assert selfpos._overlap(sp.me, sp.pet)
    assert sp.on_top == "self"


def test_pet_template_misses_where_the_name_finds_it(reader):
    """msc-trainer's live bridge matches a Brown Puppy template; with our tag over the pet's it scores low."""
    f = img(TT / "f000120004_666_547.png")
    sp = find_self_and_pet(f, "Kagai", "Brown Puppy", reader=reader, ui=ones(f))
    assert sp.pet is not None


@pytest.mark.skipif(not (PRIVATE / "not_pet_f000212005_at_737_120.png").exists(),
                    reason="private crop (other players' names) not present")
def test_a_name_made_of_shared_letters_is_not_the_pet(reader):
    """Two other players' tags overlapping (f000212005) share letters with Brown Puppy: 64 % of its pixels and 3
    letters whole. Not the pet."""
    f = img(PRIVATE / "not_pet_f000212005_at_737_120.png")
    assert tagtext.find_name(f, "Brown Puppy", reader, ui=ones(f)) is None


def test_ours_under_the_pet_and_a_ladder_is_not_claimed(reader):
    """Kagai's tag under Brown Puppy's with a ladder over both: too little of our letters shows."""
    f = img(FX / "kagai" / "under_pet_and_ladder_f000524003_at_670_380.png")
    assert tagtext.find_name(f, "Kagai", reader, ui=ones(f)) is None


def test_template_is_the_fallback(reader):
    """Our letters aren't exact on a compressed picture (JPEG): the template still finds us, and says so."""
    f = img(TT / "f000030002_549_480.png")                  # Kagai alone (crop origin 533, 464)
    ui = ones(f)
    ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])
    lossy = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    tpl = load_self_tag("Kagai")
    exact = find_self_and_pet(f, "Kagai", template=tpl, reader=reader, ui=ui)
    assert exact.me_how == "name"
    sp = find_self_and_pet(lossy, "Kagai", template=tpl, reader=reader, ui=ui)
    assert sp.me_how == "template"
    assert abs(sp.me[0] - exact.me[0]) <= 2 and abs(sp.me[1] - exact.me[1]) <= 2


@pytest.mark.parametrize("name", ["f000030002_549_480.png", "f000046005_540_547.png", "f000352002_664_587.png"])
def test_name_and_template_agree(reader, name):
    f = img(TT / name)
    ui = ones(f)
    sp = find_self_and_pet(f, "Kagai", reader=reader, ui=ui)
    t = selfpos.find_self(f, load_self_tag("Kagai"), ui=ui, edges=False)
    assert sp.me is not None and t is not None and abs(sp.me[0] - t[0]) <= 3 and abs(sp.me[1] - t[1]) <= 3


def test_unknown_letters_say_so(reader):
    f = img(TT / "f000046005_540_547.png")
    sp = find_self_and_pet(f, "Quz", reader=reader, ui=ones(f))      # Q and z not harvested
    assert sp.me is None and "not readable" in sp.me_why


def test_measured_bodies():
    k, p = load_body("Kagai"), load_body("Brown Puppy")
    assert k and p and k["frames"] >= 100 and p["frames"] >= 100
    x, y, w, h = body_box((749, 580, 36, 16), k)       # Kagai: ~45x74 over the tag (not 60x80)
    assert 40 <= w <= 50 and 68 <= h <= 80 and y + h <= 580
    x, y, w, h = body_box((700, 580, 77, 16), p)       # Brown Puppy: ~49x27
    assert 40 <= w <= 56 and 20 <= h <= 34
    assert load_body("Nobody") is None


def test_split_merged_box():
    me, pet = (100, 50, 36, 16), (130, 50, 77, 16)
    parts = split_tags([(97, 47, 113, 22), (400, 47, 50, 22)], me, pet)    # "Kagai" + "Brown Puppy" merged
    kinds = sorted(k for _, k in parts)
    assert kinds == ["other", "pet", "self"]
    assert ((400, 47, 50, 22), "other") in parts
    parts = split_tags([(60, 47, 150, 22)], me, pet)       # a stranger's tag left of ours, all merged
    assert sorted(k for _, k in parts) == ["other", "pet", "self"]


def test_to_dict_is_json():
    sp = selfpos.SelfPet(me=(1, 2, 3, 4, 0.9), me_how="name")
    json.dumps(sp.to_dict())
