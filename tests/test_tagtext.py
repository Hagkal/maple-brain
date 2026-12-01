"""Name-tag reader (maplebrain/perception/tagtext.py).

Two kinds of cases:
- tags rendered from the shipped letters onto a textured picture (letters, spacing, unknown runs, boxes, overlap):
  no frames needed;
- crops of lossless frames read by eye: tests/fixtures/tagtext (only our name, our pet's, NPCs and mobs) and, when
  present, tests/fixtures/private/tagtext (other players' names: kept out of git; tests/fixtures/README.md). Cases
  needing the private folder skip without it.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "tagtext"
PRIVATE = ROOT / "tests" / "fixtures" / "private" / "tagtext"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from maplebrain.perception import tagtext  # noqa: E402
from maplebrain.perception.tagtext import ALPHA, BOX_H, CAP_Y, COLORS, TagReader, canon, name_mask  # noqa: E402

needs_private = pytest.mark.skipif(not (PRIVATE / "labels.json").exists(),
                                   reason="private crops (other players' names) not present")


@pytest.fixture(scope="module")
def reader():
    return TagReader()


# --------------------------------------------------------------------------- rendered tags
def background(h=80, w=260, seed=0) -> np.ndarray:
    """A lit, textured picture (a tag's box only shows on what it darkens)."""
    rng = np.random.default_rng(seed)
    base = rng.integers(90, 210, (h // 4 + 1, w // 4 + 1, 3)).astype(np.uint8)
    f = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(f.astype(int) + rng.integers(-6, 7, f.shape), 0, 250).astype(np.uint8)


def render(frame, reader, name, x, top, color="white", shift=None) -> tuple:
    """Draw `name`'s tag as the client does: its box darkens the picture to ALPHA (letters under it, white, turn
    (95, 95, 95)), then its letters. `x`: its first letter's first column; `top`: the box's top row. `shift`:
    (letter index, columns) to misplace one letter. Returns a find_tags-like box (x, y, w, h)."""
    letters: list = []
    m, pad_l, pad_r = name_mask(reader, name, letters)
    if shift is not None:
        k, dx = shift
        moved = np.roll(letters[k], dx, axis=1)
        m = np.zeros_like(m)
        for i, one in enumerate(letters):
            m |= moved if i == k else one
    x0, x1 = x - pad_l, x + m.shape[1] - 1 + pad_r
    box = frame[top:top + BOX_H, x0:x1]
    box[:] = np.round(box.astype(np.float32) * ALPHA).astype(np.uint8)
    cell = frame[top + CAP_Y:top + CAP_Y + m.shape[0], x:x + m.shape[1]]
    cell[m] = COLORS[color]
    return (x - 3, top + CAP_Y - 4, m.shape[1] + 6, m.shape[0] + 7)


def texts(reader, frame, box):
    return [t.text for t in reader.read(frame, box) if t.text]


@pytest.mark.parametrize("name", ["Kagai", "Brown Puppy", "Snail", "Slime"])
def test_rendered_tag_reads(reader, name):
    f = background()
    box = render(f, reader, name, 40, 30)
    assert texts(reader, f, box) == [name]


def test_rendered_npc_is_yellow(reader):
    f = background(seed=1)
    box = render(f, reader, "Estelle", 40, 30, color="yellow")
    reads = reader.read(f, box)
    assert [t.text for t in reads] == ["Estelle"] and reads[0].color == "yellow"


def test_letters_split_and_space(reader):
    """Runs are cut into letters; a 3-column gap more than the bearings is a space."""
    f = background(seed=2)
    box = render(f, reader, "Brown Puppy", 30, 30)
    t = reader.read(f, box)[0]
    assert t.text == "Brown Puppy"
    assert "".join(r["read"] for r in t.runs) == "BrownPuppy"
    assert all(r["x1"] - r["x0"] >= 1 for r in t.runs)


def test_unknown_run_is_not_a_name(reader):
    """A run no letters explain (here the g replaced by a block): read as letters with '?', never as a name."""
    f = background(seed=3)
    box = render(f, reader, "Kagai", 40, 30)
    letters: list = []
    name_mask(reader, "Kagai", letters)
    cols = np.nonzero(letters[2].any(0))[0]                  # the g's columns
    cell = f[30 + CAP_Y:30 + CAP_Y + 12, 40 + cols[0]:40 + cols[-1] + 1]
    cell[(cell == 255).all(-1)] = (40, 40, 40)               # take the g away...
    cell[2:9, 1:-1] = 255                                    # ...and put a block there: no such letter
    reads = reader.read(f, box)
    assert all(t.text is None for t in reads)
    got = "".join(t.letters for t in reads)
    assert "Ka" in got and "?" in got and any(t.unknown for t in reads)


@pytest.mark.parametrize("k,dx", [(2, 1), (3, -1)])
def test_misplaced_letter_breaks_the_name(reader, k, dx):
    """The font's spacing is exact: a letter a column off is not the same name."""
    f = background(seed=4)
    box = render(f, reader, "Kagai", 40, 30, shift=(k, dx))
    assert "Kagai" not in texts(reader, f, box)


def test_no_box_no_name(reader):
    """Letters without their dark box (a sign, a window's text) aren't a tag."""
    f = background(seed=5)
    m, _, _ = name_mask(reader, "Kagai")
    f[33:33 + m.shape[0], 40:40 + m.shape[1]][m] = 255
    assert texts(reader, f, (37, 29, m.shape[1] + 6, 19)) == []


def test_overlap_reads_the_top_tag_only(reader):
    """Our tag drawn over the end of the pet's: ours is read, the pet's (its end greyed) is not given."""
    f = background(seed=6)
    render(f, reader, "Brown Puppy", 30, 30)
    render(f, reader, "Kagai", 85, 30)                   # over "ppy"
    reads = reader.read(f, (27, 29, 100, 19))
    assert [t.text for t in reads if t.text] == ["Kagai"]
    assert (f == 95).all(-1).any()                       # the pet's covered letters are exact grey
    pet = [t for t in reads if t.letters.startswith("Brown")]
    assert pet and pet[0].text is None and pet[0].why


def test_find_name_under_another_tag(reader):
    """find_name counts grey letters: the pet's tag is found under ours."""
    f = background(seed=7)
    render(f, reader, "Brown Puppy", 30, 30)
    render(f, reader, "Kagai", 60, 30)
    ui = np.ones(f.shape[:2], np.uint8)
    pet = tagtext.find_name(f, "Brown Puppy", reader, ui=ui)
    me = tagtext.find_name(f, "Kagai", reader, ui=ui)
    assert pet is not None and me is not None
    assert me.on_top == 1.0 and pet.on_top < 0.9
    assert abs(me.box[1] - 30) <= 1 and abs(pet.box[1] - 30) <= 1


def test_lossy_reads_nothing(reader):
    """Compressed pictures aren't the client's exact pixels: no letters, no names."""
    f = background(seed=8)
    box = render(f, reader, "Kagai", 40, 30)
    ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert texts(reader, f, box) == ["Kagai"]
    assert texts(reader, cv2.imdecode(buf, cv2.IMREAD_COLOR), box) == []


def test_letters_one_form_each():
    g = tagtext.load_glyphs()
    assert len(g) >= 46
    assert all(len(forms) == 1 for forms in g.values())       # a bitmap font: one picture per letter
    src = tagtext.load_spacing()["source"]
    assert set(src) == set(g) and all(v.startswith(("f0", "snap_")) for v in src.values())   # frame ids


def test_banner_letters_dont_read_tags():
    """The banner's font is not the tags' (why tags have their own letters)."""
    from maplebrain.nav import banner
    r = TagReader(glyphs=banner.load_glyphs())
    t = _crop("f000030002_549_480.png")
    assert _texts(r, t) == []


def test_canon():
    assert canon("Ixy") == canon("lxy")


# --------------------------------------------------------------------------- crops of real frames
def _labels(d):
    return json.loads((d / "labels.json").read_text(encoding="utf-8"))["tags"]


def _crop(name):
    for d in (FIX, PRIVATE):
        if (d / "labels.json").exists():
            for t in _labels(d):
                if t["file"] == name:
                    return {**t, "path": d / t["file"]}
    raise KeyError(name)


def _texts(reader, t):
    return [r.text for r in reader.read(cv2.imread(str(t["path"])), t["box"]) if r.text]


def test_public_crops_never_wrong(reader):
    from tag_eval import evaluate
    r = evaluate(reader, dirs=[FIX])
    assert r["wrong"] == []
    assert r["counts"]["right"] >= 50                          # of 64 whole names (measured 2026-12-01)


@needs_private
def test_all_crops_never_wrong(reader):
    from tag_eval import evaluate
    r = evaluate(reader, dirs=[FIX, PRIVATE])
    assert r["wrong"] == []
    assert r["counts"]["right"] >= 79                          # of 106 whole names (measured 2026-12-01)


@pytest.mark.parametrize("name,want", [
    ("f000030002_549_480.png", ["Kagai"]),                     # alone
    ("f000094004_687_454.png", ["Brown Puppy"]),               # a space; the pet's over ours ("l" left of it)
    ("f000046005_540_547.png", ["Kagai"]),                     # ours over the pet's: "Kagai" + "rown Puppy"
    ("f000054004_730_547.png", ["Kagai"]),                     # "Brown Pup|Kagai": the pet's is cut
    ("f000086007_680_555.png", []),                            # "Snail" with a ladder over the n
    ("f000140006_719_451.png", []),                            # "Brown Puppy" with a sprite over the B
    ("snap_20261130-202534-993_npc_1062_174.png", ["Estelle"]),  # an NPC: yellow
    ("snap_20261201-001126-192_npc_123_547.png", ["Mr. Oh"]),  # an NPC with a '.'
    ("snap_20261201-001133-781_npc_98_566.png", []),           # its title line ("Storage Keeper"): not a name line
])
def test_cases(reader, name, want):
    assert _texts(reader, _crop(name)) == want


def test_partial_tag_reports_letters(reader):
    t = _crop("f000054004_730_547.png")
    reads = reader.read(cv2.imread(str(t["path"])), t["box"])
    cut = [r for r in reads if r.text is None and r.letters.startswith("Brown")]
    assert cut and cut[0].why


def test_read_debug_shape(reader):
    t = _crop("f000046005_540_547.png")
    out = tagtext.read_debug(cv2.imread(str(t["path"])), [t["box"]], reader)
    assert {"box", "text", "letters", "why", "unknown", "runs", "color"} <= set(out[0])
    assert any(d["text"] == "Kagai" for d in out)
    assert all(d["text"] is None or d["why"] is None for d in out)


@needs_private
def test_build_reproduces_assets():
    """tools/tag_glyphs.py rebuilds the shipped letters from the (private) source."""
    import tag_glyphs
    from maplebrain.nav.banner import harvest
    src = json.loads((PRIVATE / "glyphs.json").read_text(encoding="utf-8"))
    lines = [(tag_glyphs.line_of(t["file"], t.get("x"), cap=t.get("cap", 3)),
              [g for g in t["runs"].split(" ") if g != "_"]) for t in src["tags"]]
    built = harvest(lines)
    shipped = tagtext.load_glyphs()
    assert sorted(built) == sorted(shipped)
    assert all(np.array_equal(built[k][0], shipped[k][0]) for k in built)
