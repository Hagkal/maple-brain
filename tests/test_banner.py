"""The map's name read from the minimap banner (nav/banner.py), and identify() asking it first.

Fixtures (tests/fixtures/banner/*.png) are the banner (top-left, rows 0-63) of lossless Mac frames: exact client
pixels, macOS' 2x undone. Only the banner, so the minimap window under it isn't there and identify() has nothing but
the name. glyphs.json is what a person read on them, the source of assets/banner_glyphs.npz.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.nav import banner
from maplebrain.nav.identify import MapIdentifier

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures" / "banner"
MCW = ROOT / "assets" / "mcw"
SOURCE = json.loads((FX / "glyphs.json").read_text(encoding="utf-8"))
NAMES = {b["file"]: b["name"].replace(" ", "") for b in SOURCE["banners"]}
READ_AS = {"kerning_city.png": "Kerning City", "line1_area1.png": "Line 1 <Area 1>", "ellinia.png": "Ellinia",
           "field_south_of_ellinia.png": "The Field South of Ellinia", "forest_of_wisdom.png": "The Forest of Wisdom",
           "forest_south_of_ellinia.png": "The Forest South of Ellinia",
           "dungeon_southern_forest3.png": "Dungeon, Southern Forest III"}


def frame(file: str) -> np.ndarray:
    f = np.zeros((768, 1366, 3), np.uint8)
    crop = cv2.imread(str(FX / file))
    f[:crop.shape[0], :crop.shape[1]] = crop
    return f


@pytest.fixture(scope="module")
def ident():
    i = MapIdentifier.load(MCW)
    if len(i.canvases) < 250:
        pytest.skip("needs every map's minimap: python -m maplebrain assets update --all")
    return i


@pytest.mark.parametrize("file", sorted(READ_AS))
def test_banner_has_a_street_and_a_name_line(file):
    lines = banner.text_lines(frame(file))
    assert len(lines) == 2 and all(line.shape[0] == banner.CELL for line in lines)


def test_the_shipped_letters_are_the_source_harvested():
    built = banner.harvest(banner.load_source(FX / "glyphs.json"))
    shipped = banner.load_glyphs()
    assert sorted(built) == sorted(shipped)
    assert all(len(built[ch]) == len(shipped[ch]) for ch in built), "run tools/banner_glyphs.py"


@pytest.mark.parametrize("file", sorted(READ_AS))
def test_each_banner_reads_to_its_one_name(ident, file):
    reader = banner.BannerReader(ident.names.values())
    assert reader.names(frame(file)) == {READ_AS[file]}


@pytest.mark.parametrize("file,map_id", [("kerning_city.png", 10003000), ("line1_area1.png", 10003061),
                                         ("ellinia.png", 10002000)])
def test_the_name_alone_names_the_map(ident, file, map_id):
    """Kerning City's minimap is wider than the window and Line 1's looks like Line 2's: the name settles both."""
    m = ident.identify(frame(file))
    assert m.map_id == map_id and m.why == "read from the banner's name"


def test_a_letter_never_harvested_narrows_instead_of_guessing(ident):
    """Without the 1 (only Line 1 <Area 1> has it), the line reads as any subway area, and nothing names it."""
    glyphs = {ch: f for ch, f in banner.load_glyphs().items() if ch != "1"}
    reader = banner.BannerReader(ident.names.values(), glyphs)
    got = reader.names(frame("line1_area1.png"))
    assert "Line 1 <Area 1>" in got and len(got) > 1


def test_no_banner_reads_nothing(ident):
    grey = np.full((768, 1366, 3), 90, np.uint8)
    assert banner.text_lines(grey) == [] and banner.BannerReader(ident.names.values()).names(grey) is None
    assert ident.banner_names([grey]) is None


def _shifted(f: np.ndarray, seen=(203, 186, 159)) -> np.ndarray:
    """A capture in another colour space (live, 2026-11-30): the banner's background lands on `seen`, white stays."""
    bg, seen = banner.BG.astype(np.float64), np.array(seen, np.float64)
    out = 255 - (255 - f.astype(np.float64)) * (255 - seen) / (255 - bg)
    return np.rint(out).clip(0, 255).astype(np.uint8)


@pytest.mark.parametrize("file", sorted(READ_AS))
def test_shifted_colours_read_inexact_to_the_same_name(ident, file):
    reader = banner.BannerReader(ident.names.values())
    r = reader.read(_shifted(frame(file)))
    assert r.status == banner.INEXACT and r.shift == (-1, -1, 6) and not r.exact
    assert r.names == {READ_AS[file]}
    assert reader.read_debug(_shifted(frame(file)))["state"] == banner.INEXACT


def test_shifted_and_blurred_is_inexact_and_unread(ident):
    reader = banner.BannerReader(ident.names.values())
    f = _shifted(frame("kerning_city.png"))
    f[:64, :240] = cv2.GaussianBlur(f[:64, :240], (3, 3), 0.8)
    r = reader.read(f)
    assert r.status in (banner.INEXACT, banner.ABSENT) and not r.names


def test_an_inexact_name_is_never_the_answer_alone(ident):
    """The corrected reading only narrows the minimap's choice: with no minimap to confirm (a banner crop alone),
    no map, even though the banner names one."""
    m = ident.identify(_shifted(frame("kerning_city.png")))
    assert m.map_id is None and m.source == "banner~+minimap" and m.candidates == ["Kerning City"]
