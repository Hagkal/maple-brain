"""The map's name from the minimap banner (nav/banner.py) and how identify() uses it.

Fixtures (tests/fixtures/banner/*.png) are the banner (top-left, rows 0-63) of lossless Mac frames: exact client
pixels, macOS' 2x undone. Only the banner, so the minimap window under it isn't there and identify() has nothing but
the name: Kerning City is the case that needs it (its canvas, 323 px, is wider than the window).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PIL")
from maplebrain.nav import banner  # noqa: E402
from maplebrain.nav.identify import MapIdentifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures" / "banner"
MCW = ROOT / "assets" / "mcw"


def frame(name: str) -> np.ndarray:
    f = np.zeros((768, 1366, 3), np.uint8)
    crop = cv2.imread(str(FX / f"{name}.png"))
    f[:crop.shape[0], :crop.shape[1]] = crop
    return f


@pytest.fixture(scope="module")
def ident():
    i = MapIdentifier.load(MCW)
    if len(i.canvases) < 250:
        pytest.skip("needs every map's minimap: python -m maplebrain assets update --all")
    try:
        banner._font()
    except OSError:
        pytest.skip("needs Arial Bold")
    return i


@pytest.mark.parametrize("name", ["kerning_city", "line1_area1", "ellinia"])
def test_banner_has_a_street_and_a_name_line(name):
    lines = banner.text_lines(frame(name))
    assert len(lines) == 2 and all(line.shape[0] == banner.CELL for line in lines)


@pytest.mark.parametrize("name,expected", [("kerning_city", "Kerning City"), ("line1_area1", "Line 1 <Area 1>"),
                                           ("ellinia", "Ellinia")])
def test_the_right_name_ranks_first(ident, name, expected):
    assert ident.banner_names([frame(name)])[0][1] == expected


def test_a_map_wider_than_the_window_is_read_from_its_name(ident):
    m = ident.identify(frame("kerning_city"))
    assert m.map_id == 10003000 and m.why == "read from the banner's name"


def test_names_a_letter_apart_are_left_to_the_minimap(ident):
    """Line 1 vs Line 2 <Area 1>: too close to call from the name alone, and there is no minimap here."""
    assert ident.identify(frame("line1_area1")).map_id is None


def test_a_clear_name_vetoes_a_minimap_answer_it_contradicts(ident, monkeypatch):
    from maplebrain.nav import identify as ident_mod
    monkeypatch.setattr(MapIdentifier, "_by_minimap", lambda self, frames: ident_mod.MapMatch(10002000, 0.9))
    m = ident.identify(frame("kerning_city"))                  # the minimap "says" Ellinia
    assert m.map_id is None and "Kerning City" in m.why


def test_no_banner_changes_nothing(ident):
    assert banner.text_lines(np.full((768, 1366, 3), 90, np.uint8)) == []
    assert ident.banner_names([np.full((768, 1366, 3), 90, np.uint8)]) == []
