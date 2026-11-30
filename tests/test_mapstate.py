"""The map and our position on it, kept honest for a whole session (nav/mapstate.py, nav/localize.py, nav/identify.py).

Fixture mapstate/lossless_2026-11-29.npz: every frame of msc-trainer's lossless Mac session 2026-11-28_2026-11-29-00-30-31
(278 frames ~2 s apart, macOS' 2x undone, title bar cut: exact client pixels at 1366x768), cropped to the top-left
300x240 (banner and minimap window), in recording order, with the map a person labelled on 264 of them ("" for the
14 unlabelled: loading screens and fades). 7 maps: Kerning City (its canvas 323 px wide in a 210 px window, scrolled
sideways), Line 1 <Area 1>, Ellinia, The Field South of Ellinia, The Forest of Wisdom, The Forest South of Ellinia and
Dungeon, Southern Forest III (taller than their 112 px windows, scrolled up and down).

Before these fixes: map identity 260/264 frame by frame, but the map, locator and canvas origin were set once per
hunt: a locator built at the start (Kerning City, canvas placed at (57, 309) out in the game world) gave 195 positions
over the session, every one outside vrBounds. Map positions aren't labelled: positions are checked against vrBounds,
against the map labels, and (test_positions_land_on_the_map) against the map's own platforms and ropes.
"""
from pathlib import Path

import numpy as np
import pytest

from maplebrain.nav import banner, identify, localize, mapstate
from maplebrain.nav.navmap import NavMap

ROOT = Path(__file__).resolve().parents[1]
MCW = ROOT / "assets" / "mcw"
FX = np.load(ROOT / "tests" / "fixtures" / "mapstate" / "lossless_2026-11-29.npz")
CROPS, LABELS, IDS, T = FX["crops"], [str(s) for s in FX["labels"]], [str(s) for s in FX["ids"]], FX["t_ms"] / 1000
KERNING, LINE1, DUNGEON = 10003000, 10003061, 10002033
MAC = localize.Layout((0, 0, 470, 520))        # msc-trainer's bridge: the window's frame from y ~22 on Mac frames


def frame(i: int) -> np.ndarray:
    return mapstate.frame_from_crop(CROPS[i])


@pytest.fixture(scope="module")
def ident():
    i = identify.MapIdentifier.load(MCW, layout=MAC)
    if len(i.canvases) < 250:
        pytest.skip("needs every map's minimap: python -m maplebrain assets update --all")
    return i


def by_name(ident, name):
    ids = [k for k, n in ident.names.items() if n == name]
    assert len(ids) == 1, name
    return ids[0]


def make_locator(layout=MAC):
    def make(map_id):
        try:
            return localize.MinimapLocator.for_map(map_id, MCW, layout=layout)
        except (OSError, KeyError):
            return None                                  # no minimap picture
    return make


def replay(ident, layout=MAC):
    st = mapstate.MapState(ident, make_locator(layout))
    rows = []
    for i in range(len(CROPS)):
        fr = frame(i)
        n = len(st.events)
        st.update(fr, T[i])
        pos = st.locate(fr, T[i])
        loc = st.locator
        raw = None
        if loc is not None and loc.origin is not None and not loc.lost:
            from maplebrain.perception import hud
            raw = loc.to_map(hud.minimap_dot(fr, loc.dot_box()), check=False)
        rows.append((st.map_id, pos, raw, id(loc) if loc is not None else None, st.events[n:]))
    return st, rows


@pytest.fixture(scope="module")
def session(ident):
    return replay(ident)


# ------------------------------------------------------------------------------- (a) + (e): the whole session in order
def test_map_accuracy_stays_260_of_264_and_never_wrong(ident, session):
    _, rows = session
    right = wrong = 0
    for lab, (map_id, *_rest) in zip(LABELS, rows):
        if not lab:
            continue
        got = ident.names.get(map_id) if map_id is not None else None
        right += got == lab
        wrong += got is not None and got != lab
    assert wrong == 0
    assert right >= 260                     # the 4 others are mid-fade: the banner and window aren't there yet


def test_no_position_outside_vrbounds_even_without_that_guard(ident, session):
    _, rows = session
    raws = [(i, raw) for i, (map_id, _, raw, *_r) in enumerate(rows) if raw is not None]
    assert len(raws) >= 200
    for i, raw in raws:
        vr = localize.map_bounds(__import__("json").loads((MCW / "maps" / str(rows[i][0]) / "map.json").read_text()))
        assert localize.in_bounds(raw, vr, slack=0), (IDS[i], raw)


def test_a_position_only_ever_on_the_labelled_map(ident, session):
    _, rows = session
    for i, (map_id, pos, *_r) in enumerate(rows):
        if pos is not None:
            assert LABELS[i] and ident.names[map_id] == LABELS[i], IDS[i]


def test_the_state_resets_at_every_labelled_map_change(ident, session):
    """Between the last frame labelled A and the first labelled B: B named, its locator built afresh."""
    _, rows = session
    labelled = [i for i, lab in enumerate(LABELS) if lab]
    changes = [(a, b) for a, b in zip(labelled, labelled[1:]) if LABELS[a] != LABELS[b]]
    assert len(changes) >= 10                   # 11 in the session (plus a return to Kerning City after a load)
    for a, b in changes:
        events = [e for _, _, _, _, evs in rows[a + 1:b + 2] for e in evs]     # b mid-fade: named on the next
        new = by_name(ident, LABELS[b])
        assert any(e.kind == "map" and e.map_id == new for e in events), (IDS[a], IDS[b], events)
        assert rows[b + 1][3] != rows[a][3]     # another locator object: nothing of A's carried over


def test_a_fade_drops_the_locator_until_the_banner_is_back(session):
    _, rows = session
    for i, lab in enumerate(LABELS):
        if not lab:                              # unlabelled: loading screen or fade
            assert rows[i][1] is None, IDS[i]
    kinds = [e.kind for *_r, evs in rows for e in evs]
    assert kinds.count("reset") >= 6


def test_the_old_search_area_gives_the_same(ident):
    """Before, msc-trainer's bridge patched localize.SEARCH to start at y 0. The window now comes from the banner,
    so maple-brain's own default (y from 40) reads the Mac session the same."""
    _, rows = replay(ident, localize.Layout())
    _, mac = replay(ident, MAC)
    assert [r[0] for r in rows] == [r[0] for r in mac]
    assert sum(r[1] is not None for r in rows) == sum(r[1] is not None for r in mac)


def test_positions_land_on_the_map(ident, session):
    """No map_pos labels: the next best check is the map's own geometry. Our feet are on a platform (within 24 px),
    on a rope, or in the air (jumping, knocked back). Measured: 174 of 216 on a platform, 9 on a rope."""
    _, rows = session
    navs, on = {}, 0
    pos = [(m, p) for m, p, *_r in rows if p is not None]
    for m, (x, y) in pos:
        if m not in navs:
            navs[m] = NavMap.for_map(m, MCW)
        nav = navs[m]
        on += nav.platform_at(x, y, tol=24) is not None or nav.rope_at(x, y) is not None
    assert on >= 0.8 * len(pos)


# ------------------------------------------------------------------------------- (b) another map's locator abstains
MAPS = sorted({lab for lab in LABELS if lab})


@pytest.mark.parametrize("name", MAPS)
def test_a_locator_never_places_its_canvas_on_another_maps_window(ident, name):
    """Each of the 7 maps' locators against every frame of the other 6: never placed (score / lead too low)."""
    loc = make_locator()(by_name(ident, name))
    for i, lab in enumerate(LABELS):
        if lab and lab != name:
            loc.reset()
            assert not loc.calibrate(frame(i)), (name, IDS[i], loc.last)


def test_a_kerning_city_locator_fed_other_maps_frames_goes_lost(ident):
    """The review's re-probe: a Kerning City locator, placed on Kerning City, then fed the next maps' frames. It used
    to report (-1769, -4379) with lost False; now the first foreign frame loses it and nothing is placed again."""
    loc = make_locator()(KERNING)
    first = LABELS.index("Kerning City")
    assert loc.calibrate(frame(first))
    from maplebrain.perception import hud
    for i, lab in enumerate(LABELS):
        if lab and lab != "Kerning City":
            fr = frame(i)
            loc.follow(fr)
            loc.calibrate(fr)
            assert loc.lost or loc.origin is None, IDS[i]
            assert loc.to_map(hud.minimap_dot(fr, loc.dot_box())) is None


def test_positions_outside_vrbounds_are_refused():
    loc = make_locator()(KERNING)
    loc.origin = (-107.0, 72.0)
    vr = loc.bounds
    inside = loc.to_map((50, 60))
    assert inside is not None and localize.in_bounds(inside, vr)
    loc.origin = (500.0, 400.0)                  # a canvas placed far off: what the old search did
    assert loc.to_map((50, 60)) is None and loc.to_map((50, 60), check=False) is not None


# ------------------------------------------------------------------------------- (c) Kerning City: in its window
def test_kerning_city_canvas_sits_in_its_window():
    """f000000000: the window is at (6, 72), 210x132; the canvas is 323 px wide, scrolled to its right end. The old
    search placed it at (57, 309), score 0.56, out in the game world."""
    fr = frame(IDS.index("f000000000"))
    win = localize.find_window(fr, MAC)
    assert win == localize.Window(6, 72, 210, 132)
    loc = make_locator()(KERNING)
    assert loc.calibrate(fr)
    x, y = loc.origin
    assert abs(y - win.y) <= 1                   # the canvas' top row is the window's
    assert abs(x + loc.col - win.x) <= 1         # the column shown at the window's left edge is col
    assert loc.col == 323 - 210 and loc.view == win
    assert loc.last.score > 0.8 and loc.last.lead >= localize.PLACE_LEAD


def test_the_window_comes_from_the_banner_when_markers_cross_its_frame_row():
    """26 frames of the session have player markers on the window's frame row: measured from it, the window was
    x 113. From the banner: right on every frame."""
    wins = [localize.find_window(frame(i), MAC) for i, lab in enumerate(LABELS) if lab == "Kerning City"]
    assert all(w == localize.Window(6, 72, 210, 132) for w in wins if w is not None)
    assert localize._window_from_frame(frame(IDS.index("f000050009")), MAC).x == 113


@pytest.mark.parametrize("fid,col", [("f000000000", 113), ("f000050009", 0), ("f000058003", 39)])
def test_kerning_city_scrolls_sideways_with_the_player(fid, col):
    loc = make_locator()(KERNING)
    assert loc.calibrate(frame(IDS.index(fid))) and loc.col == col and loc.row == 0


def test_a_tall_canvas_is_followed_up_and_down():
    """Dungeon, Southern Forest III: 179 rows in a 112-row window. Followed frame to frame (2 s apart; a step of at
    most SCROLL_STEP rows between ticks is the live rate, so each frame here is placed afresh when it jumps more)."""
    loc = make_locator()(DUNGEON)
    rows = set()
    for i, lab in enumerate(LABELS):
        if lab == "Dungeon, Southern Forest III":
            loc.reset()
            if loc.calibrate(frame(i)):
                rows.add(loc.row)
                assert loc.origin[1] == pytest.approx(72 - loc.row, abs=0.05) and loc.col == 0
    assert len(rows) > 5 and max(rows) <= 179 - 112


# ------------------------------------------------------------------------------- (d) read but unknown -> abstain
def without(ident, name):
    return {k: n for k, n in ident.names.items() if n != name}


def test_a_banner_naming_no_known_map_is_unknown(ident):
    reader = banner.BannerReader(without(ident, "Kerning City").values())
    r = reader.read(frame(0))
    assert r.status == banner.UNKNOWN and not r.names and r.exact
    assert r.crop(frame(0)).shape[:2] == (42, 216)


def test_identify_abstains_on_an_unknown_banner_instead_of_guessing_from_the_picture(ident):
    """Kerning City's minimap is on screen and would match: still no answer, the banner says something else."""
    other = identify.MapIdentifier({k: c.bgr for k, c in ident.canvases.items() if k == KERNING},
                                   names=without(ident, "Kerning City"), layout=MAC)
    m = other.identify(frame(0))
    assert m.map_id is None and m.source == "banner" and m.banner.status == banner.UNKNOWN


def test_map_state_abstains_on_an_unknown_banner_and_saves_its_crop(ident, tmp_path):
    other = identify.MapIdentifier({}, names=without(ident, "Kerning City"), layout=MAC)
    st = mapstate.MapState(other, make_locator(), save_unknown=tmp_path)
    st.start(KERNING)
    assert st.locator is not None
    st.update(frame(0), 0.0)
    assert st.map_id is None and st.locator is None and st.events[-1].kind == "unknown"
    assert st.locate(frame(0), 0.0) is None
    st.update(frame(1), 1.0)                     # the same unknown read: saved once
    assert len(list(tmp_path.glob("banner_unknown_*.png"))) == 1


# ------------------------------------------------------------------------------- #7, #8: names, source, fail loudly
def test_names_come_from_the_manifest_not_the_minimap_pictures(ident):
    """35 maps (shops, ...) have no minimap picture; the banner still names them."""
    assert len(ident.names) == len(banner.manifest_names(MCW)) > len(ident.canvases)
    shop = next(k for k, n in ident.names.items() if n == "Henesys Weapon Store")
    assert shop not in ident.canvases


@pytest.mark.parametrize("fid,source", [("f000000000", "banner"), ("f000290003", "banner")])
def test_map_match_says_what_answered(ident, fid, source):
    m = ident.identify(frame(IDS.index(fid)))
    assert m.map_id is not None and m.source == source


def test_the_minimap_answers_when_there_is_no_banner(ident):
    fr = frame(IDS.index("f000100003")) if "f000100003" in IDS else frame(LABELS.index("Line 1 <Area 1>") + 5)
    fr[:66] = 0                                  # the banner cut off: what a compact minimap gives
    m = ident.identify(fr)
    assert m.source == "minimap" and m.banner.status == banner.ABSENT


def test_banner_with_a_few_levels_of_colour_drift_is_still_found():
    """BG_TOL: a background off by up to 12 a channel is still the banner (scaled Windows frames: 5 median)."""
    fr = frame(0).astype(np.int16)
    x0, y0, x1, y1 = banner.find_banner(frame(0))
    fr[y0:y1, x0:x1] += 10
    assert banner.find_banner(np.clip(fr, 0, 255).astype(np.uint8)) is not None
    fr[y0:y1, x0:x1] += 10
    assert banner.find_banner(np.clip(fr, 0, 255).astype(np.uint8)) is None


def test_a_blurred_banner_is_seen_but_not_read():
    """Scaled or compressed: letters and edges can't be trusted - ABSENT, the minimap answers, as before."""
    import cv2
    fr = cv2.GaussianBlur(frame(0), (3, 3), 0.8)
    r = banner.BannerReader(["Kerning City"]).read(fr)
    assert r.status == banner.ABSENT and r.rect is not None and not r.exact


def test_missing_banner_letters_fail_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(banner, "GLYPHS", tmp_path / "none.npz")
    with pytest.raises(FileNotFoundError):
        identify.MapIdentifier.load(MCW)
    with pytest.raises(ValueError):
        banner.BannerReader(["Kerning City"], glyphs={})


def test_missing_name_font_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(identify, "NAME_FONT", tmp_path / "none.ttf")
    with pytest.raises(RuntimeError, match="name font"):
        identify.MapIdentifier.load(MCW)
    assert identify.MapIdentifier.load(MCW, check=False).names       # an explicit opt-out


# ------------------------------------------------------------------------------- Layout replaces the SEARCH patch
def test_layout_search_area_is_used_and_the_old_global_patch_still_works(monkeypatch):
    fr = frame(0)
    fr[:66] = 0                                  # no banner: the window from its frame row, inside the search area
    assert localize.find_window(fr, localize.Layout((0, 300, 470, 520))) is None
    assert localize.find_window(fr, MAC) is not None
    monkeypatch.setattr(localize, "SEARCH", (0, 300, 470, 520))
    assert localize.find_window(fr) is None      # Layout() reads the global late: a bridge's old patch still applies


# ------------------------------------------------------------------------------- debug outputs for the live mirror
def test_read_debug_agrees_with_read_on_every_fixture_frame(ident):
    reader = ident.banner_reader()
    for i in range(len(CROPS)):
        fr = frame(i)
        r = reader.read(fr)
        d = reader.read_debug(fr)
        assert d["state"] == r.status and d["candidates"] == sorted(r.names) and d["box"] == r.rect, IDS[i]
        if d["box"] is not None and r.exact:
            x0, y0, x1, y1 = d["box"]
            assert d["lines"], IDS[i]
            for line in d["lines"]:
                assert y0 <= line["y0"] < line["y1"] <= y1
                for run in line["runs"]:
                    assert x0 <= run["x0"] < run["x1"] <= x1
        assert np.array_equal(fr, frame(i))                     # nothing drawn on the frame


def test_read_debug_shows_the_letters_in_frame_coordinates():
    d = banner.read_debug(frame(0))
    assert d["state"] == banner.CANDIDATES and d["candidates"] == ["Kerning City"]
    name = d["lines"][-1]
    assert "".join(run["read"] or "?" for run in name["runs"]).replace(" ", "") == "KerningCity"
    assert name["runs"][0]["x0"] >= d["box"][0] + banner.TEXT_X


def test_read_debug_marks_an_unread_run_as_a_wildcard():
    glyphs = {ch: f for ch, f in banner.load_glyphs().items() if ch != "K"}
    d = banner.BannerReader(["Kerning City"], glyphs).read_debug(frame(0))
    assert d["lines"][-1]["runs"][0]["read"] is None


def test_map_match_carries_the_minimap_box_and_candidates_when_the_minimap_decides(ident):
    fr = frame(LABELS.index("Line 1 <Area 1>") + 5)
    with_banner = ident.identify(fr)
    assert with_banner.source == "banner" and with_banner.candidates == ["Line 1 <Area 1>"]
    fr[:66] = 0
    m = ident.identify(fr)
    w = localize.find_window(fr, MAC)            # no banner: measured from the frame row (here x 113: markers on it)
    assert m.source == "minimap" and m.minimap_box == (w.x, w.y, w.x + w.w, w.y + w.h) and m.candidates
    assert m.map_id is None or ident.names[m.map_id] in m.candidates
