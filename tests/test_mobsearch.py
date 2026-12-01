"""Whole-screen monster search (SpriteDetector.find_all) on live 1366x768 frames labelled by eye
(tests/fixtures/mobsearch/labels.json; tools/mobsearch_eval.py prints the per-frame numbers)."""
import importlib.util
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplebrain.perception.sprites import MaskedNCC, SpriteDetector, widen

ROOT = Path(__file__).resolve().parents[1]
MCW = ROOT / "assets" / "mcw"
_spec = importlib.util.spec_from_file_location("mobsearch_eval", ROOT / "tools" / "mobsearch_eval.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

pytestmark = pytest.mark.skipif(not (MCW / "maps" / "10002010" / "map.json").exists(), reason="needs assets/mcw")


@pytest.fixture(scope="module")
def frames():
    return E.load()


@pytest.fixture(scope="module")
def dets(frames):
    return {m: SpriteDetector.for_map(m, MCW, min_score=0.65) for m in {f["map"] for _, f, _ in frames}}


def test_masked_ncc_is_opencvs_masked_match():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (90, 140, 3), dtype=np.uint8), (5, 5), 0)
    t = img[30:52, 60:79].copy()
    m = np.zeros(t.shape[:2], np.uint8)
    cv2.ellipse(m, (9, 11), (9, 10), 0, 0, 360, 1, -1)
    ncc = MaskedNCC(img.shape, 30, 30)
    ncc.add(0, t, m, 0)
    ncc.image(img)
    ref = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED, mask=m)
    got = ncc.score(0)
    assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-3
    assert np.unravel_index(got.argmax(), got.shape) == (30, 60) and got.max() > 0.999


def test_widen_wraps_red_around_zero():
    assert widen([(100, 109)], 8) == [(92, 117)]
    assert sorted(widen([(165, 174)], 8)) == [(0, 2), (157, 179)]
    assert sorted(widen([(2, 10)], 8)) == [(0, 18), (174, 179)]


def test_find_all_finds_the_labelled_monsters_and_nothing_else(frames, dets):
    """2026-11-30 (before: find(frame, 692, above=692), 16 candidates: 52 of 78, 1.2 s a pass on the Ellinia maps).
    Measured: 76 of 78 fully visible, 0 false boxes. The two misses are Slimes pressed against another mob."""
    full = hit = false = 0
    for name, info, frame in frames:
        got = dets[info["map"]].find_all(frame, area=(0, 0, 1366, E.PLAY_H))
        pairs, _, bad = E.match(got, info["mobs"])
        full += sum(not m["partial"] for m in info["mobs"])
        hit += sum(not lab["partial"] for lab, _ in pairs)
        false += len(bad)
        assert all(lab["mob"] == h[1] for lab, h in pairs), name
    assert false == 0 and hit >= 75, (hit, full)


def test_find_all_takes_a_precomputed_hsv_and_reports_poses(frames, dets):
    name, info, frame = next(f for f in frames if f[0] == "field_live")
    d = dets[info["map"]]
    area = (0, 0, 1366, E.PLAY_H)
    plain = d.find_all(frame, area=area)
    shared = d.find_all(frame, area=area, hsv=cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    assert [(b, m) for b, m, _ in shared] == [(b, m) for b, m, _ in plain] and len(plain) == 6
    posed = d.find_all(frame, area=area, with_pose=True)
    assert [p[:3] for p in posed] == plain and all(p[3].anim in ("stand", "move", "hit1") for p in posed)
    b = plain[0][0]
    assert b not in [h[0] for h in d.find_all(frame, area=area, exclude=[b])]


def test_find_all_is_fast_enough_for_the_live_mirror(frames, dets):
    """Target: >= 5 passes a second on this Mac's CPU. Measured 90-160 ms (the game and other jobs running);
    the bound here is loose so a busy machine doesn't fail it."""
    name, info, frame = next(f for f in frames if f[0] == "field_live")
    d = dets[info["map"]]
    d.find_all(frame, area=(0, 0, 1366, E.PLAY_H))                 # builds the spectra (once per map)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        d.find_all(frame, area=(0, 0, 1366, E.PLAY_H))
        ts.append(time.perf_counter() - t0)
    assert min(ts) < 0.5, ts
