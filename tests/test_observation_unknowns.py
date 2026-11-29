"""Review #6 / #8: an unknown reading is None with a reason (obs.blind), a carried-over one says how old it is, and
the brains treat None as unknown - no crash, no full-HP assumption. Plus the capabilities report."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from maplebrain import capabilities as caps_mod
from maplebrain.brain.actions import Stop, Tap
from maplebrain.brain.brain import Brain
from maplebrain.brain.v2.reflexes import Reflexes
from maplebrain.brain.v2.scene import Scene
from maplebrain.config import Config
from maplebrain.perception import hud
from maplebrain.perception.perceiver import (EXP_HOLD_S, MAX_CONFIRM_S, SLOT_HOLD_S, Observation, Perceiver)

FIX = Path(__file__).parent / "fixtures"
TAG = np.load(Path(__file__).parents[1] / "assets" / "self_tag_gray.npy")
HP_FRAME = "hp_30_of_66_two_mob_bars.png"
CFG = Config()
HP_KEY, PX, FEET = CFG.keys.hp_potion, 680.0, 579.0


def img(name):
    return cv2.imread(str(FIX / name))


def covered(frame):
    """The HUD's HP/MP text under a window (a tooltip / inventory dragged over it)."""
    f = frame.copy()
    f[hud.NUM_Y - 8:hud.NUM_Y + 16, hud.HP_TEXT[0] - 10:hud.MP_TEXT[1] + 10] = (40, 40, 40)
    return f


def perceiver(**kw):
    return Perceiver(Config(), TAG, log_caps=False, **kw)


# ------------------------------------------------------------------ the Observation itself
def test_a_fresh_observation_claims_nothing():
    o = Observation(t=0.0)
    for f in ("hp", "hp_raw", "mp", "hp_now", "hp_max", "mp_now", "mp_max", "hp_age_s", "mp_age_s", "exp_points",
              "hp_potions", "mp_potions", "lie_detector", "bar_mobs", "known_mobs", "sprite_mobs", "drops", "mobs"):
        assert getattr(o, f) is None, f
    assert o.blind == {}


def test_a_blank_screen_is_unknown_everywhere_with_reasons():
    o = perceiver().observe(np.zeros((768, 1366, 3), np.uint8), t=0.0)
    assert o.hp is None and o.hp_raw is None and o.mp is None and o.hp_now is None   # never 1.0
    assert o.exp_points is None and o.me is None and o.drops is None and o.mobs is None
    assert o.bar_mobs is None and o.known_mobs is None and o.sprite_mobs is None
    for f in ("hp", "mp", "exp_points", "me", "drops", "mobs", "bar_mobs", "known_mobs", "dot", "lie_detector"):
        assert f in o.blind and o.blind[f], f
    assert o.blind["mobs"].startswith("off:") and o.blind["lie_detector"].startswith("off:")


# ------------------------------------------------------------------ HUD numbers
def test_a_covered_hud_is_none_not_full_and_its_age_grows():
    p, frame = perceiver(), img(HP_FRAME)
    p.observe(frame, 0.0)
    o = p.observe(frame, MAX_CONFIRM_S)
    assert (o.hp_now, o.hp_max) == (30, 66) and o.hp_age_s == 0.0
    ages = []
    for t in (0.5, 0.8, 2.0):
        o = p.observe(covered(frame), t)
        assert o.hp is None and o.hp_raw is None and o.hp_now is None and o.hp_max is None
        assert "unreadable" in o.blind["hp"]
        ages.append(o.hp_age_s)
    assert ages == pytest.approx([0.5 - MAX_CONFIRM_S, 0.8 - MAX_CONFIRM_S, 2.0 - MAX_CONFIRM_S])
    o = p.observe(frame, 2.1)                   # uncovered: read at once (the max is the confirmed one)
    assert o.hp_now == 30 and o.hp_age_s == 0.0 and "hp" not in o.blind


def test_two_back_to_back_frames_do_not_confirm_a_max(monkeypatch):
    reads = iter([(10, 50), (10, 50), (10, 50)])
    monkeypatch.setattr(hud, "read_pair", lambda frame, span: next(reads) if span == hud.HP_TEXT else None)
    p, frame = perceiver(), np.zeros((768, 1366, 3), np.uint8)
    assert p.observe(frame, 0.00).hp is None
    assert p.observe(frame, 0.03).hp is None        # the same look twice
    assert p.observe(frame, 0.31).hp == pytest.approx(0.2)


def test_quickslot_majority_is_held_briefly_with_its_age(monkeypatch):
    monkeypatch.setattr(hud, "slot_filled", lambda frame, key: True)
    p, frame = perceiver(), np.zeros((768, 1366, 3), np.uint8)
    over = (1000, 650)                                   # the cursor over the quickslots: not readable
    assert p.observe(frame, 0.0).hp_potions is True
    o = p.observe(frame, 1.0, cursor=over)
    assert o.hp_potions is True and o.hp_potions_age_s == 1.0
    o = p.observe(frame, SLOT_HOLD_S + 0.5, cursor=over)
    assert o.hp_potions is None and o.blind["hp_potions"] == "cursor over the quickslots"


def test_exp_points_carry_their_age_and_expire(monkeypatch):
    seq = iter([100, 100, 101, None, None])
    monkeypatch.setattr(hud, "exp_points", lambda frame: next(seq))
    p, frame = perceiver(), np.zeros((768, 1366, 3), np.uint8)
    for t in (0.0, 0.1):
        assert p.observe(frame, t).exp_points is None    # 2 of 3 reads so far
    o = p.observe(frame, 0.2)
    assert o.exp_points == 100 and o.exp_points_age_s == 0.0
    o = p.observe(frame, 1.2)
    assert o.exp_points == 100 and o.exp_points_age_s == 1.0
    o = p.observe(frame, 0.2 + EXP_HOLD_S + 0.1)
    assert o.exp_points is None and "unreadable for" in o.blind["exp_points"]


# ------------------------------------------------------------------ the self tag
def test_a_missed_self_tag_still_fills_the_hud(monkeypatch):
    import maplebrain.perception.perceiver as pm
    monkeypatch.setattr(pm, "find_self", lambda *a, **k: None)
    spotter = SimpleNamespace(update=lambda *a: [((1, 2, 3, 4), 0.9)])
    p, frame = perceiver(drops=spotter), img(HP_FRAME)
    p.observe(frame, 0.0)
    o = p.observe(frame, MAX_CONFIRM_S)
    assert o.me is None and "self tag" in o.blind["me"]
    assert o.hp_now == 30 and o.dot is not None          # no early return
    assert o.drops is None and o.bar_mobs is None and "not looked" in o.blind["drops"]


def test_drops_none_without_a_spotter_and_a_list_with_one():
    frame = img(HP_FRAME)
    o = perceiver().observe(frame, 0.0)
    assert o.me is not None and o.drops is None and o.blind["drops"].startswith("off:")
    o = perceiver(drops=SimpleNamespace(update=lambda *a: [])).observe(frame, 0.0)
    assert o.drops == [] and "drops" not in o.blind      # looked, none there


# ------------------------------------------------------------------ the brains with None
def unknown_obs(t, **kw):
    o = Observation(t=t, me=(PX, FEET), bar_mobs=[], known_mobs=[], sprite_mobs=[], drops=[], dot=(100.0, 90.0),
                    exp_points=2000, hp_potions=True, mp_potions=True, scene_dx=0.0)
    for k, v in kw.items():
        setattr(o, k, v)
    return o


def test_brain_v1_never_takes_unknown_hp_for_full_or_empty():
    b = Brain(Config())
    for i in range(40):                                  # HP / MP never read: no crash, no stop, no potion
        acts = b.step(unknown_obs(i * 0.05))
        assert not any(isinstance(a, Stop) for a in acts)
        assert not any(isinstance(a, Tap) and a.key in (HP_POTION_KEY, MP_POTION_KEY) for a in acts)
    assert b.damaged_at < 0 and b.prev_hp_raw is None


def test_brain_v1_keeps_the_last_real_hp_as_the_damage_base_across_unknowns():
    b = Brain(Config())
    b.step(unknown_obs(0.0, hp=0.9, hp_raw=0.9, hp_now=90, hp_max=100))
    b.step(unknown_obs(0.05))                            # covered: no verdict
    assert b.prev_hp_raw == 0.9
    b.step(unknown_obs(0.10, hp=0.8, hp_raw=0.8, hp_now=80, hp_max=100))
    assert b.damaged_at == pytest.approx(0.10)


def test_brain_v1_low_hp_then_unknown_does_not_stop_on_a_guess():
    cfg = Config()
    b = Brain(cfg)
    acts = b.step(unknown_obs(0.0, hp_potions=False))
    assert not any(isinstance(a, Stop) for a in acts)
    low = cfg.safety.hp_stop - 0.05
    acts = b.step(unknown_obs(0.05, hp=low, hp_raw=low, hp_now=5, hp_max=100, hp_potions=False))
    assert any(isinstance(a, Stop) for a in acts)        # a real low read still stops


def test_brain_v1_unknown_mp_keeps_the_attack_key():
    b = Brain(Config())
    b.step(unknown_obs(0.0))
    assert b.attack_key == Config().keys.attack


def test_brain_v1_loot_by_sight_with_drops_unknown_waits():
    cfg = Config()
    cfg.perception.map_id, cfg.perception.loot_by_sight = 42, True
    b = Brain(cfg)
    for i in range(60):
        acts = b.step(unknown_obs(i * 0.05, drops=None, hp=1.0, hp_raw=1.0, hp_now=100, hp_max=100))
        assert not any(isinstance(a, Tap) and a.key == cfg.keys.pickup for a in acts)
    assert b.stats["loot_pickups"] == 0 and b.stats["walk_pickups"] == 0


HP_POTION_KEY, MP_POTION_KEY = CFG.keys.hp_potion, CFG.keys.mp_potion


class _Drv:
    def __init__(self):
        self.taps = []

    def tap(self, key, secs, after=0.0):
        self.taps.append(key)
        return True


def test_brain_v2_reflexes_and_scene_with_unknowns():
    from maplebrain.humanize import Humanizer
    r = Reflexes(Config(), Humanizer(seed=1), {"hp_potions": 0, "mp_potions": 0}, lambda m: None)
    o, drv = Observation(t=0.0, hp_potions=False, mp_potions=True), _Drv()
    assert r.step(0.0, o, drv) is None and drv.taps == []           # unknown HP: no stop, no drink
    assert r.attack_key(o) == Config().keys.attack
    s = SimpleNamespace(x=0.0, y=0.0, state="ground", platform=1)
    assert Scene.build(0.0, o, s, 1, reach=None).mobs == []        # no tracker: no crash


# ------------------------------------------------------------------ capabilities (review #8)
def test_capabilities_are_all_on_or_off_with_a_reason():
    c = caps_mod.capabilities()
    for k, v in c.items():
        if k == "platform":
            continue
        assert v == "on" or v.startswith("on: ") or (v.startswith("off: ") and len(v) > 6), (k, v)
    for k in ("torch", "cuda", "gpu_tracker", "pillow", "name_font", "banner_glyphs", "lie_detector_assets",
              "self_tag_asset", "hud_digit_assets", "capture"):
        assert k in c


def test_a_missing_part_shows_as_off(monkeypatch, tmp_path):
    from maplebrain.nav import banner, identify
    monkeypatch.setattr(banner, "GLYPHS", tmp_path / "banner_glyphs.npz")
    monkeypatch.setattr(identify, "NAME_FONT", tmp_path / "nofont.ttf")
    monkeypatch.setattr(caps_mod, "ASSETS", tmp_path)
    assert caps_mod._glyphs().startswith("off: banner_glyphs.npz missing")
    assert caps_mod._font().startswith("off: ")
    assert caps_mod._files(caps_mod.LIE_ASSETS, "x").startswith("off: missing lie_detector_panel.npy")


def test_a_perceiver_reports_its_readers_and_logs_them(caplog):
    with caplog.at_level("INFO", logger="maplebrain.capabilities"):
        p = Perceiver(Config(), TAG)
    c = p.capabilities
    assert c["reader.drops"].startswith("off:") and c["reader.tracker"].startswith("off:")
    assert c["reader.lie_detector"].startswith("off:") and c["reader.self_tag"].startswith("on")
    assert any(r.message.startswith("CAPABILITIES") for r in caplog.records)
    assert any("!! reader.drops: off:" in r.message and r.levelname == "WARNING" for r in caplog.records)
