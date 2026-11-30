import pytest

from maplebrain.runtime.exp_meter import LEVEL_UP_READS, ExpMeter


def test_total_is_current_minus_start_and_a_misread_that_comes_back_adds_nothing():
    m = ExpMeter()
    for i, p in enumerate([27386, 27336, 27236, 27336, 27386, 27400]):
        m.update(float(i), p)
    assert m.total == 14


def test_level_up_keeps_what_was_gained_and_goes_on_from_the_new_number():
    m = ExpMeter()
    m.update(0.0, 63000)
    m.update(1.0, 63661)
    for i in range(LEVEL_UP_READS):
        m.update(2.0 + i, 6)
    m.update(10.0, 106)
    assert m.total == 661 + 100 and m.level_ups == 1


def test_a_short_low_misread_is_not_a_level_up():
    m = ExpMeter()
    m.update(0.0, 27000)
    for i in range(LEVEL_UP_READS - 1):
        m.update(1.0 + i, 2700)
    m.update(9.0, 27010)
    assert m.total == 10 and m.level_ups == 0


def test_unreadable_at_the_start_waits_for_the_first_number():
    m = ExpMeter()
    m.update(0.0, None)
    assert m.summary() == "session EXP: never read"
    m.update(100.0, 500)
    m.update(136.0, 510)
    assert m.elapsed == 36 and m.per_hour() == pytest.approx(1000)


def test_logs_once_per_window_with_session_and_last_5_min_rates():
    m = ExpMeter()
    lines = []
    for s in range(0, 601):                     # 100 EXP/min for 5 min, then 200 EXP/min
        pts = 1000 + (s * 100 // 60 if s <= 300 else 500 + (s - 300) * 200 // 60)
        if line := m.update(float(s), pts):
            lines.append(line)
    assert lines == ["EXP 500 this session = 6,000/hour; last 5 min 6,000/hour",
                     "EXP 1,500 this session = 9,000/hour; last 5 min 12,000/hour"]


def test_focus_pause_is_not_session_time():
    m = ExpMeter()
    m.update(0.0, 100)
    m.update(100.0, 200)
    m.pause(1000.0)
    m.update(1100.0, 200)
    assert m.elapsed == 100


# ---- with the HUD's level (and EXP %) read: the level is the truth, the guess only covers an unreadable level ----

def test_a_read_level_up_counts_even_when_the_overflow_is_over_half_the_old_points():
    """A big kill at the end of a level: 63,661 -> 40,000 points at the next level. The guess (5 reads under half the
    last points) never sees that; the level going 30 -> 31 does, on the first reading."""
    m = ExpMeter()
    m.update(0.0, 63000, level=30)
    m.update(1.0, 63661, level=30)
    m.update(2.0, 40000, level=31)
    m.update(3.0, 40100, level=31)
    assert m.level_ups == 1 and m.level == 31 and m.total == 661 + 100


def test_without_the_level_the_same_overflow_is_missed():
    m = ExpMeter()
    for i, p in enumerate([63000, 63661, 40000, 40100]):
        m.update(float(i), p)
    assert m.level_ups == 0


def test_a_stable_low_misread_is_no_level_up_while_the_level_reads_the_same():
    m = ExpMeter()
    m.update(0.0, 27000, level=12)
    for i in range(3 * LEVEL_UP_READS):
        m.update(1.0 + i, 2700, level=12)
    m.update(30.0, 27010, level=12)
    assert m.level_ups == 0 and m.total == 10 and m.misreads == 3 * LEVEL_UP_READS


def test_the_guess_still_works_while_the_level_is_unreadable():
    m = ExpMeter()
    m.update(0.0, 63000, level=30)
    m.update(1.0, 63661, level=None)
    for i in range(LEVEL_UP_READS):
        m.update(2.0 + i, 6)
    m.update(10.0, 106)
    assert m.level_ups == 1 and m.level == 31 and m.total == 661 + 100
    m.update(11.0, 110, level=31)              # the level, read again, confirms it
    assert m.level_ups == 1 and m.total == 661 + 104


def test_a_wrong_guess_is_undone_when_the_level_is_read_again():
    """A stable misread (the level unreadable meanwhile) is booked as a level-up; the next level read says 12 still."""
    m = ExpMeter()
    m.update(0.0, 27000, level=12)
    for i in range(LEVEL_UP_READS + 2):
        m.update(1.0 + i, 2700)
    assert m.level_ups == 1
    m.update(20.0, 27010, level=12)
    assert m.level_ups == 0 and m.level == 12 and m.total == 10


def test_a_level_that_goes_down_is_ignored():
    m = ExpMeter()
    m.update(0.0, 5000, level=18)
    m.update(1.0, 5100, level=13)              # not a level the character can drop to
    m.update(2.0, 5200, level=18)
    assert m.level_ups == 0 and m.total == 200 and m.misreads == 1


def test_points_that_disagree_with_the_pct_are_misreads():
    """Level 18 needs 13,716 (points / %, learned from the readings: 9,720 at 70.87 %). A points misread 9,120 with the
    HUD still at 70.87 % is dropped."""
    m = ExpMeter()
    for i, (p, pct) in enumerate([(9720, 70.87), (9720, 70.87), (9835, 71.70), (9835, 71.70)]):
        m.update(float(i), p, level=18, pct=pct)
    assert m.needed == pytest.approx(13716, abs=2)
    m.update(5.0, 9120, level=18, pct=71.70)
    m.update(6.0, 9840, level=18, pct=71.74)
    assert m.misreads == 1 and m.total == 120


def test_a_low_read_whose_pct_did_not_go_round_is_no_level_up_even_unguarded_by_the_level():
    m = ExpMeter()
    m.update(0.0, 9720, pct=70.87)
    for i in range(LEVEL_UP_READS + 1):
        m.update(1.0 + i, 720, pct=70.87)      # a lost leading digit; the % still says 70.87
    assert m.level_ups == 0 and m.misreads == LEVEL_UP_READS + 1


def test_the_recorded_level_up_from_hud_frames():
    """2026-11-27 17-02-19, read off the HUD crops: 11 at 99.36 % -> 12 at 0.34 %, booked at once."""
    import cv2
    import numpy as np
    from pathlib import Path
    from maplebrain.perception import hud, hudtext

    def frame(name):
        crop = cv2.imread(str(Path(__file__).parent / "fixtures" / "hudtext" / name))
        f = np.zeros((768, 1366, 3), np.uint8)
        f[736:736 + crop.shape[0], 300:300 + crop.shape[1]] = crop
        return f

    m = ExpMeter()
    for t, name in enumerate(["170219_f002640000.png", "170219_f002812000.png", "170219_f002814000.png",
                              "170219_f002840000.png"]):
        f = frame(name)
        m.update(float(t), hud.exp_points(f), level=hudtext.read_level(f).value, pct=hudtext.read_exp_pct(f).value)
    assert m.level_ups == 1 and m.level == 12 and m.misreads == 0
    p = [hud.exp_points(frame(n)) for n in ("170219_f002640000.png", "170219_f002812000.png",
                                            "170219_f002814000.png", "170219_f002840000.png")]
    assert m.total == (p[1] - p[0]) + (p[3] - p[2])
