"""The HUD's own text that hud.py doesn't read: the character level and the EXP percentage (1366x768 frames).

    LV. [1][8]        "EXP. 9,835 [71.70%]"

Both readers return a `Reading`: the value, or None when unsure (match the truth or abstain, never be confidently
wrong). Every reading must fill its measured layout exactly and every glyph must beat its runner-up by a margin.
Templates are cut from recorded frames by tools/hudtext/make_templates.py, which also says where each one came from;
tools/hudtext/measure.py measures the readers on whole sessions.

Known limits: no recorded frame shows a '7' in a level box; its template is drawn, fitted to an online screenshot
(tools/hudtext/make_templates.py DRAWN): a 7 off by a pixel still reads, one further off abstains. Three-digit levels use the measured box
pitch but were never seen. In the 6x7 EXP font two digits can differ by one pixel, so a dot that covers exactly that
pixel (8 -> 3) is read as the other digit; a reading over time (or ExpMeter's points/% check) has to catch that.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .hud import EXP_CELL, EXP_ROWS, EXP_TEXT, NUM_Y


def green_cols(frame, x0, x1, y=NUM_Y):
    """Columns of x0..x1 holding the HUD's green bracket colour (at least 2 lit rows).
    The same test as hud.py's original `_green_cols`, kept here so this module doesn't depend on
    a private helper of hud.py (Hagkal/maple-brain#4 replaces it)."""
    h = cv2.cvtColor(frame[y:y + EXP_ROWS, x0:x1], cv2.COLOR_BGR2HSV)
    return (((h[..., 0] >= 30) & (h[..., 0] <= 75) & (h[..., 1] > 45) & (h[..., 2] > 60)).sum(axis=0) >= 2)

ASSETS = Path(__file__).resolve().parents[2] / "assets"


@dataclass(frozen=True)
class Reading:
    """value None = abstained. score: the worst glyph's template score (TM_CCOEFF_NORMED); margin: the worst
    glyph's lead over its runner-up, as a share of how far apart those two templates are (1 = exactly its template,
    0 = a tie); why: what decided it (for logs and tests)."""
    value: object
    score: float
    margin: float
    why: str


# ---- level: white digits, one per orange box, the boxes centred under "LV." -----------------------------------------
LV_ROWS = (744, 757)        # the boxes' rows (13 px: every recorded frame, Mac and Windows)
LV_X = (300, 390)           # where the boxes can be: right of "LV.", left of the job/name text
LV_PITCH = 12               # an 11 px box + 1 px gap (Mac lossless: 329-339, 341-351; one box: 335-345)
LV_CENTER = 340.0           # the boxes are centred: 1 box 335-345, 2 boxes 329-351 (Mac); 328-350 (Windows fixtures)
LV_CENTER_TOL = 1.5         # (the Windows fixtures are rescaled by the capture: 1 px left of the Mac ones)
LV_MAX_DIGITS = 3
# Gates, from tools/hudtext/measure.py (2026-11-30) with the gates off, over 3,701 Mac frames in 4 sessions (levels 9,
# 11, 12, 18), 183 boxes of the Mac + Windows fixtures (digits 0-6, 8, 9) and the live mirror's lossless Lv 19. Digits
# a lossless frame shows (1, 8, 9) have exact-pixel templates (tools/hudtext/make_templates.py); the others are means.
#   right digit, Mac frames: score >= 0.973, lead >= 0.85; Windows fixtures (rescaled, JPEG): score >= 0.86, lead >= 0.10
#   leave-one-digit-out (a digit with no template; since 2026-12-01 every digit has one, the '7' drawn from an online
#   screenshot, see tools/hudtext/make_templates.py DRAWN): best other <= 0.920
#   (a sharp 9 without its template scores 0.920 as an 8: the two exact templates differ by 2 pixels)
LV_MIN_SCORE = 0.93         # above every unseen digit's 0.920, below every Mac read's 0.973
LV_MIN_MARGIN = 0.5         # lead; Mac reads >= 0.85 (the blurriest Windows 0s, 2s and 3s fall under it and abstain)
# The blob sweep (described for the % below; tests/test_hudtext.py) read no level wrong above score 0.93 / lead 0.73, and none passing both gates.

# ---- EXP %: "[71.70%]" in the 6x7 EXP font, between the green brackets after the points ----------------------------
PCT_X = (EXP_TEXT[0], EXP_TEXT[0] + 112)   # "EXP. 1,234,567 [100.00%]" ends ~110 px after the points start
PCT_FIRST = 4               # first digit cell = '[' + 4 (every recorded frame: 3-px '[' then a 1 px gap)
PCT_DOT_W = 4               # '.' takes 4 px (lit pixel at +1, bottom row)
PCT_SIGN_W = 7              # '%' takes 7 px, then 2 px to ']'
PCT_SPAN_1 = 35             # '[' to ']' (left edges) with one integer digit: 4 + 6 + 4 + 12 + 7 + 2
# Gates, same run: with templates cut from lossless Mac frames every % read on the 4 sessions scores >= 0.995 (digits,
# '.' and '%') with a lead >= 0.915, lossy video included; 0 wrong against 55 labels and the points/pct check.
# A blob sweep (1-2 px grey/dark/white dots over every glyph of 7 fixtures) found wrong reads scoring up to 0.93 when
# a blob spans a stroke and its background (70.87 -> 70.37 at 0.87): hence 0.97. What no gate can catch: a dot that
# hides exactly the 1-2 pixels by which this font tells two digits apart (8 -> 3: the upper-left stroke pixel) reads
# as the other digit at 0.98-0.997 - see tests/test_hudtext.py and the PR.
PCT_MIN_SCORE = 0.97
PCT_MIN_MARGIN = 0.7        # lead, as for the level; Mac reads >= 0.915
PCT_MIN_MARK = 0.97         # '.' and '%'; Mac reads >= 0.995

_tpl: dict = {}


def _separation(tpl) -> np.ndarray:
    """sep[a, b]: how alike templates a and b are (their own TM_CCOEFF_NORMED); NaN rows = unseen digits."""
    n = len(tpl)
    sep = np.full((n, n), np.nan, np.float32)
    for a in range(n):
        for b in range(n):
            if not (np.isnan(tpl[a]).any() or np.isnan(tpl[b]).any()):
                sep[a, b] = cv2.matchTemplate(tpl[a], tpl[b], cv2.TM_CCOEFF_NORMED)[0, 0]
    return sep


def _templates():
    if not _tpl:
        _tpl["level"] = np.load(ASSETS / "level_digits.npy")          # (10, 9, 9) float32, NaN = never seen
        g = np.load(ASSETS / "exp_pct_glyphs.npz")
        for k in ("digits", "dot", "pct"):                            # (10, 7, 6), (7, 4), (7, 7)
            _tpl[k] = g[k].astype(np.float32)
    if "level_sep" not in _tpl:
        _tpl["level_sep"], _tpl["digits_sep"] = _separation(_tpl["level"]), _separation(_tpl["digits"])
    return _tpl


def _rank(scores: dict, sep: np.ndarray) -> tuple:
    """(best key, best score, lead): the lead over the runner-up as a share of how far apart those two templates
    are themselves, (s1 - s2) / (1 - sep): 1 = the glyph is its template, 0 = a tie. In the 6x7 font 6, 8 and 9
    differ by 1-2 pixels, so a raw score difference would be tiny even for a perfect glyph."""
    order = sorted(scores, key=scores.get, reverse=True)
    best, second = order[0], order[1]
    return best, scores[best], (scores[best] - scores[second]) / max(1.0 - float(sep[best, second]), 1e-3)


def _orange_cols(frame) -> np.ndarray:
    y0, y1 = LV_ROWS
    hsv = cv2.cvtColor(frame[y0:y1, LV_X[0]:LV_X[1]], cv2.COLOR_BGR2HSV)
    # box orange: H 13-17, S 200-255, V 240+ (Mac lossless); JPEG edges H 5-25, S 120+
    o = (hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 150)
    return o.sum(axis=0) >= 5        # a box column: >= 5 of 13 rows orange even through a glyph's stroke


def level_boxes(frame) -> tuple[list[int], str]:
    """Left x of each digit box, or ([], why). The orange span must be exactly n boxes wide (+-1 px) and centred."""
    cols = np.nonzero(_orange_cols(frame))[0]
    if len(cols) == 0:
        return [], "no level boxes"
    x0, x1 = LV_X[0] + int(cols[0]), LV_X[0] + int(cols[-1])
    w = x1 - x0 + 1
    n = round((w + 1) / LV_PITCH)
    if not 1 <= n <= LV_MAX_DIGITS or abs(w - (LV_PITCH * n - 1)) > 1:
        return [], f"orange span {w} px is not a whole number of boxes"
    if len(cols) < w - 2 * n:                       # holes: not one solid run of boxes (a gap column per box allowed)
        return [], "orange span has holes"
    if abs((x0 + x1) / 2 - LV_CENTER) > LV_CENTER_TOL:
        return [], f"boxes centred at {(x0 + x1) / 2:.1f}, not {LV_CENTER}"
    pitch = (w + 1) / n
    return [x0 + round(i * pitch) for i in range(n)], f"{n} boxes"


def level_cell(frame, x) -> np.ndarray:
    """The box at x as matched: blue channel (white glyph ~255 on orange ~16), rows 745-755, 11 px wide."""
    return frame[LV_ROWS[0] + 1:LV_ROWS[1] - 1, x:x + 11, 0].astype(np.float32)


def _level_scores(cell, tpl) -> dict:
    if cell.std() < 1:
        return {}
    return {d: float(cv2.matchTemplate(cell, t, cv2.TM_CCOEFF_NORMED).max())   # best of the 3x3 1 px shifts
            for d, t in enumerate(tpl) if not np.isnan(t).any()}


def read_level(frame) -> Reading:
    """The character level from the HUD's "LV." boxes, or value None when unsure."""
    tpl = _templates()["level"]
    xs, why = level_boxes(frame)
    if not xs:
        return Reading(None, 0.0, 0.0, why)
    digits, worst, margin = "", 1.0, 1.0
    for i, x in enumerate(xs):
        sc = _level_scores(level_cell(frame, x), tpl)
        if not sc:
            return Reading(None, 0.0, 0.0, f"box {i} is flat")
        d, s, m = _rank(sc, _templates()["level_sep"])
        worst, margin = min(worst, s), min(margin, m)
        if s < LV_MIN_SCORE:
            return Reading(None, worst, margin, f"box {i}: best '{d}' scores {s:.2f} < {LV_MIN_SCORE}")
        if m < LV_MIN_MARGIN:
            return Reading(None, worst, margin, f"box {i}: '{d}' leads by {m:.2f} < {LV_MIN_MARGIN}")
        digits += str(d)
    if digits[0] == "0":
        return Reading(None, worst, margin, f"leading zero in {digits}")
    return Reading(int(digits), worst, margin, f"{len(xs)} boxes read")


# ---- EXP % ----------------------------------------------------------------------------------------------------------
def _pct_layout(n: int) -> list[tuple[str, int, int]]:
    """(kind, offset from '[', width) for "n integer digits . 2 digits %"."""
    cells, x = [], PCT_FIRST
    for _ in range(n):
        cells.append(("d", x, EXP_CELL))
        x += EXP_CELL
    cells.append((".", x, PCT_DOT_W))
    x += PCT_DOT_W
    for _ in range(2):
        cells.append(("d", x, EXP_CELL))
        x += EXP_CELL
    cells.append(("%", x, PCT_SIGN_W))
    return cells


def _read_pct_at(g, left, n) -> tuple:
    """(text, worst score, worst margin, why) for the layout starting at '[' = left in the grey row g."""
    t = _templates()
    text, worst, margin = "", 1.0, 1.0
    for kind, off, w in _pct_layout(n):
        cell = g[:, left + off:left + off + w]
        if cell.shape[1] != w or cell.std() < 1:
            return None, 0.0, 0.0, "cell off the row or flat"
        if kind == "d":
            sc = {d: float(cv2.matchTemplate(cell, t["digits"][d], cv2.TM_CCOEFF_NORMED)[0, 0]) for d in range(10)}
            d, s, m = _rank(sc, t["digits_sep"])
            worst, margin = min(worst, s), min(margin, m)
            if s < PCT_MIN_SCORE or m < PCT_MIN_MARGIN:
                return None, worst, margin, f"digit at +{off}: '{d}' {s:.2f}, lead {m:.2f}"
            text += str(d)
        else:
            s = float(cv2.matchTemplate(cell, t["dot" if kind == "." else "pct"], cv2.TM_CCOEFF_NORMED)[0, 0])
            worst = min(worst, s)
            if s < PCT_MIN_MARK:
                return None, worst, margin, f"'{kind}' at +{off} scores {s:.2f}"
            text += kind
    return text, worst, margin, "ok"


def read_exp_pct(frame) -> Reading:
    """The EXP percentage, e.g. 71.7, from the HUD's "[71.70%]", or value None when unsure."""
    x0, x1 = PCT_X
    cols = np.nonzero(green_cols(frame, x0, x1))[0]
    if len(cols) < 2:
        return Reading(None, 0.0, 0.0, "no green brackets")
    pieces = [x0 + int(p[0]) for p in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)]
    open_, close = pieces[0], pieces[-1]
    span = close - open_
    n = round((span - PCT_SPAN_1) / EXP_CELL) + 1
    if not 1 <= n <= 3 or abs(span - (PCT_SPAN_1 + EXP_CELL * (n - 1))) > 1:
        return Reading(None, 0.0, 0.0, f"brackets {span} px apart: no 'd.dd%' layout fills it")
    g = cv2.cvtColor(frame[NUM_Y:NUM_Y + EXP_ROWS], cv2.COLOR_BGR2GRAY).astype(np.float32)
    reads = []
    for dx in (0, -1, 1):                           # the '[' edge: JPEG blur moves it by a pixel
        text, s, m, why = _read_pct_at(g, open_ + dx, n)
        if text is not None:
            reads.append((s, m, text))
    if not reads:
        return Reading(None, 0.0, 0.0, why)
    reads.sort(reverse=True)
    s, m, text = reads[0]
    if any(r[2] != text for r in reads[1:]):
        return Reading(None, s, m, f"alignments disagree: {sorted({r[2] for r in reads})}")
    whole, frac = text[:-1].split(".")
    if len(whole) > 1 and whole[0] == "0":
        return Reading(None, s, m, f"leading zero in {text}")
    value = round(int(whole) + int(frac) / 100, 2)
    if value > 100:
        return Reading(None, s, m, f"{text} is over 100 %")
    return Reading(value, s, m, f"{n}-digit layout")
