"""Fixed-position HUD readings and game-drawn markers (all measured on Classic World, 1366x768)."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Screen areas that are UI, not world, per client layout. "windows" is upstream's (minimap, quest helper,
# chat, quickslots, status bar). "mac" was measured on Hagai's lossless Mac session 2026-11-28 (PR #6): the chat
# line starts at y~700, not 630, so the Windows mask hid our name tag on 5 of 278 frames low on the screen.
UI_LAYOUTS = {
    "windows": [(0, 0, 215, 195), (1140, 45, 1366, 160), (285, 630, 850, 768), (930, 620, 1085, 705),
                (285, 700, 1366, 768)],
    "mac": [(0, 0, 215, 200), (1140, 45, 1366, 160), (280, 700, 1090, 768), (1190, 550, 1366, 620)],
}
UI_RECTS = UI_LAYOUTS["windows"]
QUICKSLOT_RECT = (930, 620, 1085, 705)
SLOTS = {"shift": (942, 631), "insert": (977, 631), "home": (1012, 631), "pageup": (1047, 631),
         "ctrl": (942, 665), "delete": (977, 665), "end": (1012, 665), "pagedown": (1047, 665)}
SLOT_W, SLOT_H = 28, 25
MINIMAP_BOX = (4, 66, 210, 186)
_ui_cache: dict = {}


def set_ui_layout(name: str) -> None:
    """Choose the client's UI layout for `ui_mask` ("windows", upstream's default, or "mac"). Call once at
    startup; every reader that masks UI (tags, selfpos, motion, drops) follows it."""
    global UI_RECTS
    if name not in UI_LAYOUTS:
        raise ValueError(f"unknown UI layout {name!r}; known: {sorted(UI_LAYOUTS)}")
    UI_RECTS = UI_LAYOUTS[name]
    _ui_cache.clear()


def ui_mask(shape) -> np.ndarray:
    """1 where the pixel is game world, 0 where it's UI (the layout chosen by `set_ui_layout`)."""
    key = (shape[:2], tuple(UI_RECTS))
    if key not in _ui_cache:
        m = np.ones(shape[:2], np.uint8)
        for x0, y0, x1, y1 in UI_RECTS:
            m[y0:y1, x0:x1] = 0
        _ui_cache[key] = m
    return _ui_cache[key]


HP_TEXT = (505, 612)                 # x range of the HUD's "HP [409/783]" (the user, session 16: read the exact
MP_TEXT = (613, 720)                 # numbers, not the bar fill); "MP [10/359]"
NUM_Y = 740                          # the same 6x7 digit font and row as the EXP points
EXP_TEXT = (749, 740)                # first digit cell of the HUD's "EXP. 885 [51.57%]" points (left-aligned)
EXP_CELL, EXP_ROWS = 6, 7            # the digits and the '/' are monospaced: 6 px cells, 7 px tall
EXP_COMMA = 5                        # from 1,000 on the HUD groups thousands: "EXP. 1,012 [58.97%]", the "," takes 5 px
LIT = 120                            # grey level of ink: the text is ~180-255, the bar behind it ~60-110 ...
DIM_LIT = 0.4                        # ... unless the screen is dimmed (a menu fading in, 2026-11-28 f000070007: text
                                     # 128, '[' 86, background 35): then 40 % of the way from background to ink
# Where the text sits between its brackets, measured on the 278 lossless Mac frames of 2026-11-28 (native pixels)
# and the JPEG fixtures: a bracket is 2 px wide and its outer column is a full-height bar. "[258/630]": '[' bar at
# x 520, text x 524-565, ']' bar at 568. "EXP. 10,451 [": text x 749-783, '[' bar at 786.
OPEN_PAD, CLOSE_PAD, EXP_PAD = 4, 3, 2   # '[' bar -> text, text -> ']' bar, EXP text -> '[' bar (blank px + 1)
LAYOUT_TOL = 1                       # the glyph widths must add up to the bracket gap within 1 px, else abstain
MAX_DIGITS = 7                       # per number: 9,999,999
# Per-cell acceptance, measured on the cells of the right layout of every source we have:
#                                           best score min / median   lead over the runner-up min / median
#   278 lossless Mac frames, 5,142 cells           0.997 / 0.999            0.097 / 0.248
#   Windows PNG fixtures (self_normal, ...)         0.945 / 0.956            0.071 / 0.531
#   JPEG fixtures (hp_60_of_66, ...)                0.910 / 0.954            0.042 / 0.296
#   exp_points.npz / exp_points_comma.npz strips    0.873 / 0.97             0.042 / 0.19
# A lead of 0.10 can't be asked: '6', '8' and '9' differ in 2 of 42 pixels, so a perfect '6' leads '8' by 0.097
# and a blurred one by 0.04. The lead only turns away near-ties (under 0.03, below every right reading above).
# The score is what stops damage: on damaged copies (tests/test_hud.py, plus JPEG 20-50, blur, noise, 0.95-1.05x)
# a best of 0.6 let 2 wrong readings through (443/630 at 1.03x read as 113/630); 0.85 let none, even with no lead.
MIN_SCORE = 0.85
MIN_MARGIN = 0.03
_exp_digits = None
_slash = None
_pairs = None


@dataclass(frozen=True)
class Reading:
    """One HUD number. value: (cur, max) for read_pair_reading, an int for exp_points_reading, None when the
    reader abstains. score: the worst cell's template score; margin: the worst cell's lead over its runner-up
    (both 0 when nothing was matched). why: "ok", or why it abstained."""
    value: object
    score: float = 0.0
    margin: float = 0.0
    why: str = "ok"


# The HUD font as the game draws it: all 5,124 cells read on the lossless Mac frames of 2026-11-28 (native
# 1366x768, normal brightness) are exactly one of these bitmaps. assets/exp_digits.npy and hud_slash.npy were
# cut from older, blurred captures (JPEG / Windows) and fit those better; a cell is scored against both and keeps
# the better score per character. (With the blurred templates alone a clean '6' led '8' by only 0.04.)
_FONT = {
    "0": ".###.. #...#. #...#. #...#. #...#. #...#. .###..", "1": "..#... .##... ..#... ..#... ..#... ..#... ..#...",
    "2": ".###.. #...#. ....#. ...#.. ..#... .#.... #####.", "3": ".###.. #...#. ....#. ..##.. ....#. #...#. .###..",
    "4": "...#.. ..##.. .#.#.. #..#.. #####. ...#.. ...#..", "5": "#####. #..... #..... .###.. ....#. #...#. .###..",
    "6": ".###.. #...#. #..... ####.. #...#. #...#. .###..", "7": "#####. ....#. ....#. ....#. ...#.. ..#... ..#...",
    "8": ".###.. #...#. #...#. .###.. #...#. #...#. .###..", "9": ".###.. #...#. #...#. .####. ....#. #...#. .###..",
    "/": "...... ...#.. ...#.. ..#... ..#... .#.... .#....",
}


def _bitmap(rows: str) -> np.ndarray:
    return np.array([[255.0 if c == "#" else 64.0 for c in r] for r in rows.split()], np.float32)


def _templates() -> np.ndarray:
    """(2, 11, 42) unit zero-mean templates, 0-9 then '/': [0] blurred (assets/exp_digits.npy, hud_slash.npy),
    [1] crisp (_FONT). A dot product with a unit zero-mean cell is cv2's TM_CCOEFF_NORMED score."""
    global _exp_digits, _slash, _pairs
    if _pairs is None:
        _exp_digits = np.load(Path(__file__).resolve().parents[2] / "assets" / "exp_digits.npy")
        _slash = np.load(Path(__file__).resolve().parents[2] / "assets" / "hud_slash.npy")
        t = np.array([[*_exp_digits, _slash], [_bitmap(_FONT[ch]) for ch in "0123456789/"]], np.float64)
        t = t.reshape(2, 11, -1)
        t -= t.mean(axis=2, keepdims=True)
        _pairs = t / np.linalg.norm(t, axis=2, keepdims=True)
    return _pairs


def _green(frame, x0, x1, y=NUM_Y) -> np.ndarray:
    """The brackets' green ink, the one mask both readers use: hue 30-75, S > 45, V > 60. Lossless frames: the
    brackets are S 190, V >= 204 and nothing else in the text row is in that hue range; older JPEG frames: the '['
    is H 41-60, S 50-120. The digits are grey-white (S < 30), the bar's background blue-grey."""
    h = cv2.cvtColor(frame[y:y + EXP_ROWS, x0:x1], cv2.COLOR_BGR2HSV)
    return (h[..., 0] >= 30) & (h[..., 0] <= 75) & (h[..., 1] > 45) & (h[..., 2] > 60)


def _lit(g) -> float:
    """The ink threshold of a grey text row: LIT, or lower on a dimmed screen (DIM_LIT)."""
    bg, ink = np.percentile(g, (50, 99))
    return min(LIT, bg + DIM_LIT * (ink - bg))


def _brackets(frame, x0, x1, y=NUM_Y) -> list:
    """(first, last) full-height bar column of each green piece between x0 and x1, left to right. The green says
    where a bracket is; its bar (ink in >= 6 of 7 rows) says exactly where: JPEG keeps colour at half resolution
    and smears the green up to 2 px left of the bar (exp_24_56.jpg: green at 761-762, the bar at 763), while the
    bar's brightness stays put. A green piece without a bar is no bracket."""
    cols = np.nonzero(_green(frame, x0, x1, y).sum(axis=0) >= 2)[0]
    if len(cols) == 0:
        return []
    g = cv2.cvtColor(frame[y:y + EXP_ROWS], cv2.COLOR_BGR2GRAY)
    full = (g > _lit(g[:, x0:x1])).sum(axis=0) >= 6
    out = []
    for p in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1):
        bars = [x for x in range(x0 + p[0] - 1, x0 + p[-1] + 3) if 0 <= x < len(full) and full[x]]
        if bars:
            out.append((bars[0], bars[-1]))
    return out


def _number(n: int) -> list:
    """The cells of an n-digit number: "d" per digit, "," at each thousands place."""
    out = []
    for i in range(n):
        out.append("d")
        if i < n - 1 and (n - 1 - i) % 3 == 0:
            out.append(",")
    return out


def _width(cells) -> int:
    return sum(EXP_COMMA if c == "," else EXP_CELL for c in cells)


def _cell(cell, slash: bool) -> tuple[str, float, float]:
    """(char, best score, runner-up score) of one 6x7 cell: a digit cell against 0-9 (the runner-up may be the
    '/'), the slash's cell against the '/' (the runner-up is the best digit). A character's score is the better
    of its two templates."""
    v = cell.astype(np.float64).ravel()
    v -= v.mean()
    sc = (_templates() @ (v / np.linalg.norm(v))).max(axis=0).tolist()
    if slash:
        return "/", sc[10], max(sc[:10])
    o = np.argsort(sc[:10])[::-1]
    return str(o[0]), sc[o[0]], max(sc[o[1]], sc[10])


def _read_cells(g, x, cells, lit=LIT) -> Reading:
    """Read `cells` ("d", "/", ",") left to right from column x of the grey text row g (ink: > lit). value: the
    text, or None."""
    text, worst, thin = "", 1.0, 1.0
    for c in cells:
        if c == ",":                 # a comma: ink in the bottom 2 rows only (its first 4 columns: on blurred
            cell = g[:, x:x + EXP_COMMA - 1]          # captures the next digit bleeds into the 5th, exp_points_comma)
            if (cell[:5] > lit).sum() > 1 or (cell[5:] > lit).sum() == 0:
                return Reading(None, worst, thin, f"no ',' at x {x}")
            x += EXP_COMMA
            continue
        cell = g[:, x:x + EXP_CELL]
        if cell.shape[1] < EXP_CELL or cell.std() < 1:
            return Reading(None, 0.0, 0.0, f"blank cell at x {x}")
        ch, best, second = _cell(cell, c == "/")
        worst, thin = min(worst, best), min(thin, best - second)
        if best < MIN_SCORE:
            return Reading(None, worst, thin, f"cell at x {x} unclear: {ch} {best:.2f}")
        if best - second < MIN_MARGIN:
            return Reading(None, worst, thin, f"cell at x {x} ambiguous: {ch} leads by {best - second:.2f}")
        text += ch
        x += EXP_CELL
    return Reading(text, worst, thin)


def _int(s: str) -> int | None:
    return None if not s or (len(s) > 1 and s[0] == "0") else int(s)     # no leading zeros on the HUD


def _decide(found: list, fails: list, nothing: str) -> Reading:
    """One answer from the layouts that read: all agree, or abstain."""
    if found:
        if len({r.value for r in found}) > 1:
            vals = sorted({r.value for r in found})
            return Reading(None, max(r.score for r in found), 0.0, f"layouts disagree: {vals}")
        return max(found, key=lambda r: r.score)
    if fails:
        return max(fails, key=lambda r: r.score)
    return Reading(None, why=nothing)


_PAIRS = [(a, b, _number(a) + ["/"] + _number(b)) for a in range(1, MAX_DIGITS + 1) for b in range(a, MAX_DIGITS + 1)]


def read_pair_reading(frame, span) -> Reading:
    """The HUD's "[current/max]" text in x range `span` (HP_TEXT / MP_TEXT), value (cur, max) or None. Between
    a '[' and a ']' the glyph widths (6 px digits and '/', 5 px commas at thousands places only) must fill the gap
    within LAYOUT_TOL, every cell must match its template by MIN_SCORE and lead the runner-up by MIN_MARGIN, and
    cur <= max. Every bracket pair and layout that fits is read (stray green bits: the 'P' of "HP", the bar's
    edge); if two readings disagree it abstains."""
    x0, x1 = span
    br = _brackets(frame, x0, x1)
    if len(br) < 2:
        return Reading(None, why="no bracket pair")
    g = cv2.cvtColor(frame[NUM_Y:NUM_Y + EXP_ROWS], cv2.COLOR_BGR2GRAY).astype(np.float32)
    lit = _lit(g[:, x0:x1])
    found, fails = [], []
    for i, (left, _) in enumerate(br):
        for _, right in br[i + 1:]:
            first, last = left + OPEN_PAD, right - CLOSE_PAD           # the text's first and last column
            for a, b, cells in _PAIRS:
                w = _width(cells)
                if abs(w - (last - first + 1)) > LAYOUT_TOL:
                    continue
                for x in {first, last - w + 1}:                     # left- or right-aligned: both within 1 px
                    r = _read_cells(g, x, cells, lit)
                    if r.value is None:
                        fails.append(r)
                        continue
                    cur, mx = (_int(s) for s in r.value.split("/"))
                    if cur is None or mx is None or mx == 0 or cur > mx:
                        fails.append(Reading(None, r.score, r.margin, f"implausible {r.value}"))
                        continue
                    found.append(Reading((cur, mx), r.score, r.margin))
    return _decide(found, fails, "text width fits no layout")


def read_pair(frame, span) -> tuple[int, int] | None:
    """(current, max) from the HUD's "[current/max]" text in x range `span`, or None (see read_pair_reading)."""
    return read_pair_reading(frame, span).value


def exp_points_reading(frame) -> Reading:
    """The EXP points from the HUD text "EXP. 885 [51.57%]" (exact; the bar moves 1 px per ~0.9 % = 3-5 Stumps
    at lv ~13, perion6: most of our kills never moved it). The text starts at EXP_TEXT; the gap to the '['
    must be filled by n digits and their thousands commas within LAYOUT_TOL (one n at most fits), and every cell
    must pass MIN_SCORE / MIN_MARGIN. value: int or None."""
    x0, y0 = EXP_TEXT
    br = _brackets(frame, x0, x0 + _width(_number(MAX_DIGITS)) + EXP_PAD + 4, y0)
    if not br:
        return Reading(None, why="no '['")
    gap = br[0][0] - EXP_PAD - x0
    n = next((n for n in range(1, MAX_DIGITS + 1) if abs(_width(_number(n)) - gap) <= LAYOUT_TOL), None)
    if n is None:
        return Reading(None, why=f"a {gap} px gap fits no number")
    g = cv2.cvtColor(frame[y0:y0 + EXP_ROWS], cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = _read_cells(g, x0, _number(n), _lit(g[:, x0:x0 + gap + EXP_PAD]))
    if r.value is None:
        return r
    v = _int(r.value)
    return Reading(None, r.score, r.margin, f"leading zero: {r.value}") if v is None else Reading(v, r.score, r.margin)


def exp_points(frame) -> int | None:
    """The EXP points number from the HUD text, or None (see exp_points_reading)."""
    return exp_points_reading(frame).value


def slot_filled(frame, key) -> bool | None:
    """Is there an item in the quickslot of `key`? An empty slot is a bare light keycap (0 % coloured pixels on
    every recorded frame); a red potion covers ~25 %. When the last one is used the slot empties.
    None: `key` has no slot in this layout."""
    if key not in SLOTS:
        return None
    x, y = SLOTS[key]
    hsv = cv2.cvtColor(frame[y:y + SLOT_H, x:x + SLOT_W], cv2.COLOR_BGR2HSV)
    return bool(((hsv[..., 1] > 90) & (hsv[..., 2] > 60)).mean() >= 0.08)


def in_quickslots(p) -> bool:
    x0, y0, x1, y1 = QUICKSLOT_RECT
    return p is not None and x0 - 40 <= p[0] <= x1 + 40 and y0 - 60 <= p[1] <= y1 + 20


# Our minimap marker as the game draws it (lossless Mac frames, 2026-11-28: every one of 236 dots is exactly this):
# a yellow disc ('Y' H 25-28 S 187-222 V 254-255, 'y' its rim H 30 S 197 V 153) in a 1 px outline of grey 51 ('#').
# A dimmed screen scales all of it (f000500009: 'Y' V 189, 'y' 113, '#' 38), and a frame scaled down from 3440 px
# (tests/fixtures/minimap_perion.npz) blurs the outline to V 100-140 under a core of 230-255: so only the core and
# the outline count, and the outline is 'dark' relative to the core (V < DOT_RING_DARK x the core's median V).
_DOT = "..####.. .#yYYy#. #yYYYYy# #YYYYYY# #YYYYYY# #yYYYYy# .#yYYy#. ..####..".split()
DOT_BODY = np.array([[c == "Y" for c in r] for r in _DOT])
DOT_RING = np.array([[c == "#" for c in r] for r in _DOT])
DOT_BODY_MIN, DOT_RING_MIN, DOT_RING_DARK = 0.85, 0.9, 0.6    # core yellow / outline dark, of the best placement:
# on all 319 labeled msc-trainer frames + minimap_perion.npz, every dot scores core >= 0.96, outline >= 0.95; every
# other yellow blob with a core >= 0.85 has an outline <= 0.5 (a lone yellow 6x6 square: 0.8)


def _dot_fit(hsv, x, y) -> tuple[float, float]:
    """(body, ring): the share of the sprite's core ('Y') that is yellow and of its outline ('#') that is dark, with
    the sprite's corner at (x, y) of `hsv`; (0, 0) where it doesn't fit."""
    win = hsv[y:y + 8, x:x + 8]
    if x < 0 or y < 0 or win.shape[:2] != (8, 8):
        return 0.0, 0.0
    h, s, v = win[..., 0], win[..., 1], win[..., 2]
    yellow = (h >= 23) & (h <= 35) & (s > 120) & (v > 120)
    core = v[DOT_BODY & yellow]
    dark = float((v[DOT_RING] < DOT_RING_DARK * np.median(core)).mean()) if core.size else 0.0
    return float(yellow[DOT_BODY].mean()), dark


def minimap_dot(frame, box=MINIMAP_BOX):
    """Our yellow minimap marker (x, y) relative to the box's corner, or None unless exactly one marker is seen.
    A wider box (nav.localize: the whole canvas) keeps the same corner, so readings stay comparable.

    A marker is the _DOT sprite: a bright-yellow blob (hue 23-35, the party member's orange dot is hue 18-19) must
    fit the sprite's disc (DOT_BODY_MIN) inside its dark outline (DOT_RING_MIN). Size alone let yellow bits of the
    map art and the world through: Ellinia's minimap has an 8x1 yellow line, and the fixed box runs past narrower
    minimaps (The Forest of Wisdom) into the world, where a slime's yellow eye made a second 'dot' (2026-11-28).
    The box is searched 4 px wider so a dot on its edge is seen whole; its centre must be inside the box."""
    x0, y0, x1, y1 = box
    X0, Y0 = max(0, x0 - 4), max(0, y0 - 4)
    hsv = cv2.cvtColor(frame[Y0:y1 + 4, X0:x1 + 4], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array((23, 150, 180), np.uint8), np.array((35, 255, 255), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(m)
    dots = []
    for i in range(1, n):
        if st[i][4] < 6 or st[i][2] > 8 or st[i][3] > 8:
            continue
        cx, cy = int(round(ce[i][0] - 3.5)), int(round(ce[i][1] - 3.5))      # the sprite's corner, +-1 px
        fits = [_dot_fit(hsv, cx + dx, cy + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        if any(body >= DOT_BODY_MIN and ring >= DOT_RING_MIN for body, ring in fits):   # the sprite: a dot; the
            px, py = X0 + float(ce[i][0]) - x0, Y0 + float(ce[i][1]) - y0      # centroid: where (sub-px on rescaled
            if 0 <= px < x1 - x0 and 0 <= py < y1 - y0:                         # frames: 0.4 px = 6 map px, test_localize)
                dots.append((px, py))
    return dots[0] if len(dots) == 1 else None


# A mob's HP bar is drawn in a frame (lossless Mac frames, 2026-11-28): above the green a black, a white and a black
# row; under its 3 green rows one shading row, then black, white, black again; the same at its left end. Windows
# captures (fixtures/hp_30_of_66_two_mob_bars.png) draw it softer: dark rows ~70, white rows ~185. Each side counts
# by the median over the bar's columns of (white row's darkest channel - the darker rows' brightest), so a damage
# number over part of the bar doesn't hide it. On 9,882 green candidates of 324 msc-trainer frames + that fixture,
# all 68 real bars (labeled by eye) score >= 116 on their weaker side; everything else <= -25 (Ellinia's leaves:
# 100-300 green 'bars' a frame; a few leaves and snail shells have a dark-light edge above, none below).
BAR_FRAME_MIN = 80


def _bar_side(frame, x, w, dark1, light, dark2) -> float:
    if min(dark1, light, dark2) < 0 or max(dark1, light, dark2) >= frame.shape[0]:
        return -255.0
    f = frame[:, x:x + w].astype(np.int16)
    return float(np.median(f[light].min(axis=1) - np.maximum(f[dark1].max(axis=1), f[dark2].max(axis=1))))


def bar_frame(frame, bar) -> tuple[float, float]:
    """(above, below): how clearly the HP bar `bar` (x, y, w, h of its green) sits in the game's black-white-black
    frame on each side; both >= BAR_FRAME_MIN on a real bar."""
    x, y, w, h = (int(v) for v in bar[:4])
    return _bar_side(frame, x, w, y - 1, y - 2, y - 3), _bar_side(frame, x, w, y + h + 1, y + h + 2, y + h + 3)


def find_mob_bars(frame, hsv=None) -> list:
    """Green HP bars the game draws over mobs that have been hit: pure green, ~3px tall, inside the bar's
    black-white-black frame above and below (bar_frame). (x, y, w, h) of the green part. `hsv`: the frame
    already in HSV (cv2.COLOR_BGR2HSV), when the caller converted it for other readers too."""
    if hsv is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    g = ((hsv[:, :, 0] >= 55) & (hsv[:, :, 0] <= 65) & (hsv[:, :, 1] > 235) & (hsv[:, :, 2] > 180)).astype(np.uint8)
    g &= ui_mask(frame.shape)
    n, _, st, _ = cv2.connectedComponentsWithStats(g)
    bars = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if 2 <= st[i][3] <= 4 and 3 <= st[i][2] <= 70]
    return [b for b in bars if min(bar_frame(frame, b)) >= BAR_FRAME_MIN]


def bar_mob_box(bar) -> tuple:
    """The mob standing under an HP bar (the bar's left edge is fixed; its green part shrinks with HP)."""
    x, y, w, h = bar
    return (x - 10, y + 8, max(w, 30) + 20, 50)
