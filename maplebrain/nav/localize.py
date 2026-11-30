"""Where we are on the map: our minimap marker -> map coordinates -> the platform (or rope) under us.

The minimap window shows map.json's miniMap canvas 1:1 (one canvas px = 2**magnification map px); where the canvas
sits on screen depends on the map (Perion (6, 72), East Rocky Mountain I (30, 72): narrow minimaps are centred),
so it's found by template matching the canvas once. map = (canvas px + marker offset) * scale - (centerX, centerY);
the marker offset (our yellow dot is drawn ~7 minimap px above our feet) was fitted on 14444 recorded Perion
positions: 95 % land within 12 px of a floor, the rest on ropes (x 470 / -275).

The window doesn't always show the whole canvas. Ant Tunnel IV's canvas is 219x172, the window's picture 219x112, 1:1:
the game scrolls it up and down with the player (rows 0-111 at the top of the map, 60-171 in the lower right), though
East Rocky Mountain I shows all its 128 rows and nothing in map.json tells the two apart. So the window is measured
(find_window), never predicted from the canvas, and on such a map the canvas row at the window's top is followed every
tick (MinimapLocator.follow). `origin` stays the canvas' top-left on screen - above the window while scrolled - so
dot -> map is the same sum either way.
"""
import base64
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import Nav
from ..perception import hud

SEARCH = (0, 40, 470, 520)      # x0, y0, x1, y1: where the minimap window can be (Henesys' canvas is 431 px wide);
                                # the default of Layout.search - pass a Layout rather than patching this
BRIGHT = 170                    # the window's frame and panels; the picture inside is drawn dimmer
FRAME = 205                     # the frame row itself (~235, its rim 150-190): stops at the rim, not at bright scenery
EDGE = 50                       # a canvas' edge: this much darker than what's just outside it
FRAME_X = 3                     # the frame row runs this many px past the inside of the window on each side
MIN_OPAQUE = 200                # fewer opaque pixels than this can't place a canvas
SCROLL_STEP = 6                 # canvas rows the window can scroll between two ticks (a fall: ~2)
# The window from the banner above it (banner.find_banner): its inside starts BANNER_DX px right of the banner's
# background, is BANNER_DW px narrower and starts BANNER_DY px below it. Measured on the lossless Mac session
# 2026-11-29-00-30-31: 252 frames on 7 maps whose window find_window measured right, all to the pixel; the frame-row
# measurement got 26 others wrong (x 113 instead of 6: markers on the frame row).
BANNER_DX, BANNER_DW, BANNER_DY = 3, 6, 10
CENTRE_TOL = 2                  # a canvas narrower than the window sits centred in it, give or take this (px)
FIT_SLACK = 6                   # a canvas up to this much wider/taller than the measured window still fits in it: a marker
                                # on the frame row narrows the measurement (A Split Road 235 of 239, Perion 242 of 243)
PLACE_LEAD = 0.1                # a scrolled canvas' best spot must beat the best spot >= NMS px away by this much.
                                # Measured on the lossless session (see tests/test_mapstate.py): right spot 0.6-0.97,
                                # lead >= 0.2 on every frame where the window was in view; Kerning City's canvas on
                                # other maps' windows: leads 0.00-0.08
NMS = 3                         # spots this close to the best one are the same peak, not a rival


@dataclass
class Layout:
    """Where the minimap can be on one capture's 1366x768 picture. One per session, passed down instead of patching
    module globals. `search`: x0, y0, x1, y1 of the area the window can be in (None: SEARCH). msc-trainer's Mac
    frames have the window's top at y ~22, so it passes search=(0, 0, 470, 520)."""
    search: tuple | None = None

    def area(self) -> tuple:
        return self.search if self.search is not None else SEARCH       # read late: an old global patch still works


@dataclass
class Where:
    x: float                      # map coordinates of our feet
    y: float
    platform: int | None = None   # the platform we stand on (None: in the air / on a rope)
    rope: float | None = None     # the x of the rope we're on, if any


@dataclass
class Window:
    """The inside of the minimap window, on screen. The canvas sits centred in it, as tall as `h` at most; a narrower
    canvas leaves see-through strips beside it, pale or not depending on the scenery behind (The Rain-Forest East of
    Henesys: 144 px in 232, the long name widens the window), so a canvas' sides can't be measured from here."""
    x: int
    y: int
    w: int
    h: int


def find_window(frame, layout: Layout | None = None) -> Window | None:
    """Measure the minimap window. With the larger minimap's banner above it, in exact client pixels
    (banner.find_banner, banner.is_exact), the window's x, width and top come from the banner, the bottom from the bright row closing it; the frame row isn't used (a marker on it
    mis-measures it). Without one (compact minimap), from the frame row: see _window_from_frame. None: closed or
    covered."""
    from .banner import find_banner, is_exact
    b = find_banner(frame)
    if b is not None and is_exact(frame, b):
        return _window_from_banner(frame, b, layout)
    return _window_from_frame(frame, layout)


def _window_from_banner(frame, b: tuple, layout: Layout | None) -> Window | None:
    bx0, _, bx1, by1 = b
    x, w, y = bx0 + BANNER_DX, bx1 - bx0 - BANNER_DW, by1 + BANNER_DY
    y1 = (layout or Layout()).area()[3]
    if w < 50 or y + 20 >= min(y1, frame.shape[0]):
        return None
    g = cv2.cvtColor(np.ascontiguousarray(frame[y + 20:y1, x + 8:x + w - 8]), cv2.COLOR_BGR2GRAY)
    bottom = np.nonzero((g > BRIGHT).mean(1) > 0.9)[0]
    return Window(x, y, w, 20 + int(bottom[0])) if len(bottom) else None


def _window_from_frame(frame, layout: Layout | None = None) -> Window | None:
    """The first place in the search area with a dim area right under a bright frame row, closed by a bright row
    below. Top: a bright-to-dim step with no panel right under it (the title panel's own lines fail that); sides:
    where the frame row above ends, FRAME_X px outside the inside."""
    x0, y0, x1, y1 = (layout or Layout()).area()
    g = cv2.cvtColor(np.ascontiguousarray(frame[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    for y in range(2, g.shape[0] - 20):
        run = np.convolve((g[y - 1] - g[y]) > EDGE, np.ones(24), "same")
        xs = np.nonzero(run >= 20)[0]
        if len(xs) <= 15:
            continue
        mid = (int(xs[0]) + int(xs[-1])) // 2
        dark = np.nonzero(g[y - 2] <= FRAME)[0]                     # the frame row: ~235 across the whole window
        if mid in dark:
            continue
        a = int(dark[dark < mid].max()) + 1 if (dark < mid).any() else 0
        b = int(dark[dark > mid].min()) - 1 if (dark > mid).any() else g.shape[1] - 1
        c = (a + b) // 2                                            # always canvas, whatever strips lie beside it
        if b - a < 50 or (g[y:y + 8, c - 12:c + 12] > BRIGHT).mean() > 0.3:
            continue
        bottom = np.nonzero((g[y + 20:, a + 8:b - 8] > BRIGHT).mean(1) > 0.9)[0]
        if len(bottom):
            return Window(x0 + a + FRAME_X, y0 + y, b - a - 2 * FRAME_X + 1, 20 + int(bottom[0]))
    return None


@dataclass
class Placement:
    """Where a canvas sits on screen: `origin` its top-left (sub-pixel; above/left of the window when scrolled),
    `row`/`col` the canvas pixel at the window's top-left (0 when it isn't scrolled that way), `score` the
    correlation over the opaque pixels the window shows, `second` the best score >= NMS px away (-1: none)."""
    origin: tuple
    row: int
    col: int
    score: float
    second: float
    spot: tuple = (0, 0)          # the whole-pixel origin the sub-pixel one was refined from

    @property
    def lead(self) -> float:
        return self.score - self.second


def _span(c: int, s: int, w: int, near: int | None, step: int, tol: int, centre: bool) -> tuple:
    """One axis: the screen origins (lo, hi) a canvas `c` long can have in a window [s, s + w), and the window's
    span it is compared over (t0, t1). Longer than the window: it scrolls, origins s - (c - w) .. s; else it sits
    inside (centred or from the top), give or take `tol`. `near`: only origins within `step` of it."""
    if c > w + FIT_SLACK:
        lo, hi = s - (c - w), s
    elif centre:
        m = s + (w - c) // 2
        lo, hi = m - tol - max(c - w, 0), m + tol + max(c - w, 0)
    else:
        lo, hi = s - tol - max(c - w, 0), s + max(w - c, 0) + tol
    if near is not None:
        lo, hi = max(lo, near - step), min(hi, near + step)
    return lo, hi, max(s, lo), min(s + w, hi + c)


def _xcorr(img: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Valid-mode cross-correlation sum(img[k + p] * t[p]) by FFT, float64 (the sums below cancel: float32 can't)."""
    H, W = img.shape
    h, w = t.shape
    f = np.fft.irfft2(np.fft.rfft2(img, (H, W)) * np.conj(np.fft.rfft2(t, (H, W))), (H, W))
    return f[:H - h + 1, :W - w + 1]


def place(frame, win: Window, gray: np.ndarray, opaque: np.ndarray, near: tuple | None = None,
          step: int = SCROLL_STEP, canvas_bgr: np.ndarray | None = None) -> Placement | None:
    """Where the canvas (`gray` float, `opaque` bool) sits in the window `win`: every spot it can be at, scrolled in 2D
    (rows and columns) or not, compared over the window's picture only - never the game world around it. Correlation
    over the opaque pixels the window shows (the game's blend is gain + offset: correlation shrugs it off). `near`:
    (x, y) screen origin of the last placement: only spots within `step` of it (following a scroll). None: the window
    shows too few of the canvas' pixels to tell. `canvas_bgr`: given, the origin is refined to a fraction of a px."""
    ch, cw = gray.shape
    nx, ny = (None, None) if near is None else (round(near[0]), round(near[1]))
    xlo, xhi, tx0, tx1 = _span(cw, win.x, win.w, nx, step, CENTRE_TOL, True)
    ylo, yhi, ty0, ty1 = _span(ch, win.y, win.h, ny, step, CENTRE_TOL, False)
    if xlo > xhi or ylo > yhi or tx1 - tx0 < 8 or ty1 - ty0 < 8 or ty0 < 0 or tx0 < 0 \
            or ty1 > frame.shape[0] or tx1 > frame.shape[1]:
        return None
    t = cv2.cvtColor(np.ascontiguousarray(frame[ty0:ty1, tx0:tx1]), cv2.COLOR_BGR2GRAY).astype(np.float64) - 128.0

    def axis(c, lo, hi, t0, t1):                                   # canvas coords the spots cover, padded
        pb, pa = max(0, hi - t0), max(0, t1 - lo - c)
        k0 = t0 - hi + pb
        return pb, pa, k0, k0 + (hi - lo) + (t1 - t0)

    pby, pay, ky0, ky1 = axis(ch, ylo, yhi, ty0, ty1)
    pbx, pax, kx0, kx1 = axis(cw, xlo, xhi, tx0, tx1)
    m = np.pad(opaque.astype(np.float64), ((pby, pay), (pbx, pax)))[ky0:ky1, kx0:kx1]
    a = np.pad(gray.astype(np.float64) - 128.0, ((pby, pay), (pbx, pax)))[ky0:ky1, kx0:kx1] * m
    ones = np.ones_like(t)
    n = _xcorr(m, ones)
    sa, saa = _xcorr(a, ones), _xcorr(a * a, ones)
    sb, sbb, sab = _xcorr(m, t), _xcorr(m, t * t), _xcorr(a, t)
    var = (n * saa - sa * sa) * (n * sbb - sb * sb)
    ok = (n >= MIN_OPAQUE - 0.5) & (var > 1e-6)
    r = np.where(ok, (n * sab - sa * sb) / np.sqrt(np.where(ok, var, 1.0)), -1.0)
    j, i = np.unravel_index(int(np.argmax(r)), r.shape)
    best = float(r[j, i])
    if best <= -1.0:
        return None
    rest = r.copy()
    rest[max(j - NMS + 1, 0):j + NMS, max(i - NMS + 1, 0):i + NMS] = -1.0
    second = float(rest.max()) if rest.size else -1.0
    sx, sy = xhi - i, yhi - j                                      # spot (j, i) -> whole-pixel origin
    scrolled = ch > win.h + FIT_SLACK or cw > win.w + FIT_SLACK
    return Placement(_subpixel(frame, canvas_bgr, opaque, sx, sy, (tx0, ty0, tx1, ty1) if scrolled else None)
                     if canvas_bgr is not None else (float(sx), float(sy)), win.y - sy if ch > win.h + FIT_SLACK else 0,
                     win.x - sx if cw > win.w + FIT_SLACK else 0, best, second, (sx, sy))


def _subpixel(frame, canvas: np.ndarray, opaque: np.ndarray, sx: int, sy: int, span: tuple | None) -> tuple:
    """The origin to a fraction of a px around the whole-pixel spot (sx, sy): the canvas matched in colour within +-1
    px, then a parabola through the scores (Windows frames are scaled 3440 -> 1366: the picture sits a fraction of a
    px off from run to run; 1 minimap px is 16 map px). As before this module searched in 2D: a whole canvas over all
    its pixels (Nav.marker_dx/dy were fitted on Perion origins measured so); a scrolled one (`span`: the window's
    x0, y0, x1, y1) on the part the window shows, over its opaque pixels."""
    if span is None:
        c0, r0, (r1, c1) = 0, 0, canvas.shape[:2]
    else:
        tx0, ty0, tx1, ty1 = span                                   # canvas columns / rows inside the window
        c0, r0 = max(tx0 - sx, 0), max(ty0 - sy, 0)
        c1, r1 = min(tx1 - sx, canvas.shape[1]), min(ty1 - sy, canvas.shape[0])
    part = np.ascontiguousarray(canvas[r0:r1, c0:c1])
    o = opaque[r0:r1, c0:c1] if span is not None else np.ones(part.shape[:2], bool)
    y0, x0 = sy + r0 - 1, sx + c0 - 1
    if part.size == 0 or y0 < 0 or x0 < 0 or not o.any():
        return float(sx), float(sy)
    region = np.ascontiguousarray(frame[y0:y0 + part.shape[0] + 2, x0:x0 + part.shape[1] + 2])
    if region.shape[0] < part.shape[0] + 2 or region.shape[1] < part.shape[1] + 2:
        return float(sx), float(sy)
    kw = {} if o.all() else {"mask": np.ascontiguousarray(np.repeat(o[..., None].astype(np.uint8) * 255, 3, 2))}
    r = np.nan_to_num(cv2.matchTemplate(region, part, cv2.TM_CCOEFF_NORMED, **kw), nan=-1.0, posinf=-1.0, neginf=-1.0)
    dx = _peak(r[1, 0:3]) if r[1, 1] >= r[1].max() else 0.0
    dy = _peak(r[0:3, 1]) if r[1, 1] >= r[:, 1].max() else 0.0
    return sx + dx, sy + dy


def scroll_row(gray: np.ndarray, opaque: np.ndarray, view: np.ndarray, rows) -> tuple:
    """Which of `rows` of a canvas sits at the window's top: (correlation, row) of the best one, over the opaque pixels.
    `gray`/`opaque`: the canvas; `view`: the window's picture in gray, as wide as the canvas. (-1.0, 0): none could
    be compared. Markers lower the score but not the peak (Ant Tunnel IV: 0.66 at the right row, 0.54 one row off)."""
    h = view.shape[0]
    rows = np.asarray(list(rows), int)
    rows = rows[(rows >= 0) & (rows + h <= gray.shape[0])]
    if not len(rows):
        return -1.0, 0
    r = _row_corr(gray, opaque, view)[rows]
    if not np.isfinite(r).any():
        return -1.0, 0
    i = int(np.nanargmax(r))
    return float(r[i]), int(rows[i])


def _row_corr(gray: np.ndarray, opaque: np.ndarray, view: np.ndarray) -> np.ndarray:
    """scroll_row's score for every row at once: the correlation of the canvas rows [row, row + h) with `view` over
    the canvas' opaque pixels; NaN where fewer than MIN_OPAQUE pixels or a flat side. Sums over each window come from
    products with the view (canvas row k x view row i) summed along the diagonals k = row + i, in float64: the same
    numbers as np.corrcoef row by row (to ~1e-12), 10x faster on a 200-row canvas (2026-11-30, live mirror: the
    minimap fallback took 75 ms a frame)."""
    h = view.shape[0]
    n_rows = gray.shape[0] - h + 1
    o = opaque.astype(np.float64)
    a = gray.astype(np.float64) * o                     # canvas value where opaque, 0 elsewhere
    v = view.astype(np.float64)

    def diag(p):                                        # p[k, i] -> sum_i p[row + i, i] for every row
        out = np.zeros(n_rows)
        for i in range(h):
            out += p[i:i + n_rows, i]
        return out

    def window(col):                                    # col[k] -> sum over k in [row, row + h)
        c = np.concatenate(([0.0], np.cumsum(col)))
        return c[h:h + n_rows] - c[:n_rows]

    n = window(o.sum(1))
    sa, saa = window(a.sum(1)), window((a * a).sum(1))
    sb, sbb, sab = diag(o @ v.T), diag(o @ (v * v).T), diag(a @ v.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        va, vb = saa - sa * sa / n, sbb - sb * sb / n
        r = (sab - sa * sb / n) / np.sqrt(va * vb)
        flat = (va / n < 1e-12) | (vb / n < 1e-12)      # std < 1e-6 on either side, as before
    r[(n < MIN_OPAQUE) | flat | ~np.isfinite(r)] = np.nan
    return r


def _peak(v) -> float:
    """Parabola through three scores around a maximum -> the top's offset from the middle one (-0.5..0.5)."""
    if len(v) != 3:
        return 0.0
    d = v[0] - 2 * v[1] + v[2]
    return 0.0 if d >= 0 else float(np.clip(0.5 * (v[0] - v[2]) / d, -0.5, 0.5))


class MinimapLocator:
    def __init__(self, canvas: np.ndarray, center: tuple, magnification: int, cfg: Nav | None = None, navmap=None,
                 layout: Layout | None = None, bounds: dict | None = None):
        self.canvas, self.center, self.scale = canvas, center, 2 ** magnification
        self.cfg, self.navmap, self.layout = cfg or Nav(), navmap, layout or Layout()
        self.bounds = bounds                             # map.json vrBounds: a position outside them is refused
        self.origin = None                               # canvas top-left on screen, once found
        self.gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.opaque = np.ones(canvas.shape[:2], bool)    # the canvas' opaque pixels
        self.window = None                               # the measured Window the canvas was placed in
        self.view = None                                 # that Window, when it shows only part of the canvas (else None)
        self.row = 0                                     # scrolled: the canvas row at the window's top
        self.col = 0                                     # scrolled sideways: the canvas column at the window's left
        self.lost = False                                # the picture stopped matching: position unknown
        self.spot = (0, 0)                               # the whole-pixel origin of the last placement
        self.last = None                                 # the last Placement (score, lead) - for the log

    @classmethod
    def from_json(cls, m: dict, cfg: Nav | None = None, navmap=None, layout: Layout | None = None) -> "MinimapLocator":
        mm = m["miniMap"]
        png = np.frombuffer(base64.b64decode(mm["canvas"]), np.uint8)
        loc = cls(cv2.imdecode(png, cv2.IMREAD_COLOR), (mm["centerX"], mm["centerY"]), mm["magnification"], cfg, navmap,
                  layout, map_bounds(m))
        raw = cv2.imdecode(png, cv2.IMREAD_UNCHANGED)
        if raw.ndim == 3 and raw.shape[2] == 4:
            loc.opaque = raw[..., 3] > 0
        return loc

    @classmethod
    def for_map(cls, map_id: int, root: Path, cfg: Nav | None = None, navmap=None,
                layout: Layout | None = None) -> "MinimapLocator":
        import json
        m = json.loads((root / "maps" / str(map_id) / "map.json").read_text(encoding="utf-8"))
        return cls.from_json(m, cfg, navmap, layout)

    def reset(self) -> None:
        """Forget where the canvas was (a map change, a fade): placed again from scratch by calibrate."""
        self.origin, self.window, self.view, self.lost, self.last = None, None, None, False, None
        self.row, self.col, self.spot = 0, 0, (0, 0)

    @property
    def scrolls(self) -> bool:
        return self.view is not None

    def find_canvas(self, frame) -> tuple | None:
        """Screen (x, y) of the canvas' top-left corner, or None if it isn't clearly there. Only inside the measured
        window (find_window): a canvas wider or taller than it is searched at every scroll (row and column), and its
        best spot must lead the next by PLACE_LEAD - Kerning City's canvas was once placed at (57, 309), out in the
        game world, at 0.56. None also when the window is closed or covered."""
        win = find_window(frame, self.layout)
        if win is None:
            return None
        p = place(frame, win, self.gray, self.opaque, canvas_bgr=self.canvas)
        if p is None or p.score < self.cfg.canvas_score:
            return None
        h, w = self.canvas.shape[:2]
        scrolls = h > win.h + FIT_SLACK or w > win.w + FIT_SLACK
        if scrolls and p.lead < PLACE_LEAD:
            return None                                  # two scroll positions look alike: don't pick one
        self.window, self.view = win, (win if scrolls else None)
        self.row, self.col, self.last, self.spot = p.row, p.col, p, p.spot
        return p.origin

    def calibrate(self, frame) -> bool:
        """Find the canvas (call until it returns True; afterwards the position is kept). Also after `lost`."""
        if self.origin is None or self.lost:
            found = self.find_canvas(frame)
            if found is not None or not self.lost:
                self.origin = found
            self.lost = self.lost and found is None
        return self.origin is not None and not self.lost

    def follow(self, frame) -> None:
        """Every tick, scrolled or not: the canvas must still be where it was, or within SCROLL_STEP of it when the
        window scrolls (~1 ms). No match (a portal, another map - a minimap that doesn't scroll was never checked
        again before - the window covered) -> `lost`, no position until calibrate finds it again."""
        if self.window is None or self.origin is None or self.lost:
            return
        p = place(frame, self.window, self.gray, self.opaque, near=self.origin,
                  step=SCROLL_STEP if self.view is not None else 1)
        if p is None or p.score < self.cfg.canvas_score:
            self.lost = True
            return
        # whole-pixel moves only: the sub-pixel fraction is the capture's, measured once by calibrate
        self.origin = (self.origin[0] + (p.spot[0] - self.spot[0]), self.origin[1] + (p.spot[1] - self.spot[1]))
        self.row, self.col, self.last, self.spot = p.row, p.col, p, p.spot

    def dot_box(self) -> tuple:
        """The minimap area to look for our dot in: hud.MINIMAP_BOX's corner (obs.dot stays relative to it), out to
        the canvas' far edges (Perion's canvas is 243 px wide: the right 40 px fell outside the old box). Not past
        them: below Perion's canvas (y > 157) is game world - something yellow there made a second 'dot'."""
        if self.origin is None:
            return hud.MINIMAP_BOX
        h, w = self.canvas.shape[:2]
        bottom = self.origin[1] + h if self.view is None else min(self.origin[1] + h, self.view.y + self.view.h)
        right = self.origin[0] + w if self.view is None else min(self.origin[0] + w, self.view.x + self.view.w)
        return (*hud.MINIMAP_BOX[:2], int(right + 2), int(bottom + 2))

    def to_map(self, dot, check: bool = True) -> tuple | None:
        """obs.dot (relative to hud.MINIMAP_BOX's corner) -> map (x, y) of our feet. None also when it falls outside
        the map's vrBounds (`check`): a canvas placed wrong, or another map's - never a confident wrong position."""
        if dot is None or self.origin is None or self.lost:
            return None
        bx, by = hud.MINIMAP_BOX[:2]
        cx = dot[0] + bx - self.origin[0] + self.cfg.marker_dx
        cy = dot[1] + by - self.origin[1] + self.cfg.marker_dy
        p = (cx * self.scale - self.center[0], cy * self.scale - self.center[1])
        return p if not check or in_bounds(p, self.bounds) else None

    def where(self, dot) -> Where | None:
        p = self.to_map(dot)
        if p is None:
            return None
        w = Where(*p)
        if self.navmap is not None:
            plat = self.navmap.platform_at(*p)
            if plat is not None:
                w.platform = plat.id
            else:
                r = self.navmap.rope_at(*p)
                w.rope = r.x if r is not None else None
        return w


BOUNDS_SLACK = 60   # map px a position may stray past vrBounds: the marker's fit is +-12 px of a floor (see top), and
                    # 1 minimap px is 16 map px (magnification 4); a camera-bound edge with a platform at it


def map_bounds(m: dict) -> dict | None:
    """The map's vrBounds (map.json), or - 9 maps have none - the footholds' extent; None if neither."""
    vr = m.get("vrBounds")
    if vr:
        return vr
    fh = m.get("footholds") or {}
    fh = list(fh.values()) if isinstance(fh, dict) else fh
    xs = [v for f in fh for v in (f.get("x1"), f.get("x2")) if v is not None]
    ys = [v for f in fh for v in (f.get("y1"), f.get("y2")) if v is not None]
    if not xs:
        return None
    return {"left": min(xs), "top": min(ys) - 600, "right": max(xs), "bottom": max(ys)}   # 600: room to jump/climb


def in_bounds(p: tuple, bounds: dict | None, slack: float = BOUNDS_SLACK) -> bool:
    """Whether map position `p` lies in `bounds` (vrBounds), give or take `slack`. No bounds: can't check, True."""
    if bounds is None:
        return True
    x, y = p
    return (bounds["left"] - slack <= x <= bounds["right"] + slack
            and bounds["top"] - slack <= y <= bounds["bottom"] + slack)
