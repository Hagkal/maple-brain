"""The text of name tags (other players, pets, NPCs, mobs once hit), read letter by letter.

**The tag.** A name is drawn in one exact colour (players and pets white, NPCs yellow) on a box that darkens what is
under it to ALPHA = 95/255: white text under another tag's box comes out exactly (95, 95, 95). The box is BOX_H = 16
rows; capitals start CAP_Y = 3 rows below its top (a mob's name, beside its "Lv. n" box, 5 rows). The font is a
bitmap with no antialiasing, so on a lossless 1:1 frame every letter pixel is exact, and so is where each letter
sits: the gap between two letters is the first one's right bearing plus the second's left bearing (plus 3 columns
for a space), and the box starts BOX_PAD_L + the first letter's left bearing before it and ends BOX_PAD_R + the last
letter's right bearing after the last one. Lossy frames (video) read nothing: their letters aren't exact.

**Not the banner's font.** The minimap banner's letters (nav/banner.py) are bolder and wider; on real tags they match
nothing. Tags have their own letters (`assets/tag_glyphs.npz`) and spacing (`assets/tag_spacing.json`), cut and
fitted by `tools/tag_glyphs.py` from tags a person read, and read with banner's machinery: a line splits into runs of
inked columns, each run is the sequence of letters covering it exactly (MAX_ERR = 0: any difference is something
else drawn there). docs/TAG_LETTERS.md lists the letters not harvested yet.

**Whole or not.** Tags overlap (a pet's under ours, a crowd in town), and sprites, ladders and the screen edge cut
them. A tag's text is given only when it is whole: its letters follow each other exactly as the font spaces them,
its box's left and right edges are seen exactly where its first and last letters put them, its top and bottom edges
darken over its own columns, nothing is drawn over it, no other ink of its colour is inside its box (another tag's
letters there would be greyed), no covered letters sit just outside it (a box over its end), and it has at least
MIN_LETTERS letters. Otherwise `text` is None and `why` says why; `letters` still has what was read, `?` for each run
no letters explain. A capital I has not been seen yet; if it is one column like l, it reads as l (`canon`).

Measured with tools/tag_eval.py on 200 labelled crops (lossless session 2026-11-28 and live snaps): of 106 whole
names, 79 read right, 27 abstained, none wrong; ~9 ms a find_tags box. 122 of the crops (64 names: 50 right, 14
abstained) are public; the 78 showing other players' names are kept out of git (tests/fixtures/README.md). On
1633 boxes of the lossy 2026-11-27 sessions: no name given.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..nav.banner import Glyphs, _runs, load_glyphs as _load_glyphs, save_glyphs as _save_glyphs

ROOT = Path(__file__).resolve().parents[2]
GLYPHS = ROOT / "assets" / "tag_glyphs.npz"
SPACING = ROOT / "assets" / "tag_spacing.json"   # letters' bearings and the space's width (tools/tag_glyphs.py)

COLORS = {"white": (255, 255, 255), "yellow": (0, 255, 255)}   # BGR, exact
COVERED = (95, 95, 95)       # white text under another tag's box
ALPHA = 95 / 255             # what a tag's box leaves of the picture under it
BOX_H = 16                   # the box's rows
CAP_Y = 3                    # capitals' first row, below the box's top: players, pets, NPCs
CAP_YS = (3, 5)              # ... mobs' tags (name beside a "Lv. n" box) print 2 rows lower in the same box
CELL = 12                    # a line's rows from the capitals' top (holds descenders: 11 used)
BOX_PAD_L = 2                # the box's inside starts this far left of the first letter's left bearing
BOX_PAD_R = 3                # ... and ends (first column past it) this far right of the last letter's right bearing
MOB_PAD_R = 1                # a mob's name box ends a column further right
MIN_LETTERS = 3              # a name has at least this many (a lone letter is more likely scenery)
NAME_MIN = 0.6               # find_name: share of a known name's letter pixels that must be seen (white or grey)
NAME_EXTRA = 1.5             # ... at most this many other inked pixels in its cells, per letter pixel (a white
                             # window: ~3; another tag's letters over ours: ~1)
NAME_BOX = 0.5               # ... and where the picture is lit enough, its box's top and bottom edges darken
NAME_TRIES = 20              # candidates looked at, best first
NAME_LETTERS = 3             # ... with at least this many of its letters whole (white or grey, every pixel)
NAME_LETTER_SHARE = 0.6      # ... and at least this share of them (names share letters: "Brown Puppy" scored 0.64
                             # on two other players' overlapping tags, 3 letters whole: f000212005)
MAX_ERR = 0.0                # a letter matches only exactly
ALIKE = {"I": "l"}
GROW = 7                     # a find_tags box is widened while its line's letters go on (gaps up to 6: a space is 4-5)

EDGE_DARK = 0.7              # a box edge: inside / outside at most this (one box: ALPHA = 0.37; textures vary it)
EDGE_AGREE = 0.8             # ... in at least this share of the rows where the outside is lit enough to tell
EDGE_LIT = 12                # (an outside pixel darker than this can't show the box's darkening: 19 -> 7 still does)
EDGE_SHARE = 0.35            # ... and those rows are at least this share of the box's height (letters hide some)
TOP_MIN_COLS = 8             # box_top: lit edge columns needed to see the box at all
TOP_SHARE = 0.6              # a box top: this share of the lit columns' top and bottom edges darken
TOP_TRY = 0.25               # rows tried as a box top (tags side by side can stand a row or two apart; each whole
                             # tag must then show TOP_SHARE over its own columns)
OVER_COLS = 2                # a whole tag's box has fewer columns than this with something drawn over it
OVER_LIT = 48                # (looked at only where the outside is at least this bright: dark ratios are coarse)
EDGE_MIN_ROWS = 5


def canon(text: str) -> str:
    """A name as tags can be compared with it: alike letters as one (spaces are kept: tags show them)."""
    return "".join(ALIKE.get(c, c) for c in text)


def load_glyphs(path: Path | None = None) -> Glyphs:
    """The shipped tag letters. Missing is an error, not an empty set (every tag would silently abstain)."""
    path = GLYPHS if path is None else path
    if not Path(path).exists():
        raise FileNotFoundError(f"tag letters missing: {path} (tools/tag_glyphs.py builds them)")
    return _load_glyphs(path)


def save_glyphs(glyphs: Glyphs, path: Path = GLYPHS) -> None:
    _save_glyphs(glyphs, path)


def load_spacing(path: Path | None = None) -> dict:
    """{lb: {letter: columns}, rb: {...}, space: columns}: the gap between letters of two runs is rb[a] + lb[b], plus
    `space` between words."""
    path = SPACING if path is None else path
    if not Path(path).exists():
        raise FileNotFoundError(f"tag spacing missing: {path} (tools/tag_glyphs.py builds it)")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_spacing(spacing: dict, path: Path = SPACING) -> None:
    Path(path).write_text(json.dumps(spacing, indent=1) + "\n", encoding="utf-8")


def _explain(piece: np.ndarray, flat, max_err: float = MAX_ERR) -> str | None:
    """The letters that cover the run `piece` end to end, each within `max_err` of a form (0: exactly); the closest
    such reading. banner._explain with the tolerance as a parameter (banner's is fixed at its own 12 %)."""
    w_all = piece.shape[1]
    cost = [float("inf")] * (w_all + 1)
    back: list = [None] * (w_all + 1)
    cost[0] = 0.0
    for x in range(w_all):
        if cost[x] == float("inf"):
            continue
        for ch, f, ink in flat:
            w = f.shape[1]
            if x + w > w_all:
                continue
            d = int((piece[:, x:x + w] != f).sum())
            if d <= max_err * ink and cost[x] + d / ink < cost[x + w]:
                cost[x + w], back[x + w] = cost[x] + d / ink, (x, ch)
    if cost[w_all] == float("inf"):
        return None
    out, x = [], w_all
    while x > 0:
        x, ch = back[x]
        out.append(ch)
    return "".join(reversed(out))


# --------------------------------------------------------------------------------------------------------- geometry

def box_top(frame, ink, x0: int, x1: int, rows: tuple[int, int]) -> tuple[int, float] | None:
    """The tag box's top row over columns x0..x1 (frame coordinates), looked for in rows[0]..rows[1], and the share
    of columns whose top and bottom edges both darken the picture (inside / outside <= EDGE_DARK), among the columns
    lit enough to show it (outside >= EDGE_LIT; at least TOP_MIN_COLS of them, else it can't be seen: None)."""
    tops = box_tops(frame, ink, x0, x1, rows)
    return max(tops, key=lambda t: t[1]) if tops else None


def box_tops(frame, ink, x0: int, x1: int, rows: tuple[int, int]) -> list[tuple[int, float]]:
    """box_top's score for every row tried (rows where too few columns are lit are left out)."""
    h = frame.shape[0]
    c0, c1 = max(0, x0), min(frame.shape[1], x1)
    r0, r1 = max(0, rows[0] - 1), min(h, rows[1] + BOX_H + 1)
    if c1 <= c0 or r1 <= r0:
        return []
    v = frame[r0:r1, c0:c1].max(-1).astype(np.float32)          # only the rows and columns looked at
    k = ink[r0:r1, c0:c1]
    out = []
    for t in range(max(1, rows[0]), rows[1] + 1):
        if t + BOX_H >= h:
            continue
        i = t - r0
        a, b, c, d = v[i - 1], v[i], v[i + BOX_H - 1], v[i + BOX_H]
        ok = ~k[i - 1] & ~k[i] & ~k[i + BOX_H - 1] & ~k[i + BOX_H]
        top_lit, bot_lit = ok & (a >= EDGE_LIT), ok & (d >= EDGE_LIT)
        n = int(top_lit.sum() + bot_lit.sum())
        if n < TOP_MIN_COLS:
            continue
        hit = (((b + 0.5) / (a + 0.5) <= EDGE_DARK) & top_lit).sum() + (((c + 0.5) / (d + 0.5) <= EDGE_DARK) & bot_lit).sum()
        out.append((t, float(hit / n)))
    return out


def box_edges(frame, top: int, x0: int, x1: int, ink=None) -> list[tuple[int, str]]:
    """Vertical box edges between columns x0..x1 on a box whose top row is `top`: (column, "L" | "R"). "L": the box
    starts at this column; "R": the box ended in the column before. An edge darkens (L) or lightens (R) the picture
    by at least EDGE_DARK in most of the box's rows, and not in the rows just above and below it (a ladder's or a
    wall's edge goes on there). Columns of letters are looked past (the next column out)."""
    h, w = frame.shape[:2]
    v = frame.max(-1).astype(np.float32)
    skip = (frame == 255).all(-1) if ink is None else ink.copy()
    for bgr in COLORS.values():
        skip |= (frame == np.array(bgr, np.uint8)).all(-1)
    skip |= (frame == np.array(COVERED, np.uint8)).all(-1)
    rows = np.arange(top + 1, min(h, top + BOX_H - 1))
    outs = np.array([r for r in (top - 2, top - 1, top + BOX_H, top + BOX_H + 1) if 0 <= r < h], int)
    out = []
    for c in range(max(2, x0), min(w - 1, x1)):
        for kind in ("L", "R"):
            if kind == "L":                              # outside: c-1 (or c-2 past a letter), inside: c
                o, i = v[rows, c - 1].copy(), v[rows, c]
                far = skip[rows, c - 1]
                o[far] = v[rows, c - 2][far]
                ok = (~skip[rows, c - 1] | (far & ~skip[rows, c - 2])) & ~skip[rows, c]
                oo, oi = v[outs, c - 1], v[outs, c]
            else:                                        # inside: c-1 (or c-2), outside: c
                i, o = v[rows, c - 1].copy(), v[rows, c]
                far = skip[rows, c - 1]
                i[far] = v[rows, c - 2][far]
                ok = (~skip[rows, c - 1] | (far & ~skip[rows, c - 2])) & ~skip[rows, c]
                oi, oo = v[outs, c - 1], v[outs, c]
            lit = ok & (o >= EDGE_LIT)
            if lit.sum() < max(EDGE_MIN_ROWS, EDGE_SHARE * len(rows)):
                continue
            dark = (i[lit] + 0.5) / (o[lit] + 0.5) <= EDGE_DARK
            if dark.mean() < EDGE_AGREE:
                continue
            lit_out = oo >= EDGE_LIT
            if lit_out.sum() >= 2 and np.median((oi[lit_out] + 0.5) / (oo[lit_out] + 0.5)) <= EDGE_DARK:
                continue                                 # the step goes on above and below: not the box's
            out.append((c, kind))
    return out


def drawn_over(frame, top: int, x0: int, x1: int) -> list[int]:
    """Columns x0..x1 of a box (top row `top`) where something is drawn over it: both its top and bottom edges are
    lit enough to show the box's darkening, and neither does (a ladder, a sprite, a window). A character standing on
    the tag only breaks the top edge. `x0`: the box's first column, `x1`: the first past it."""
    h, w = frame.shape[:2]
    if top < 1 or top + BOX_H >= h:
        return []
    v = frame.max(-1).astype(np.float32)
    cols = np.arange(max(0, x0 + 1), min(w, x1 - 1))     # the box's corners are cut by a pixel

    def fits(inside, outside):                           # darkened (by this box, maybe over another one)
        return (outside < OVER_LIT) | ((inside + 0.5) / (outside + 0.5) <= EDGE_DARK)

    top_ok = fits(v[top, cols], v[top - 1, cols])
    bot_ok = fits(v[top + BOX_H - 1, cols], v[top + BOX_H, cols])
    return [int(c) for c, t, b in zip(cols, top_ok, bot_ok) if not t and not b]


@dataclass(eq=False)
class Line:
    """A tag line's letters. `ink`: frame-sized mask of the tag colour in the find_tags box's rows, over the columns
    its letters reach; `top`: the box's top row, None when it wasn't seen; `mask(cap)`: CELL rows from `cap` rows
    below `top` (frame columns)."""
    ink: np.ndarray
    color: str
    ink_top: int
    x0: int
    x1: int
    top: int | None
    top_share: float
    tops: list = field(default_factory=list)      # [(top row, share)] every row tried, best first

    def mask(self, cap: int = CAP_Y) -> np.ndarray:
        if self.top is None:
            raise ValueError("no box top: no line rows")
        return self.mask_at(self.top, cap)

    def mask_at(self, top: int, cap: int = CAP_Y) -> np.ndarray:
        m = self.ink[top + cap:top + cap + CELL]
        return np.pad(m, ((0, CELL - m.shape[0]), (0, 0))) if m.shape[0] < CELL else m


def tag_line(frame, box) -> Line | None:
    """The letters inside a find_tags box (x, y, w, h): the colour with most exact pixels, and the box's top found
    from its darkening (needs >= 60 % of the columns' top and bottom edges). None when there is no tag colour."""
    x, y, w, h = (int(c) for c in box[:4])
    H, W = frame.shape[:2]
    ry0, ry1 = max(0, y), min(H, y + h)
    if ry1 <= ry0 or x >= W or x + w <= 0:
        return None
    band = frame[ry0:ry1]
    best = None
    for name, bgr in COLORS.items():
        ink = (band == np.array(bgr, np.uint8)).all(-1)
        n = int(ink[:, max(0, x):x + w].sum())
        if best is None or n > best[2]:
            best = (name, ink, n)
    color, ink, n = best
    if n < 8:
        return None
    cols = ink.any(0)
    rx0, rx1 = max(0, x), min(W, x + w)              # grow past the box while letters go on (a ladder can split
    while rx0 > 0 and cols[max(0, rx0 - GROW):rx0].any():    # find_tags' line; its box then cuts the name)
        rx0 -= 1
    while rx1 < W and cols[rx1:rx1 + GROW].any():
        rx1 += 1
    ink[:, :rx0] = False
    ink[:, rx1:] = False
    full = np.zeros((H, W), bool)
    full[ry0:ry1] = ink
    ys = np.nonzero(ink.any(1))[0]
    xs = np.nonzero(ink.any(0))[0]
    ink_top, x0, x1 = ry0 + int(ys[0]), int(xs[0]), int(xs[-1]) + 1
    tops = sorted(box_tops(frame, full, x0, x1, (y - 3, y + 6)), key=lambda t: -t[1])  # find_tags' box: its
    if not tops or tops[0][1] < TOP_SHARE:                                                 # letters' + 3: top ~ y+1
        return Line(full, color, ink_top, x0, x1, None, tops[0][1] if tops else 0.0, tops)
    return Line(full, color, ink_top, x0, x1, tops[0][0], tops[0][1], tops)


# ---------------------------------------------------------------------------------------------------------- reading
@dataclass
class TagRead:
    """One tag's reading. `box`: (x, y, w, h) of its dark box as seen (from its edges, or from the letters plus the
    usual padding when an edge isn't seen). `text`: the name, only when the tag is whole and every letter is read,
    else None with `why`. `letters`: what was read in any case, `?` for a run no letters explain (`unknown`: their
    frame x ranges). `runs`: [{x0, x1, read}] in frame columns, read None for unknown. `color`: "white" | "yellow"."""
    box: tuple
    text: str | None
    letters: str
    why: str | None = None
    unknown: list = field(default_factory=list)
    runs: list = field(default_factory=list)
    color: str = "white"

    def to_dict(self) -> dict:
        return {"box": list(self.box), "text": self.text, "letters": self.letters, "why": self.why,
                "unknown": [list(u) for u in self.unknown], "runs": self.runs, "color": self.color}


def _overlap(a: TagRead, b: TagRead) -> bool:
    """Whether two readings' letters share columns."""
    ra = (min(r["x0"] for r in a.runs), max(r["x1"] for r in a.runs))
    rb = (min(r["x0"] for r in b.runs), max(r["x1"] for r in b.runs))
    return ra[0] < rb[1] and rb[0] < ra[1]


class TagReader:
    """Reads tags. Built once (loads the letters)."""

    def __init__(self, glyphs: Glyphs | None = None, spacing: dict | None = None):
        self.glyphs = load_glyphs() if glyphs is None else glyphs
        if not self.glyphs:
            raise ValueError("no tag letters: tags can't be read")
        self.flat = [(ch, f, max(int(f.sum()), 1)) for ch, forms in self.glyphs.items() for f in forms]
        self.spacing = load_spacing() if spacing is None else spacing

    def read(self, frame, box) -> list[TagRead]:
        """The tags inside one find_tags box (x, y, w, h); usually one, several when tags touch or overlap.
        Empty when there are no letters of a tag colour in it."""
        ln = tag_line(frame, box)
        if ln is None:
            return []
        if not ln.tops or ln.top_share < TOP_TRY:
            letters = self._letters(ln.ink[ln.ink_top:ln.ink_top + CELL], ln.x0, ln.x1)
            return [TagRead((ln.x0 - 3, ln.ink_top - CAP_Y, ln.x1 - ln.x0 + 7, BOX_H), None,
                            "".join(r["read"] or "?" for r in letters), "box not seen (top and bottom edges)",
                            [(r["x0"], r["x1"]) for r in letters if r["read"] is None], letters, ln.color)]
        self._frame = frame
        tries = []                                           # (unknown runs, -share, top, cap, reads)
        for top, share in ln.tops:
            if share < TOP_TRY:
                continue
            edges = None
            for cap in CAP_YS:
                m = ln.mask_at(top, cap)
                runs = [{"x0": a, "x1": b, "read": _explain(m[:, a:b], self.flat, MAX_ERR)} for a, b in _runs(m.any(0))]
                if not runs:
                    continue
                if edges is None:
                    edges = box_edges(frame, top, ln.x0 - 10, ln.x1 + 10, ln.ink)
                covered = (frame[top + cap:top + cap + CELL] == np.array(COVERED, np.uint8)).all(-1)
                reads = self._tags(runs, edges, covered, top, ln.color, frame.shape[1], cap)
                for t in reads:
                    if t.text is not None:
                        own = box_top(frame, ln.ink, t.box[0], t.box[0] + t.box[2], (top, top))
                        if own is None or own[1] < TOP_SHARE:
                            t.text, t.why = None, "its box's top and bottom edges aren't seen at this height"
                tries.append((sum(r["read"] is None for r in runs), -share, top, cap, reads))
        if not tries:
            return []
        wholes: list[TagRead] = []
        for *_, reads in tries:
            for t in reads:
                if t.text is None:
                    continue
                if any(w.text == t.text and abs(w.box[0] - t.box[0]) <= 1 for w in wholes):
                    continue                                 # the same tag, read at a neighbouring height
                wholes.append(t)
        clash = {id(a) for a in wholes for b in wholes if a is not b and a.text != b.text and _overlap(a, b)}
        for t in wholes:
            if id(t) in clash:
                t.text, t.why = None, "read two ways (another whole reading overlaps its letters)"
        tries.sort(key=lambda t: t[:2])
        pieces = [t for t in tries[0][4] if t.text is None and not any(_overlap(t, w) for w in wholes)]
        return sorted([t for t in wholes] + pieces, key=lambda t: t.box[0])

    def _letters(self, line, x0, x1):
        return [{"x0": a, "x1": b, "read": _explain(line[:, a:b], self.flat, MAX_ERR)}
                for a, b in _runs(line.any(0)) if x0 <= a < x1]

    # spacing: the font is a bitmap, so where each letter sits after the one before is exact
    def _bearing(self, side: str, ch: str) -> tuple[int, int | None]:
        """(columns, group): a letter's bearing and the group fixing it (0: pinned by measured box margins; others
        only relative to their own letters), or the default bearing and None."""
        got = self.spacing[side].get(ch)
        if got is None:
            return self.spacing["default"], None
        return got, self.spacing.get("group", {}).get(f"{side}:{ch}", 0)

    def _gap(self, r1, r2) -> str | None:
        """How run r2 follows r1: "join" (next letter of the word), "space" (next word) or None (doesn't fit: another
        tag, or something that isn't a letter). Exact when both bearings are in one group, else give or take one."""
        if r1["read"] is None or r2["read"] is None:
            return None
        (rb, g1), (lb, g2) = self._bearing("rb", r1["read"][-1]), self._bearing("lb", r2["read"][0])
        g, tol = r2["x0"] - r1["x1"], 0 if g1 is not None and g1 == g2 else 1
        if abs(g - rb - lb) <= tol:
            return "join"
        if abs(g - rb - lb - self.spacing["space"]) <= tol:
            return "space"
        return None

    def _box_at(self, runs, cap: int = CAP_Y) -> tuple[int, int, int, int]:
        """Where the box of a tag holding exactly these runs has its left inside column and its first column past
        the right, each with its tolerance: (l, tl, r, tr). Measured per letter at a tag's ends (box_l, box_r), or
        its pinned bearing plus the padding; otherwise give or take a column. A mob's box (`cap` 5) is a column
        wider on the right."""
        first, last = runs[0]["read"][0], runs[-1]["read"][-1]
        bl, br = self.spacing.get("box_l", {}).get(first), self.spacing.get("box_r", {}).get(last)
        tl = tr = 0
        if bl is None:
            lb, g = self._bearing("lb", first)
            bl, tl = lb + BOX_PAD_L, 0 if g == 0 else 1
        if br is None:
            rb, g = self._bearing("rb", last)
            br, tr = rb + BOX_PAD_R, 0 if g == 0 else 1
        if cap != CAP_Y:
            br += MOB_PAD_R
        return runs[0]["x0"] - bl, tl, runs[-1]["x1"] - 1 + br, tr

    @staticmethod
    def _can_split(a, b, la, ra, lb, rb) -> bool:
        """Runs `a` (box la..ra) and `b` (box lb..rb) can be two tags only if, where their boxes overlap, at most
        one of them shows white letters: the other's are under the top box, greyed."""
        o0, o1 = max(la, lb), min(ra, rb)
        if o0 >= o1:
            return True
        in_a = any(r["x0"] < o1 and r["x1"] > o0 for r in a)
        in_b = any(r["x0"] < o1 and r["x1"] > o0 for r in b)
        return not (in_a and in_b)

    def _tags(self, runs, edges, covered, top, color, frame_w, cap=CAP_Y) -> list[TagRead]:
        """Group runs into tags. Runs whose gaps fit the letters' spacing form a chain; a chain is a whole tag when
        its box's left and right edges are seen exactly where its first and last letters put them, no covered
        letters sit just outside them (another tag's box over its end), and no edge inside it is where a tag's box
        would end or start after one of its runs (two tags side by side, split there). Anything else is a piece."""
        Ls = [c for c, k in edges if k == "L"]
        Rs = [c for c, k in edges if k == "R"]
        chains, cur = [], [runs[0]]
        for r1, r2 in zip(runs, runs[1:]):
            if self._gap(r1, r2) is None:
                chains.append(cur)
                cur = []
            cur.append(r2)
        chains.append(cur)
        out = []
        while chains:
            ch = chains.pop(0)
            if any(r["read"] is None for r in ch):
                out.append(self._make(ch, None, top, color, frame_w))
                continue
            left, tl, right, tr = self._box_at(ch, cap)
            split = None
            for k in range(len(ch) - 1):                    # a box ending after run k / starting before run k+1
                la, ta, ra, tra = self._box_at(ch[:k + 1], cap)
                lb, tlb, rb, _ = self._box_at(ch[k + 1:], cap)
                seen = any(abs(c - ra) <= tra for c in Rs) or any(abs(c - lb) <= tlb for c in Ls)
                if seen and self._can_split(ch[:k + 1], ch[k + 1:], la, ra, lb, rb):
                    split = k + 1
                    break
            if split is not None:
                chains[:0] = [ch[:split], ch[split:]]
                continue
            l_seen = next((c for c in Ls if abs(c - left) <= tl), None)
            r_seen = next((c for c in Rs if abs(c - right) <= tr), None)
            why = None
            if l_seen is None or r_seen is None:
                edge = ch[0]["x0"] <= 2 or ch[-1]["x1"] >= frame_w - 2
                why = "cut by the screen edge" if edge else \
                    f"box {'left' if l_seen is None else 'right'} edge not seen where its letters put it " \
                    "(covered, cut, or on a dark background)"
            elif any(r["x0"] < r_seen and r["x1"] > l_seen for r in runs if not any(r is q for q in ch)):
                why = "other ink of its colour inside its box (another tag's letters would be greyed there)"
            elif len(drawn_over(self._frame, top, l_seen, r_seen)) >= OVER_COLS:
                why = "something is drawn over the box (a ladder, a sprite)"
            elif covered[:, max(0, l_seen - 8):l_seen].any() or covered[:, r_seen:r_seen + 8].any():
                why = "covered letters beside it: another tag's box is over this one"
            elif sum(len(r["read"]) for r in ch) < MIN_LETTERS:
                why = f"fewer than {MIN_LETTERS} letters"
            box = (l_seen if l_seen is not None else left, top,
                   (r_seen if r_seen is not None else right) - (l_seen if l_seen is not None else left), BOX_H)
            out.append(self._make(ch, box, top, color, frame_w, why))
        return sorted(out, key=lambda t: t.box[0])

    def _make(self, runs, box, top, color, frame_w, why=None) -> TagRead:
        parts = []
        for k, r in enumerate(runs):
            if k:
                parts.append(" " if self._gap(runs[k - 1], r) == "space" else "")
            parts.append(r["read"] if r["read"] is not None else "?")
        letters = "".join(parts)
        unknown = [(r["x0"], r["x1"]) for r in runs if r["read"] is None]
        if unknown:
            why = f"{len(unknown)} run(s) with no known letters"
        if box is None:
            box = (runs[0]["x0"] - 3, top, runs[-1]["x1"] - runs[0]["x0"] + 7, BOX_H)
        return TagRead(tuple(int(c) for c in box), None if why else letters, letters, why, unknown,
                       [dict(r) for r in runs], color)

    def read_all(self, frame, boxes) -> list[TagRead]:
        return [t for b in boxes for t in self.read(frame, b)]

    def read_debug(self, frame, boxes) -> list[dict]:
        """For a live overlay: every tag in `boxes` (find_tags), frame coordinates. [{box, text, letters, why,
        unknown, runs, color}]; draw `text` as the name only when it isn't None."""
        return [t.to_dict() for t in self.read_all(frame, boxes)]


_DEBUG_READER: dict = {}


# ------------------------------------------------------------------------------------------ finding a known name
@dataclass
class NameHit:
    """Where a known name's tag is. `box`: (x, y, w, h) of its tag box; `score`: share of the name's letter pixels
    seen (white, or grey under another tag's box); `on_top`: share of those that are white (1.0: nothing over it;
    low: another tag's box is over it); `ink`: the name's letter pixels."""
    box: tuple
    score: float
    on_top: float
    ink: int


def name_mask(reader: TagReader, name: str, letters: list | None = None) -> tuple[np.ndarray, int, int]:
    """The letters of `name` as the client draws them: (CELL-row bool mask, box columns left of its first ink column,
    box columns right of its last). `letters`, if given, gets each letter's own mask at the name's width. Raises
    KeyError naming a letter that hasn't been harvested."""
    missing = sorted({c for c in name if c != " " and c not in reader.glyphs})
    if missing:
        raise KeyError(f"no tag letters for {''.join(missing)!r} (docs/TAG_LETTERS.md)")
    parts, x, prev, spaced = [], 0, None, False
    for c in name:
        if c == " ":
            spaced = True
            continue
        f = reader.glyphs[c][0]
        if prev is not None:
            x += reader._bearing("rb", prev)[0] + reader._bearing("lb", c)[0] + (reader.spacing["space"] if spaced else 0)
        parts.append((x, f))
        x += f.shape[1]
        prev, spaced = c, False
    m = np.zeros((CELL, x), bool)
    for x0, f in parts:
        m[:, x0:x0 + f.shape[1]] |= f
        if letters is not None:
            one = np.zeros((CELL, x), bool)
            one[:, x0:x0 + f.shape[1]] = f
            letters.append(one)
    runs = [{"x0": 0, "x1": 1, "read": name.replace(" ", "")[0]}, {"x0": x - 1, "x1": x, "read": name[-1]}]
    left, _, right, _ = reader._box_at(runs)
    return m, -left, right - (x - 1)


def find_name(frame, name: str, reader: TagReader | None = None, ui=None, min_score: float = NAME_MIN,
              near=None, radius: int = 220) -> NameHit | None:
    """The tag showing `name`, found by its exact letter pixels: white where it's on top, grey (COVERED) where
    another tag's box is over it, so it's found under or over the pet's tag. Needs a lossless 1:1 frame. `ui`: the
    frame's UI mask (1 = game world; default hud.ui_mask: chat lines and the status bar show names too). `near`:
    (x, y) of the last tag's top centre, to look only within `radius` of it. None when under `min_score`."""
    from .hud import ui_mask
    import cv2
    reader = reader or _reader()
    letters: list = []
    m, pad_l, pad_r = name_mask(reader, name, letters)
    need = min(len(letters), max(NAME_LETTERS, int(np.ceil(NAME_LETTER_SHARE * len(letters)))))
    ox = oy = 0
    oy1, ox1 = frame.shape[:2]
    if near is not None:
        ox, oy = max(0, int(near[0]) - radius), max(0, int(near[1]) - 90)
        ox1, oy1 = min(ox1, int(near[0]) + radius), min(oy1, int(near[1]) + 90)
    sub = frame[oy:oy1, ox:ox1]
    ink = (sub.min(-1) == 255) | ((sub[..., 0] == 95) & (sub[..., 1] == 95) & (sub[..., 2] == 95))
    ink &= (ui_mask(frame.shape) if ui is None else ui)[oy:oy1, ox:ox1].astype(bool)
    if ink.shape[0] < m.shape[0] or ink.shape[1] < m.shape[1]:
        return None
    t = m.astype(np.float32)
    n = float(t.sum())
    f32 = ink.astype(np.float32)
    hits = cv2.matchTemplate(f32, t, cv2.TM_CCORR) / n
    total = cv2.matchTemplate(f32, np.ones_like(t), cv2.TM_CCORR)       # every inked pixel under the name's cells
    extra = (total - hits * n) / n                                       # ... that isn't one of its letters
    ys, xs = np.nonzero((hits >= min_score) & (extra <= NAME_EXTRA))
    order = np.argsort(-hits[ys, xs], kind="stable")
    full_ink = np.zeros(frame.shape[:2], bool)
    for k in order[:NAME_TRIES]:
        y, x = int(ys[k]) + oy, int(xs[k]) + ox
        box = (x - pad_l, y - CAP_Y, m.shape[1] + pad_l + pad_r - 1, BOX_H)
        seen = box_top(frame, full_ink, box[0] + 1, box[0] + box[2] - 1, (box[1], box[1]))
        if seen is not None and seen[1] < NAME_BOX:
            continue                                     # lit, and no tag box around it: a window, a sign
        cells = ink[y - oy:y - oy + CELL, x - ox:x - ox + m.shape[1]]
        if sum(bool((cells | ~one).all()) for one in letters) < need:
            continue                                     # too few of its letters whole: scenery, not this name
        win = frame[y:y + CELL, x:x + m.shape[1]]
        got = float(hits[ys[k], xs[k]])
        on_top = float(((win == 255).all(-1) & m).sum()) / max(got * n, 1.0)
        return NameHit(box, got, on_top, int(n))
    return None


def _reader() -> TagReader:
    if "r" not in _DEBUG_READER:
        _DEBUG_READER["r"] = TagReader()
    return _DEBUG_READER["r"]





def read_debug(frame, boxes=None, reader: TagReader | None = None) -> list[dict]:
    """TagReader.read_debug with the shipped letters (loaded once), over `boxes` or, when None, tags.find_tags(frame).
    For the live mirror: write `text` above a tag only when it isn't None; otherwise `letters` and `why` say what
    was seen."""
    reader = reader or _reader()
    if boxes is None:
        from .tags import find_tags
        boxes = find_tags(frame)
    return reader.read_debug(frame, boxes)
