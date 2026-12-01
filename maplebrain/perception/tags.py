"""Other characters' name tags (players, pets, and mobs once hit): a row of white glyphs on a darkened box.

How the game draws a tag (lossless Mac frames: msc-trainer session 2026-11-28 and the live mirror's snaps): a box 16
rows tall (15 for a name without descenders) whose pixels are the background x 0.375 (f7ce8a -> 5c4d34), its corner
pixels left out; the name in white (255), 1 px strokes, at most 11 rows, 3 px in from the box's sides. A mob's tag
has a level badge, a 12-row box 2 px lower and 0-3 px left of its name box ("Lv.15 | Bubbling"). Boxes are
translucent: where two overlap the background is darkened twice (x 0.14), so both keep their edges.

find_tags starts from the text: each glyph group proposes the box rows it would sit in, and the box's top row must
be a x0.375 step down from the row above and its bottom row a step up to the row below, column by column. Texture
breaks single columns, so a box counts when enough columns show the step (MIN_EDGE) and few contradict it
(MAX_CONTRA); an outside too dark to show a step counts for neither. Along those rows, a stretch with no box between
two groups ends one tag, and a doubly darkened stretch is where two tags overlap: they come out as two boxes, not one
merged box or a split name. Signs (cafe, NIORA, EXIT, Telephone) and dialog buttons have no darkened box, bold
letters or a bright face, and are never tags.

When no box edge is seen (a tag over black; a lossy JPEG / video frame, where the step is smeared) the text alone
decides, as upstream did: the tag font, a dark inside, darker than the rows around it (TagBox.how == "text"). Touching
tags on such frames can't be told apart."""
from dataclasses import dataclass

import cv2
import numpy as np

from .hud import ui_mask

TAG_H, BADGE_H = 16, 12              # box heights in rows, corners included
NAME_HS = (16, 15)                   # a name box: 15 rows when the name has no descenders ("Tallowbun")
K1, K2 = 0.375, 0.375 ** 2           # one box's darkening, two overlapping boxes'
STEP_TOL, STEP_Q = 0.07, 4.0         # |inside - K x outside| <= STEP_TOL x max(outside) + STEP_Q, every channel
DARK = 36                            # an outside darker than this (max channel) can't show the step
CONTRA_V = 64                        # only an outside this bright contradicts a box by not stepping
CUT_V = 80                           # only an outside this bright can cut a box apart (_Edges.columns)
MIN_EDGE, MAX_CONTRA = 0.4, 0.35     # of a box's top + bottom edge pixels: showing the step / contradicting it
INSIDE_MAX = 100                     # median brightest channel inside a box (255 x 0.375 = 96); a button: 150+
DARKER_BY = 15                       # text-only boxes on lossy frames: inside vs. the rows around (upstream's test)
MIN_W = 16                           # the narrowest tag: two letters and the padding
FONT_MAX_H, BOLD_MAX = 11, 0.12      # the tag font: glyph rows; share of glyph pixels in a filled 2x2 block
PAD_TOP = (2, 6)                     # a name's glyphs start 3 (caps) or 5 (no ascenders) rows under its box's top
TEXT_SIDE = 3                        # a box's sides: 3 px left of its first glyph, right of its last


@dataclass(frozen=True)
class TagBox:
    """One tag. box: (x, y, w, h) of the whole tag, the level badge included; name: the name's own box; level: the
    badge's box or None (players, pets); how: "edges" (the box was seen) or "text" (over black: the glyphs alone);
    overlapped: another tag's box overlaps this one (its text may be partly hidden)."""
    box: tuple
    name: tuple
    level: tuple | None = None
    how: str = "edges"
    overlapped: bool = False


def text_mask(frame) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 50)).astype(np.uint8)


def find_tags(frame, rows=None, hsv=None) -> list:
    """(x, y, w, h) of name tags (see find_tag_boxes). `rows` (y0, y1): only look in that band (cheaper; boxes are
    still in frame coordinates). `hsv`: the whole frame already in HSV, when the caller converted it anyway."""
    return [t.box for t in find_tag_boxes(frame, rows, hsv)]


def find_tag_boxes(frame, rows=None, hsv=None) -> list:
    """TagBox per name tag, left to right."""
    y0, y1 = 0, frame.shape[0]
    if rows is not None:
        y0, y1 = max(0, int(rows[0])), min(frame.shape[0], int(rows[1]))
    sub = frame[y0:y1]
    if hsv is None:
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    else:
        hsv = hsv[y0:y1]
    tags = _find(sub, hsv, ui_mask(frame.shape)[y0:y1].astype(bool))
    if y0:
        tags = [TagBox(_dy(t.box, y0), _dy(t.name, y0), t.level and _dy(t.level, y0), t.how, t.overlapped)
                for t in tags]
    return sorted(tags, key=lambda t: (t.box[0], t.box[1]))


def _dy(b, dy):
    return (b[0], b[1] + dy, b[2], b[3])


def _step(out, inn, k):
    """inside == k x outside in every channel, within STEP_TOL of the outside's brightest channel + STEP_Q (texture
    and rounding scale with the pixel's brightness, not with each channel: a green leaf's blue 0 -> 6 is noise)."""
    o = out.astype(np.float32)
    tol = STEP_TOL * o.max(axis=-1, keepdims=True) + STEP_Q
    return (np.abs(inn.astype(np.float32) - k * o) <= tol).all(axis=-1)


def _runs(m, gap=2):
    """(a, b) runs of the 1-d mask m, gaps up to `gap` bridged; b exclusive."""
    idx = np.nonzero(m)[0]
    if not len(idx):
        return []
    cut = np.nonzero(np.diff(idx) > gap + 1)[0]
    return [(int(idx[s]), int(idx[e]) + 1) for s, e in zip(np.r_[0, cut + 1], np.r_[cut, len(idx) - 1])]


class _Edges:
    """Per-pixel evidence for a box edge in one region: top[y, x] the step down from row y-1 into row y (1: one box,
    2: two overlapping boxes), bot[y, x] the step up from row y into y+1; dark_*: the outside pixel is too dark to
    show a step."""

    def __init__(self, g):
        h, w = g.shape[:2]
        self.g = g
        self.top, self.bot = np.zeros((h, w), np.int8), np.zeros((h, w), np.int8)
        self.dark_top, self.dark_bot = np.ones((h, w), bool), np.ones((h, w), bool)
        up, down = g[:-1], g[1:]
        self.top[1:] = np.where(_step(up, down, K1), 1, np.where(_step(up, down, K2), 2, 0))
        self.bot[:-1] = np.where(_step(down, up, K1), 1, np.where(_step(down, up, K2), 2, 0))
        self.dark_top[1:] = up.max(axis=-1) < DARK
        self.dark_bot[:-1] = down.max(axis=-1) < DARK
        self.dim_top, self.dim_bot = np.ones((h, w), bool), np.ones((h, w), bool)
        self.dim_top[1:] = up.max(axis=-1) < CONTRA_V
        self.dim_bot[:-1] = down.max(axis=-1) < CONTRA_V

    def columns(self, y, h, a, b, g):
        """Per column a..b-1 of a box on rows y..y+h-1, for cutting boxes apart: 1 one box, 2 two overlapping (top
        and bottom both doubly darkened), 0 no
        box (top and bottom both could show the step and don't), -1 can't tell. Only an outside of V >= CUT_V
        counts here: over dark grey (V 40-60) texture alone reads as 'no box' or 'overlap' (kevinsocool, Line 1)."""
        t, d = self.top[y, a:b], self.bot[y + h - 1, a:b]
        bright = (g[y - 1, a:b].max(axis=-1) >= CUT_V) & (g[y + h, a:b].max(axis=-1) >= CUT_V)
        both2 = (t == 2) & (d == 2)                     # an overlap darkens top and bottom twice; texture one
        c = np.where(bright, np.where(both2, 2, np.where((t == 1) | (d == 1), 1, np.maximum(t, d) > 0)), -1)
        c = c.astype(np.int8)
        c[bright & (t == 0) & (d == 0)] = 0
        return c

    def score(self, y, h, a, b):
        """(steps, contradictions) as shares of the top and bottom edge pixels of columns a..b-1."""
        t, d = self.top[y, a:b], self.bot[y + h - 1, a:b]
        n = 2 * max(1, b - a)
        steps = int((t > 0).sum() + (d > 0).sum())
        contra = int(((t == 0) & ~self.dim_top[y, a:b]).sum() + ((d == 0) & ~self.dim_bot[y + h - 1, a:b]).sum())
        return steps / n, contra / n


def _clusters(text, x0, x1, y0, y1, gap=2):
    """Glyph groups of a text line, split where no glyph column is for more than `gap` px: (a, b, top, bottom)."""
    sub = text[y0:y1, x0:x1]
    out = []
    for a, b in _runs(sub.any(axis=0), gap):
        ys = np.nonzero(sub[:, a:b].any(axis=1))[0]
        out.append((x0 + a, x0 + b, y0 + int(ys[0]), y0 + int(ys[-1])))
    return out


def _fit(ed, y, h, a, b, rx0, ry0, min_edge=MIN_EDGE):
    """steps - contradictions of a box on rows y..y+h-1 around glyph columns a..b, or None if it doesn't qualify."""
    ly = y - ry0
    if ly < 1 or ly + h >= ed.top.shape[0]:
        return None
    steps, contra = ed.score(ly, h, max(0, a - 2 - rx0), b + 2 - rx0)
    return steps - contra if steps >= min_edge and contra <= MAX_CONTRA else None


def _rows_for(top, bottom):
    """(y, h) a glyph group with these top / bottom rows may sit in: a name box PAD_TOP under its top, or a level
    badge's 12 rows 1-4 above."""
    for hs, (lo, hi) in ((NAME_HS, PAD_TOP), ((BADGE_H,), (1, 4))):
        for h in hs:
            for y in range(top - hi, top - lo + 1):
                if bottom <= y + h - 2:
                    yield y, h


def _best_rows(ed, cl, rx0, ry0):
    """((y, h), score) of the box a glyph group sits in, by its edges, or None."""
    a, b, top, bottom = cl
    fits = [(s, r) for r in _rows_for(top, bottom) if (s := _fit(ed, *r, a, b, rx0, ry0)) is not None]
    return max(fits)[::-1] if fits else None


def _rows_of_line(ed, clusters, rx0, ry0):
    """{(y, h): [groups]} for one text line. Each group's own best rows first; then neighbours (<= 6 px apart, rows
    within 2 px) are fitted together, so texture can't put two words of one name 1 px apart: they keep the joint
    rows when those fit about as well as their own (a pet's tag 2 px above its owner's, overlapping it, fits
    worse together and stays apart)."""
    best = [(cl, _best_rows(ed, cl, rx0, ry0)) for cl in sorted(clusters)]
    chains = []
    for cl, r in best:
        prev = chains[-1][-1] if chains else None
        if prev and cl[0] - prev[0][1] <= 6 and (
                r is None or prev[1] is None
                or (prev[1][0][1] == r[0][1] and abs(prev[1][0][0] - r[0][0]) <= 2)):
            chains[-1].append((cl, r))
        else:
            chains.append([(cl, r)])
    rows, loose = {}, []
    for ch in chains:
        fitted = [r for _, r in ch if r is not None]
        if not fitted:
            loose += [c for c, _ in ch]
            continue
        a, b = ch[0][0][0], ch[-1][0][1]
        top, bottom = min(c[2] for c, _ in ch), max(c[3] for c, _ in ch)
        joint = [(s, r) for r in _rows_for(top, bottom)               # a member proved the box: the rest need
                 if (s := _fit(ed, *r, a, b, rx0, ry0, MIN_EDGE / 2)) is not None]  # only not contradict it
        if joint and max(joint)[0] >= min(r[1] for r in fitted) - 0.35 and (
                len({r[0] for r in fitted}) > 1 or max(joint)[1] in {r[0] for r in fitted}):
            rows.setdefault(max(joint)[1], []).extend(c for c, _ in ch)
        else:
            for c, r in ch:
                if r is None:
                    loose.append(c)
                else:
                    rows.setdefault(r[0], []).append(c)
    return rows, loose


def _find(g, hsv, world) -> list:
    text = ((hsv[..., 2] > 180) & (hsv[..., 1] < 50) & world).astype(np.uint8)
    line = cv2.dilate(text, np.ones((3, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(line)
    H, W = g.shape[:2]
    boxes, loose = [], []
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in st[i])
        if not (5 <= h <= 20 and w >= 8) or not _has_letters(text, x + 3, y + 1, x + w - 3, y + h - 1):
            continue                                    # specks and rails: no edges worth computing
        rx0, ry0, rx1, ry1 = max(0, x - 24), max(0, y - 10), min(W, x + w + 24), min(H, y + h + 10)
        ed = _Edges(g[ry0:ry1, rx0:rx1])
        clusters = _clusters(text, x + 3, x + w - 3, y + 1, y + h - 1)
        rows, lo = _rows_of_line(ed, clusters, rx0, ry0)
        loose += lo
        for (by, bh), cls in rows.items():
            boxes += _split(ed, by, bh, cls, rx0, ry0, rx1)
    boxes = [b for b in boxes if world[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].all() and _is_tag_text(text, b)
             and _dark_inside(g, text, b)]
    tags = _assemble(boxes)
    tags += _text_only(g, text, world, loose, tags)
    return tags


def _split(ed, y, h, clusters, rx0, ry0, rx1) -> list:
    """The boxes on rows y..y+h-1 holding these glyph groups. Along the box's edges each column is one box, two
    overlapping, can't-tell or no box (_Edges.columns). Groups with a 'no box' stretch of 2+ px between them and
    their glyphs >= 2 x TEXT_SIDE + 2 apart are in different boxes (a rope drawn over a name cuts its box's edges
    too, but leaves a word-sized gap in its letters); a box's ends are its text's ends +- TEXT_SIDE (the game's padding); inside, a doubly
    darkened stretch (>= 3 px) is where two boxes overlap: the left box ends at its far side, the right one starts
    at its near side."""
    ly = y - ry0
    col = ed.columns(ly, h, 0, rx1 - rx0, ed.g)
    clusters = sorted(clusters)
    groups = [[clusters[0]]]
    for cl in clusters[1:]:
        between = col[groups[-1][-1][1] - rx0:cl[0] - rx0]
        apart = cl[0] - groups[-1][-1][1] >= 2 * TEXT_SIDE + 2      # two boxes' paddings: a rope over a word isn't
        if apart and any(v - u >= 2 for u, v in _runs(between == 0, gap=0)):
            groups.append([cl])
        else:
            groups[-1].append(cl)
    out = []
    for gr in groups:
        lo, hi = gr[0][0] - TEXT_SIDE - rx0, gr[-1][1] + TEXT_SIDE - rx0
        span = col[max(0, lo):hi]
        cuts = [(lo + u, lo + v) for u, v in _runs(span == 2, gap=1) if v - u >= 3]
        e = [lo] + [c for u, v in cuts for c in (u, v)] + [hi]
        for k in range(0, len(e) - 1, 2):
            a = e[k - 1] if k else lo
            b = e[k + 2] if k + 2 < len(e) - 1 else hi
            if b - a >= 10:
                out.append((rx0 + a, y, b - a, h))
    return out


def _text_only(g, text, world, loose, tags) -> list:
    """Glyph groups no box edge was seen around, in the tag font, on a dark inside: a tag over black (its box is
    black too), or one on a lossy frame (JPEG, video: the x0.375 step is smeared) whose inside is DARKER_BY darker
    than the rows above and below it (upstream's test). Neighbouring groups (word gaps <= 5 px) are one tag:
    touching tags on such frames can't be told apart."""
    H, W = g.shape[:2]
    out = []
    loose = sorted(loose)
    v = None
    groups = []
    for cl in loose:
        if groups and cl[0] - groups[-1][1] <= 5 and abs(cl[2] - groups[-1][2]) <= 3:
            gr = groups[-1]
            groups[-1] = (gr[0], cl[1], min(gr[2], cl[2]), max(gr[3], cl[3]))
        else:
            groups.append(cl)
    for a, b, top, bottom in groups:
        if any(_covers(t.box, (a, top, b - a, bottom - top + 1)) for t in tags):
            continue
        bx, by, bw = a - TEXT_SIDE, top - 3, b - a + 2 * TEXT_SIDE
        if bw < MIN_W or not _tag_font(text, a, top, b, bottom + 1, letters=3):
            continue
        if bx < 1 or by < 1 or bx + bw + 1 >= W or by + TAG_H + 1 >= H or not world[by:by + TAG_H, bx:bx + bw].all():
            continue
        b_ = (bx, by, bw, TAG_H)
        if not _dark_inside(g, text, b_):
            continue
        if v is None:
            v = g.max(axis=-1)
        inside = v[by:by + TAG_H, bx:bx + bw][~text[by:by + TAG_H, bx:bx + bw].astype(bool)].astype(np.float32)
        around = np.concatenate([v[max(0, by - 5):by - 1, bx:bx + bw].ravel(),
                                 v[by + TAG_H + 1:by + TAG_H + 5, bx:bx + bw].ravel()]).astype(np.float32)
        over_black = np.median(around) < DARK and np.percentile(inside, 90) < DARK
        darker = around.size and inside.mean() < around.mean() - DARKER_BY      # the old test: lossy frames
        if over_black or darker:
            out.append(TagBox(b_, b_, None, "text"))
    return out


def _iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def _is_tag_text(text, box) -> bool:
    """What a box holds is a name or a level: >= MIN_W wide, the tag font inside (a sprite's white highlight in a
    dark patch, a bold EXIT sign in its frame: no). A badge holds 'Lv.' + small digits: >= 2 glyphs is enough."""
    x, y, w, h = box
    if w < MIN_W:
        return False
    return _tag_font(text, x + 1, y + 1, x + w - 1, y + h - 1)


def _dark_inside(g, text, box) -> bool:
    """A tag's box is its background x 0.375: its non-glyph pixels are <= ~96. A dialog button (START, DECLINE)
    holds white letters on a bright face."""
    x, y, w, h = box
    inside = g[y + 1:y + h - 1, x + 1:x + w - 1][~text[y + 1:y + h - 1, x + 1:x + w - 1].astype(bool)]
    return inside.size > 0 and float(np.median(inside.max(axis=-1))) <= INSIDE_MAX


def _has_letters(text, x0, y0, x1, y1) -> bool:
    """>= 2 letter-sized glyphs (5..FONT_MAX_H rows, 2..9 px wide) somewhere in the line."""
    n, _, st, _ = cv2.connectedComponentsWithStats(text[y0:y1, x0:x1])
    return sum(1 for s in st[1:] if 5 <= s[3] <= FONT_MAX_H and 2 <= s[2] <= 9) >= 2


def _tag_font(text, x0, y0, x1, y1, letters=2) -> bool:
    """White glyphs in the tag font: >= `letters` letter-tall ones (>= 5 rows), none taller than FONT_MAX_H, 1 px
    strokes (few filled 2x2s)."""
    sub = text[y0:y1, x0:x1]
    n, _, st, _ = cv2.connectedComponentsWithStats(sub)
    gl = [s for s in st[1:] if s[4] >= 3]
    if sum(1 for s in gl if s[3] >= 5) < letters or max(s[3] for s in gl) > FONT_MAX_H:
        return False
    on = sub.astype(bool)
    block = on[:-1, :-1] & on[1:, :-1] & on[:-1, 1:] & on[1:, 1:]
    return block.sum() <= BOLD_MAX * on.sum()


def _covers(box, line) -> bool:
    x, y, w, h = line
    ix = max(0, min(box[0] + box[2], x + w) - max(box[0], x))
    return ix >= 0.5 * w and box[1] - 4 <= y and y + h <= box[1] + box[3] + 4


def _within(a, b) -> bool:
    """Box a lies in box b's columns (1 px slack) on rows within 2 px: the same tag seen at two heights (15 / 16),
    or a piece of it. (Two players standing on the same spot: the shorter name's box is dropped.)"""
    return (abs(a[1] - b[1]) <= 2 and a[3] in NAME_HS and b[3] in NAME_HS and b[0] - 1 <= a[0]
            and a[0] + a[2] <= b[0] + b[2] + 1)


def _assemble(boxes) -> list:
    """Boxes into tags: the same box found from two text lines once; a name box (TAG_H) with the level badge
    (BADGE_H) 0-3 px left of it and 1-3 px lower is one mob tag."""
    uniq = []
    for b in sorted(boxes, key=lambda b: (-b[2], -b[3])):
        if all(_iou(b, k) < 0.7 and not _within(b, k) for k in uniq):
            uniq.append(b)
    names = [b for b in uniq if b[3] in NAME_HS]
    badges = [b for b in uniq if b[3] == BADGE_H]
    tags = []
    for nb in names:
        lv = next((b for b in badges if 1 <= b[1] - nb[1] <= 3 and -1 <= nb[0] - (b[0] + b[2]) <= 3), None)
        whole = nb if lv is None else (lv[0], nb[1], nb[0] + nb[2] - lv[0], nb[3])
        over = any(o is not nb and _iou(o, nb) > 0 for o in names)
        tags.append(TagBox(tuple(int(v) for v in whole), tuple(int(v) for v in nb),
                           lv and tuple(int(v) for v in lv), "edges", over))
    return tags


def tag_body(tag, above=130, pad=18) -> tuple:
    """Area owned by the character standing on a tag. Tall, so a dead player's floating ghost is covered too."""
    x, y, w, h = tag[:4]
    c = x + w / 2
    half = max(w / 2, 25) + pad
    return (int(c - half), y - above, int(2 * half), above + h)
