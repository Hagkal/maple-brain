"""The map's name, read from the minimap window's banner: the larger minimap prints the map's street and name beside
its icon. This is what the game itself says, so identify() asks it first and falls back to the minimap's picture
only when it can't be read.

**Finding it.** The banner is found by its own background colour, (153, 187, 204) RGB (within BG_TOL), not through the minimap window
under it, so it is read even when the window is measured wrong or the map is wider than the window. Its two text
lines are white (every channel >= 170; the background and the text's dark shadow never reach that), the street
above the name. This needs the client's exact pixels: a lossless capture at 1:1 (on a Retina Mac, macOS' 2x copy
undone), not compressed video.

**Reading it.** Letters are matched against the client's own letter images (`assets/banner_glyphs.npz`, cut from
real banners by `tools/banner_glyphs.py`; the game's font is not a font file we have). A line splits into runs of
inked columns; letters touching their neighbour share a run. Each run is read as the sequence of letters that covers
it end to end, each within 12 % of its ink (a letter's antialiased edge varies a little with its neighbours). A run
no known letters explain is a wildcard for as many letters as its width allows. Spaces aren't read, and `I` and `l`
are drawn alike, so names are compared without spaces and with `I` as `l`.

**Naming the map.** The reading is matched against every map's name (assets/mcw/manifest.json: every map of the
client, not only those with a minimap picture): one match names the map; several (a letter not yet harvested, e.g.
Line 1 vs Line 2 when no banner with a 1 was harvested) narrow the minimap's choice to them. A banner read but
matching no name at all is `unknown`: the caller abstains (a picture match would guess) and may save the crop.

Measured on a 278-frame lossless Mac session (7 maps): 260 of 264 labeled frames read to the right name, none wrong,
~25 ms a frame; the 4 others are mid map-change, the banner fading. With each map's banner left out of the letters,
6 of 7 were still read to the right name alone, and the 7th narrowed to 5 names.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BG = np.array([204, 187, 153], np.uint8)   # the banner's background, BGR
BG_TOL = 12                                 # a background pixel: every channel within this of BG. Lossless Mac frames:
                                            # exact (262 of 278 found at 0, the same at 12). Windows frames scaled
                                            # 3440 -> 1366 (tests/fixtures/mapid): 1/17 found at 0, 16 at 8, 17 at 12.
                                            # (The lossy Mac videos of 2026-11-27 show the compact minimap: no banner.)
EXACT_EDGE = 0.9                            # an exact banner (client pixels 1:1): this share of its bottom row and right
                                            # column exactly BG. Lossless: 0.98 (2 fading frames 0.33); scaled: 0.0
INK = 170                                   # text pixels: every channel at least this
CELL = 12                                   # a text line's rows, from the top of its capitals (holds descenders)
TEXT_X = 43                                 # the text starts right of the map's icon
SEARCH = (0, 0, 480, 200)                   # where the banner can be: x0, y0, x1, y1
MAX_ERR = 0.12                              # a letter matches with at most this share of its ink pixels different
ALIKE = {"I": "l"}                          # drawn the same: read as one
GLYPHS = Path(__file__).resolve().parents[2] / "assets" / "banner_glyphs.npz"


def _runs(b) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(b):
        if b[i]:
            e = i
            while e < len(b) and b[e]:
                e += 1
            out.append((i, e))
            i = e
        i += 1
    return out


def _trim(m: np.ndarray) -> np.ndarray:
    c = np.nonzero(m.any(0))[0]
    return m[:, c[0]:c[-1] + 1] if len(c) else m[:, :0]


def canon(text: str) -> str:
    """A name as the banner can be compared with it: no spaces, alike letters as one."""
    return "".join(ALIKE.get(c, c) for c in text if c != " ")


def find_banner(frame, area=SEARCH) -> tuple | None:
    """(x0, y0, x1, y1) of the banner's background on screen, or None (compact minimap, closed or covered)."""
    ax0, ay0, ax1, ay1 = area
    bg = (np.abs(frame[ay0:ay1, ax0:ax1].astype(np.int16) - BG) <= BG_TOL).all(-1)
    body = max(_runs(bg.sum(1) >= 15), key=lambda r: r[1] - r[0], default=None)
    if body is None or body[1] - body[0] < 20:
        return None
    y0, y1 = body
    cols = np.nonzero(bg[y0:y1].sum(0) >= (y1 - y0) // 2)[0]
    if len(cols) == 0:
        return None
    return ax0 + int(cols[0]), ay0 + y0, ax0 + int(cols[-1]) + 1, ay0 + y1


def is_exact(frame, rect: tuple) -> bool:
    """Whether the banner at `rect` is the client's exact pixels: only then are its letters read and its edges used
    to measure the window (a scaled or compressed picture blurs both by a pixel)."""
    x0, y0, x1, y1 = rect
    edge = np.concatenate([frame[y1 - 1, x0:x1], frame[y0 + 1:y1 - 1, x1 - 1]])
    return bool(len(edge)) and float((edge == BG).all(-1).mean()) >= EXACT_EDGE


def text_lines(frame, rect: tuple | None = None) -> list[np.ndarray]:
    """The banner's text lines as bool ink masks, CELL rows each, cropped to their ink: [street, name] normally.
    `rect`: the banner, when find_banner already found it."""
    return [m for m, _, _ in _placed_lines(frame, rect)]


def _placed_lines(frame, rect: tuple | None = None) -> list[tuple[np.ndarray, int, int]]:
    """text_lines with where each sits: (mask, frame y of its top row, frame x of its first column)."""
    b = rect or find_banner(frame)
    if b is None:
        return []
    x0, y0, x1, y1 = b
    ink = (frame[y0:y1, x0 + TEXT_X:x1 - 3] >= INK).all(-1)
    rows: list[tuple[int, int]] = []
    for a, e in _runs(ink.any(1)):              # a line's rows can be a row apart (capitals' tops)
        if rows and a - rows[-1][1] <= 1:
            rows[-1] = (rows[-1][0], e)
        else:
            rows.append((a, e))
    out = []
    for a, e in rows:
        if e - a < 6:
            continue                             # a fragment, not text
        cell = ink[a:a + CELL]
        if cell.shape[0] < CELL:
            cell = np.pad(cell, ((0, CELL - cell.shape[0]), (0, 0)))
        cols = np.nonzero(cell.any(0))[0]
        out.append((_trim(cell), y0 + a, x0 + TEXT_X + (int(cols[0]) if len(cols) else 0)))
    return out


# ------------------------------------------------------------------------------------------------------- letters
Glyphs = dict[str, list[np.ndarray]]            # letter -> its forms (bool masks, CELL rows)


def load_glyphs(path: Path | None = None) -> Glyphs:
    """The shipped letters (GLYPHS). Missing is an error, not an empty set: without them every map would silently fall
    back to the minimap picture (191 of 264 frames instead of 260)."""
    path = GLYPHS if path is None else path
    if not path.exists():
        raise FileNotFoundError(f"banner letters missing: {path} (tools/banner_glyphs.py builds them)")
    out: Glyphs = {}
    with np.load(path) as z:
        for key in sorted(z.files):             # "<code point>_<form>"
            code, _ = key.split("_")
            out.setdefault(chr(int(code)), []).append(z[key].astype(bool))
    return out


def save_glyphs(glyphs: Glyphs, path: Path = GLYPHS) -> None:
    np.savez_compressed(path, **{f"{ord(ch)}_{i}": f.astype(np.uint8)
                                 for ch, forms in glyphs.items() for i, f in enumerate(forms)})


def harvest(lines: list[tuple[np.ndarray, list[str]]], passes: int = 4) -> Glyphs:
    """Cut letters out of text lines whose text a person read. `lines`: (ink mask, the letters in each of its runs,
    in order: ["V", "i", "c", "to", ...] where "t" and "o" touch). Runs of one letter are cut as they are; a run
    of several is split where its pieces best match those letters' forms seen alone elsewhere."""
    import itertools
    glyphs: Glyphs = {}

    def add(ch, m):
        m = _trim(m)
        forms = glyphs.setdefault(ch, [])
        if m.shape[1] and not any(f.shape == m.shape and np.array_equal(f, m) for f in forms):
            forms.append(m)

    def diff(a, b):
        w = max(a.shape[1], b.shape[1])
        return int((np.pad(a, ((0, 0), (0, w - a.shape[1]))) != np.pad(b, ((0, 0), (0, w - b.shape[1])))).sum())

    for p in range(passes):
        for m, groups in lines:
            rs = _runs(m.any(0))
            if len(rs) != len(groups):
                raise ValueError(f"{len(rs)} runs of ink but {len(groups)} groups: {groups}")
            for (a, b), grp in zip(rs, groups):
                piece = m[:, a:b]
                if len(grp) == 1:
                    add(grp, piece)
                    continue
                if p < passes - 1:
                    continue                    # split only once the lone letters are known
                best = None
                for cuts in itertools.combinations(range(1, b - a), len(grp) - 1):
                    bounds = (0, *cuts, b - a)
                    parts = [_trim(piece[:, x0:x1]) for x0, x1 in zip(bounds, bounds[1:])]
                    if any(q.shape[1] == 0 for q in parts):
                        continue
                    cost = sum(min(diff(q, f) for f in glyphs[ch]) if ch in glyphs else 3
                               for ch, q in zip(grp, parts))
                    if best is None or cost < best[0]:
                        best = (cost, parts)
                if best is None:
                    raise ValueError(f"can't split a run into {grp!r}")
                for ch, q in zip(grp, best[1]):
                    add(ch, q)
    return glyphs


def _explain(piece: np.ndarray, flat) -> str | None:
    """The letters that cover the run `piece` end to end, each within MAX_ERR of a form; the closest such reading."""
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
            if d <= MAX_ERR * ink and cost[x] + d / ink < cost[x + w]:
                cost[x + w], back[x + w] = cost[x] + d / ink, (x, ch)
    if cost[w_all] == float("inf"):
        return None
    out, x = [], w_all
    while x > 0:
        x, ch = back[x]
        out.append(ch)
    return "".join(reversed(out))


def read_line(m: np.ndarray, glyphs: Glyphs) -> re.Pattern:
    """A text line as a pattern over `canon` names: each run's letters, or a wildcard sized by its width."""
    parts = []
    for a, b, got in _read_runs(m, glyphs):
        w = b - a
        parts.append(re.escape(canon(got)) if got is not None else ".{%d,%d}" % (max(1, w // 9), max(1, (w + 1) // 3)))
    return re.compile("".join(parts))


def _read_runs(m: np.ndarray, glyphs: Glyphs) -> list[tuple[int, int, str | None]]:
    """Each run of inked columns of a line: (first column, end column, its letters or None: a wildcard)."""
    flat = [(ch, f, max(int(f.sum()), 1)) for ch, forms in glyphs.items() for f in forms]
    return [(a, b, _explain(m[:, a:b], flat)) for a, b in _runs(m.any(0))]


ABSENT, UNKNOWN, CANDIDATES, INEXACT = "absent", "unknown", "candidates", "inexact"
MAX_SHIFT = 12                              # an inexact banner's colours are corrected when every channel is within this


def colour_shift(frame, rect: tuple) -> tuple | None:
    """How far the banner's background is from BG, per channel (B, G, R), measured on its background pixels (those
    within BG_TOL, the median); None when there are too few. A capture in another colour space shifts it by a few
    units (live, 2026-11-30: (203, 186, 159) for (204, 187, 153))."""
    x0, y0, x1, y1 = rect
    px = frame[y0:y1, x0:x1].reshape(-1, 3).astype(np.int16)
    px = px[(np.abs(px - BG) <= BG_TOL).all(-1)]
    if len(px) < 50:
        return None
    return tuple(int(v) for v in np.median(px, axis=0) - BG)


def corrected(frame, rect: tuple, shift: tuple) -> np.ndarray:
    """A copy of `frame` with the banner's colours mapped back: each channel scaled about white so the background
    lands on BG and white stays white (a colour-space conversion moves pale colours, not 255)."""
    x0, y0, x1, y1 = rect
    out = frame.copy()
    v = frame[y0:y1, x0:x1].astype(np.float32)
    seen = BG.astype(np.float32) + np.array(shift, np.float32)
    gain = (255.0 - BG.astype(np.float32)) / np.maximum(255.0 - seen, 1.0)
    out[y0:y1, x0:x1] = np.clip(np.rint(255.0 - (255.0 - v) * gain), 0, 255).astype(np.uint8)
    return out


@dataclass
class BannerRead:
    """What the banner says. `status`: ABSENT (no banner to read: compact minimap, closed, covered, fading),
    UNKNOWN (read, but it names no known map: abstain, never fall back to a picture match), CANDIDATES (`names`:
    the maps it can be naming, one or a few), or INEXACT: found, but its colours are off by `shift` (another capture
    colour space). An inexact banner is read only when its colours, corrected, give exact pixels again; its `names`
    are then a hint the minimap must confirm (identify), and empty when it couldn't be read. `rect`: the banner on
    screen (None when absent); `pattern`: the reading."""
    status: str
    names: frozenset = frozenset()
    rect: tuple | None = None
    pattern: str = ""
    exact: bool = False           # the banner's pixels are the client's own (else it's seen but not read: ABSENT)
    shift: tuple | None = None    # INEXACT: the background's colour offset, B, G, R

    def crop(self, frame) -> np.ndarray | None:
        """The banner's pixels, to save for the letter harvest when the read is UNKNOWN."""
        if self.rect is None:
            return None
        x0, y0, x1, y1 = self.rect
        return np.ascontiguousarray(frame[y0:y1, x0:x1])


class BannerReader:
    """Which names the banner can be showing. Built once."""

    def __init__(self, names, glyphs: Glyphs | None = None):
        self.glyphs = load_glyphs() if glyphs is None else glyphs
        if not self.glyphs:
            raise ValueError("no banner letters: the banner can't be read")
        self.by_canon: dict[str, set[str]] = {}
        for n in names:
            if n:
                self.by_canon.setdefault(canon(n), set()).add(n)

    @classmethod
    def from_manifest(cls, root: Path, glyphs: Glyphs | None = None) -> "BannerReader":
        """Every map name of assets/mcw/manifest.json (all exported maps, with a minimap picture or not)."""
        return cls(manifest_names(root).values(), glyphs)

    def read(self, frame) -> BannerRead:
        b = find_banner(frame)
        if b is None:
            return BannerRead(ABSENT)
        if not is_exact(frame, b):
            shift = colour_shift(frame, b)
            if shift is None or not any(shift) or max(abs(v) for v in shift) > MAX_SHIFT:
                return BannerRead(ABSENT, rect=b)        # scaled, compressed or fading: letters can't be trusted
            fixed = corrected(frame, b, shift)
            if not is_exact(fixed, b):
                return BannerRead(INEXACT, rect=b, shift=shift)     # off in colour and blurred: not read
            lines = text_lines(fixed, b)
            if len(lines) < 2:
                return BannerRead(INEXACT, rect=b, shift=shift)
            pat = read_line(lines[-1], self.glyphs)
            got = frozenset(n for k, ns in self.by_canon.items() if pat.fullmatch(k) for n in ns)
            return BannerRead(INEXACT, got, b, pat.pattern, False, shift)
        lines = text_lines(frame, b)
        if len(lines) < 2:
            return BannerRead(ABSENT, rect=b, exact=True)    # not enough ink to be read
        pat = read_line(lines[-1], self.glyphs)
        got = frozenset(n for k, ns in self.by_canon.items() if pat.fullmatch(k) for n in ns)
        return BannerRead(CANDIDATES if got else UNKNOWN, got, b, pat.pattern, True)

    def read_debug(self, frame) -> dict:
        """What the reader saw, for a live overlay; builds nothing read() uses (state and candidates are read()'s own).
        Frame coordinates (client px). {box: (x0, y0, x1, y1) | None, state, lines: [{y0, y1, runs: [{x0, x1,
        read: letters | None (a wildcard)}]}], candidates: [names], shift: (B, G, R) | None}. Lines are read only from
        an exact banner, or an inexact one whose corrected colours are exact (state "inexact", shift set)."""
        r = self.read(frame)
        lines = []
        src = corrected(frame, r.rect, r.shift) if r.status == INEXACT and r.pattern else frame
        if r.rect is not None and (r.exact or src is not frame):
            for m, ly, lx in _placed_lines(src, r.rect):
                lines.append({"y0": ly, "y1": ly + m.shape[0],
                              "runs": [{"x0": lx + a, "x1": lx + b, "read": got}
                                       for a, b, got in _read_runs(m, self.glyphs)]})
        return {"box": r.rect, "state": r.status, "lines": lines, "candidates": sorted(r.names), "shift": r.shift}

    def names(self, frame) -> set[str] | None:
        """The map names the banner's name line matches ({} when none does); None when there's no banner to read."""
        r = self.read(frame)
        return None if r.status == ABSENT else set(r.names)


def manifest_names(root: Path) -> dict[int, str]:
    """Map id -> name for every map assets/mcw/manifest.json lists (maps without a name are left out)."""
    path = Path(root) / "manifest.json"
    if not path.exists():
        return {}                                   # no assets built: nothing to name (identify says so)
    m = json.loads(path.read_text(encoding="utf-8"))["maps"]
    return {int(k): v["name"] for k, v in m.items() if v.get("name")}


def load_source(path: Path) -> list[tuple[np.ndarray, list[str]]]:
    """The lines a glyph source (tools/banner_glyphs.py) names: each banner crop's street and name with their runs."""
    import cv2
    spec = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for item in spec["banners"]:
        frame = cv2.imread(str(path.parent / item["file"]))
        lines = text_lines(frame)
        for key, line in (("street", 0), ("name", 1)):
            if key in item:
                out.append((lines[line], item[key].split(" ")))
    return out


_DEBUG_READER: dict = {}


def read_debug(frame, reader: "BannerReader | None" = None) -> dict:
    """BannerReader.read_debug with a reader of every map name in assets/mcw (built once) when none is given."""
    if reader is None:
        if "r" not in _DEBUG_READER:
            _DEBUG_READER["r"] = BannerReader.from_manifest(Path(__file__).resolve().parents[2] / "assets" / "mcw")
        reader = _DEBUG_READER["r"]
    return reader.read_debug(frame)
