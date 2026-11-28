"""The map's name, from the minimap window's banner (the larger minimap, with the map's street and name beside
its icon).

The banner is found by its own background colour, not through the minimap window below it, so it is read even when
the window is measured wrong or the map is wider than the window. Its second line is the map's name, drawn white
(every channel >= 170; the background and the text's shadow never reach that). Every known map name is drawn in
Arial Bold 12 px, unsmoothed, the closest common font to the game's, and the line is scored against each: the right
name wins clearly unless another name differs from it by a character or two (Line 1 vs Line 2 <Area 1>, Forest III vs
IV), which is when the minimap's picture and `identify.name_scores` decide instead.

Measured on 7 maps of a lossless Mac session (exact client pixels): the right name ranked first on all 7, at
0.67-0.80, ahead of the next different name by 0.07-0.31.
"""
import os
from pathlib import Path

import cv2
import numpy as np

BG = np.array([204, 187, 153], np.uint8)   # the banner's background, BGR
INK = 170                                   # text pixels: every channel at least this
CELL = 12                                   # a text line's rows, from the top of its capitals (holds descenders)
TEXT_X = 43                                 # the text starts right of the map's icon
SEARCH = (0, 0, 480, 200)                   # where the banner can be: x0, y0, x1, y1
NAME_SIZE = 12
FONTS = (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arialbd.ttf",
         Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
         Path("/Library/Fonts/Arial Bold.ttf"))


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


def find_banner(frame, area=SEARCH) -> tuple | None:
    """(x0, y0, x1, y1) of the banner's background on screen, or None (compact minimap, closed or covered)."""
    ax0, ay0, ax1, ay1 = area
    bg = (frame[ay0:ay1, ax0:ax1] == BG).all(-1)
    body = max(_runs(bg.sum(1) >= 15), key=lambda r: r[1] - r[0], default=None)
    if body is None or body[1] - body[0] < 20:
        return None
    y0, y1 = body
    cols = np.nonzero(bg[y0:y1].sum(0) >= (y1 - y0) // 2)[0]
    if len(cols) == 0:
        return None
    return ax0 + int(cols[0]), ay0 + y0, ax0 + int(cols[-1]) + 1, ay0 + y1


def text_lines(frame) -> list[np.ndarray]:
    """The banner's text lines as bool ink masks, CELL rows each, cropped to their ink: [street, name] normally."""
    b = find_banner(frame)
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
        out.append(cell[:, cols[0]:cols[-1] + 1])
    return out


def _font():
    from PIL import ImageFont
    for p in FONTS:
        if p.exists():
            return ImageFont.truetype(str(p), NAME_SIZE)
    raise OSError("no Arial Bold found")


def _draw(text: str, font) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.new("L", (int(font.getlength(text)) + 8, NAME_SIZE + 10), 0)
    d = ImageDraw.Draw(im)
    d.fontmode = "1"
    d.text((2, 2), text, fill=255, font=font)
    a = np.array(im) > 0
    ys, xs = np.nonzero(a)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)


class NameRanker:
    """Scores a banner's name line against every map name. Built once: drawing the names is the slow part."""

    def __init__(self, names):
        font = _font()
        self.drawn = {n: _draw(n, font) for n in sorted({n for n in names if n})}

    def rank(self, frame) -> list[tuple[float, str]]:
        """[(score, name)], best first; [] when there is no banner to read."""
        lines = self.text_lines(frame)
        if len(lines) < 2:
            return []
        line = lines[-1]
        padded = np.pad(line.astype(np.float32), ((4, 4), (4, 4)))
        out = []
        for name, t in self.drawn.items():
            if t.shape[0] > padded.shape[0] or t.shape[1] > padded.shape[1] + 8:
                continue
            s = float(cv2.matchTemplate(padded, t[:, :padded.shape[1]], cv2.TM_CCORR_NORMED).max())
            out.append((s * min(t.shape[1], line.shape[1]) / max(t.shape[1], line.shape[1]), name))
        return sorted(out, reverse=True)

    text_lines = staticmethod(text_lines)
