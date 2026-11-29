"""Locate our own character by its name tag (high-passed grayscale normalized correlation).

A binary 'white text' mask failed on dim, anti-aliased tags over green grass (letters came out as fragments);
grayscale correlation of the whole tag (dark box + light letters) held up on clear maps but not under drifting
clouds/fog (East Rocky Mountain, manual 20261101_225745_2 286 s): the haze lightens the dark box and the score
fell to 0.38-0.47 with the tag still readable. High-pass first (frame minus its gaussian blur, sigma 2): the haze
is low-frequency, the letters are not -> 0.76-0.86 under that cloud. Validated on 11.5k frames of 30+ runs:
+448 frames found, 2 lost (0.61), 0 at a different spot; own tag median 0.91 (5th pct 0.75), anything else
(other players' tags, scenery) <= 0.59. Flat windows (blanked UI, black screens) score a fake 1.0 after the
high-pass -> windows with almost no texture are excluded. HUD/chat are blanked so chat text can never match.

The template is per character (`load_self_tag`): the tag shows the character's name, so another character's
template never matches (the upstream author's JenkinsJob tag found our Kagai on 0 of 22 Mac frames, CV review
2026-11-29 #10). `tools/make_self_tag.py` cuts one from a labelled frame; with none, `load_self_tag` refuses.
Later: read the tag's text with the banner glyph reader instead of matching a picture (not built yet).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .hud import ui_mask
from .tags import text_mask

SELF_TAGS = Path(__file__).resolve().parents[2] / "assets" / "self_tags"   # <name>.npy + <name>.json (provenance)
TAG_PAD = 3             # template = the glyphs' box + 3 px: the tag's dark box reaches 2-3 px past its letters
                        # (Kagai, f000200008: letters x 752-782 / y 583-593, dark box x 749-785 / y 580-595)

SIGMA = 2.0
MIN_STD = 3.0           # the window's high-passed std: below this it's flat (a real tag: >= ~10)


def _hp(g):
    return g - cv2.GaussianBlur(g, (0, 0), SIGMA)


def _match(h, t):
    """TM_CCOEFF_NORMED of high-passed `t` over high-passed `h`, flat windows set to -1."""
    r = cv2.matchTemplate(h, t, cv2.TM_CCOEFF_NORMED)
    th, tw = t.shape
    m = cv2.boxFilter(h, -1, (tw, th), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    m2 = cv2.boxFilter(h * h, -1, (tw, th), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    sd = np.sqrt(np.maximum(m2 - m * m, 0))[:r.shape[0], :r.shape[1]]
    r[(sd < MIN_STD) | ~np.isfinite(r)] = -1
    return r


def find_self(frame, template, near=None, radius=220, min_score=0.66, edges=True, ui=None):
    """Returns (x, y, w, h, score) of the tag, or None. `near` = (x, y) of the last tag centre-top. `edges`: also
    look for a tag cut by the screen's side (costs ~50 ms when there's nothing to find). `ui`: the frame's UI mask
    (1 = game world), default hud.ui_mask - the upstream Windows layout, whose chat box blanks y >= 630 for x 285-850;
    on our Mac frames the chat line starts at y ~700, so a tag standing low on screen is blanked (CV review #9)."""
    if template is None:
        raise ValueError("no self-tag template: load one with load_self_tag(<character name>)")
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g[(ui_mask(frame.shape) if ui is None else ui) == 0] = 0
    ox = oy = 0
    if near is not None:
        ry = min(radius, 90)                         # we can't move far vertically between frames
        ox, oy = max(0, int(near[0]) - radius), max(0, int(near[1]) - ry)
        g = g[oy:int(near[1]) + ry, ox:int(near[0]) + radius]
    if g.shape[0] < template.shape[0] or g.shape[1] < template.shape[1]:
        return None
    h, t = _hp(g), _hp(template.astype(np.float32))
    _, score, _, loc = cv2.minMaxLoc(_match(h, t))
    if score < min_score:
        return _at_edges(h, t, ox, oy, frame.shape[1], min_score) if edges else None
    return (loc[0] + ox, loc[1] + oy, template.shape[1], template.shape[0], float(score))


def _at_edges(h, t, ox, oy, frame_w, min_score, min_visible=44, step=1):
    """The tag partly off the screen (at a map's end the camera stops and we walk on to the edge,
    pkg_sprites3 69-76 s): match the visible part of the template against the frame's edge columns.
    Returns the full tag box, reaching past the edge. `h` = the high-passed (possibly cropped) search area at
    (ox, oy), `t` = the high-passed template."""
    th, tw = t.shape
    best = None
    for k in range(tw - 1, min_visible - 1, -step):
        if ox + h.shape[1] >= frame_w and h.shape[1] >= k:             # right edge: the tag's left part shows
            _, sc, _, loc = cv2.minMaxLoc(_match(h[:, h.shape[1] - k:], t[:, :k]))
            if sc >= min_score and (best is None or sc > best[4]):
                best = (frame_w - k, loc[1] + oy, tw, th, float(sc))
        if ox == 0 and h.shape[1] >= k:                                 # left edge: the tag's right part shows
            _, sc, _, loc = cv2.minMaxLoc(_match(h[:, :k], t[:, tw - k:]))
            if sc >= min_score and (best is None or sc > best[4]):
                best = (k - tw, loc[1] + oy, tw, th, float(sc))
    return best


class SelfTagMissing(RuntimeError):
    """No self-tag template for this character: we'd never find ourselves, so don't start."""


def self_tag_path(name: str, root: Path = SELF_TAGS) -> Path:
    return Path(root) / f"{name}.npy"


def load_self_tag(name: str, root: Path = SELF_TAGS) -> np.ndarray:
    """The grayscale name-tag template of character `name` (assets/self_tags/<name>.npy). Raises SelfTagMissing
    when there is none, instead of running with someone else's tag and silently never matching."""
    if not name:
        raise SelfTagMissing("no character name given: the self tag is per character (assets/self_tags/<name>.npy)")
    p = self_tag_path(name, root)
    if not p.exists():
        have = sorted(q.stem for q in Path(root).glob("*.npy")) if Path(root).exists() else []
        raise SelfTagMissing(
            f"no self-tag template for character {name!r} at {p} (have: {', '.join(have) or 'none'}). Cut one from a "
            f"frame where the tag is clear: python tools/make_self_tag.py --frame <png> --name {name} "
            f"--point <x>,<y> (a point on the character, tag below it) or --box <x>,<y>,<w>,<h>")
    t = np.load(p)
    if t.ndim != 2 or t.shape[0] < 8 or t.shape[1] < 12:
        raise SelfTagMissing(f"{p}: not a grayscale tag template (shape {t.shape})")
    return t


def self_tag_info(name: str, root: Path = SELF_TAGS) -> dict | None:
    """The provenance note saved next to the template (where it was cut from), or None."""
    p = Path(root) / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tag_box_under(frame, point, below=110, half_w=90, pad=TAG_PAD) -> tuple | None:
    """(x, y, w, h) of the name tag just under `point` (a point on the character: the tag is drawn under its feet),
    padded by `pad` around the letters, or None. Letters = light, unsaturated pixels (tags.text_mask) grouped into a
    line; the line must sit on a box darker than what's around it. Two tags touching (a pet's, drawn next to ours)
    come out as one: pick a frame where ours stands alone, or pass the box by hand."""
    px, py = int(point[0]), int(point[1])
    x0, y0 = max(0, px - half_w), max(0, py)
    x1, y1 = min(frame.shape[1], px + half_w), min(frame.shape[0], py + below)
    sub = frame[y0:y1, x0:x1]
    text = text_mask(sub) & ui_mask(frame.shape)[y0:y1, x0:x1]
    line = cv2.dilate(text, np.ones((3, 5), np.uint8))       # letters 1-2 px apart join; separate tags (>= 5) don't
    n, _, st, _ = cv2.connectedComponentsWithStats(line)
    v = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    best = None
    for i in range(1, n):
        x, y, w, h, _ = (int(c) for c in st[i])
        if not (7 <= h <= 16 and w >= 10):                   # glyph line (+ dilation): 9-14 px tall
            continue
        t = text[y:y + h, x:x + w]
        ys, xs = np.nonzero(t)
        if len(xs) < 15:
            continue
        gx0, gx1, gy0, gy1 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
        box = v[gy0:gy1, gx0:gx1][text[gy0:gy1, gx0:gx1] == 0]
        around = np.concatenate([v[max(0, gy0 - 8):max(0, gy0 - 4), gx0:gx1].ravel(),
                                 v[gy1 + 4:gy1 + 8, gx0:gx1].ravel()])
        if box.size == 0 or (around.size and box.mean() > around.mean() + 10):
            continue                                          # not on a dark box (light scenery, not a tag)
        d = abs((gx0 + gx1) / 2 - (px - x0)) + 0.5 * (gy0 - 0)
        if best is None or d < best[0]:
            best = (d, (int(x0 + gx0 - pad), int(y0 + gy0 - pad), int(gx1 - gx0 + 2 * pad), int(gy1 - gy0 + 2 * pad)))
    return best[1] if best else None


def cut_self_tag(frame, box) -> np.ndarray:
    """The grayscale template inside `box` (x, y, w, h) of a native 1366x768 BGR frame."""
    x, y, w, h = (int(c) for c in box)
    if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0] or w < 12 or h < 8:
        raise ValueError(f"tag box {box} is not inside the {frame.shape[1]}x{frame.shape[0]} frame")
    return np.ascontiguousarray(cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY))
