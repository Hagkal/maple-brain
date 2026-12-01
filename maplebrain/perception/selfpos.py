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
On a lossless frame, `find_self_and_pet` first looks for our name's own letters (perception/tagtext.py): exact,
and found under or over the pet's tag; the template is the fallback (lossy frames, fades, portal light).
"""
import json
from dataclasses import dataclass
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


# ------------------------------------------------------------------------------- us and our pet, by name
BODIES = Path(__file__).resolve().parents[2] / "assets" / "bodies.json"     # tools/measure_body.py


def load_body(name: str, path: Path = BODIES) -> dict | None:
    """Where `name`'s body is around its name tag, measured on lossless frames (tools/measure_body.py):
    {left, right, top, bottom} in px from the tag box's top centre (x right, y down; top < 0: above the tag), plus
    how it was measured. None when `name` hasn't been measured."""
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get(name)


def body_box(tag, body: dict) -> tuple:
    """(x, y, w, h) of the body standing on `tag` (x, y, w, h: its name tag's box), from load_body's measure."""
    cx, top = tag[0] + tag[2] / 2, tag[1]
    x0, x1 = int(round(cx + body["left"])), int(round(cx + body["right"])) + 1
    y0, y1 = int(round(top + body["top"])), int(round(top + body["bottom"])) + 1
    return (x0, y0, x1 - x0, y1 - y0)


@dataclass
class SelfPet:
    """Our tag and our pet's. `me` / `pet`: (x, y, w, h, score) of the tag box or None with `me_why` / `pet_why`;
    `me_how`: "name" (our letters, exact) or "template" (find_self). `on_top`: "self" or "pet" when the two tags
    overlap (the other's letters are greyed under it), None otherwise or when unknown. `me_body` / `pet_body`:
    (x, y, w, h) over each tag (assets/bodies.json), None when not measured."""
    me: tuple | None = None
    me_how: str | None = None
    me_why: str | None = None
    pet: tuple | None = None
    pet_how: str | None = None
    pet_why: str | None = None
    on_top: str | None = None
    me_body: tuple | None = None
    pet_body: tuple | None = None

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def _overlap(a, b) -> bool:
    return a is not None and b is not None and a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and \
        a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def find_self_and_pet(frame, name: str, pet: str | None = None, template=None, near=None, pet_near=None,
                      reader=None, ui=None, min_score=0.66, pet_template=None, pet_score=0.7) -> SelfPet:
    """Our tag and our pet's, by name. Ours: our letters (tagtext.find_name: white, or grey under the pet's box), near
    `near` (last tag top centre) and then anywhere; else `template` (find_self) when given. The pet's: its name's
    letters near `pet_near`, then near us, then anywhere (another player's pet can share the name: the nearest is
    ours), else `pet_template` (find_self at `pet_score`) near where it was. Needs a lossless 1:1 frame for the
    names; `ui`: as find_self. `pet_how` says which found it."""
    from . import tagtext
    out = SelfPet()
    reader = reader or tagtext._reader()
    hit = None
    try:
        if near is not None:
            hit = tagtext.find_name(frame, name, reader, ui=ui, near=near)
        hit = hit or tagtext.find_name(frame, name, reader, ui=ui)
    except KeyError as e:                                   # a letter of the name not harvested yet
        out.me_why = f"name not readable: {e}"
    if hit is not None:
        out.me, out.me_how = (*hit.box, round(hit.score, 3)), "name"
    elif template is not None:
        me = find_self(frame, template, near=near, min_score=min_score, ui=ui) if near is not None else None
        me = me or find_self(frame, template, min_score=min_score, ui=ui)
        if me is not None:
            out.me, out.me_how = (me[0], me[1], me[2], me[3], round(float(me[4]), 3)), "template"
    if out.me is None:
        out.me_why = out.me_why or "tag not found (by name" + (" or template)" if template is not None else ")")
    phit = None
    if pet:
        try:
            for where in (pet_near, (out.me[0] + out.me[2] / 2, out.me[1]) if out.me else None):
                if where is not None and phit is None:
                    phit = tagtext.find_name(frame, pet, reader, ui=ui, near=where)
            phit = phit or tagtext.find_name(frame, pet, reader, ui=ui)
        except KeyError as e:
            out.pet_why = f"name not readable: {e}"
        if phit is not None:
            out.pet, out.pet_how = (*phit.box, round(phit.score, 3)), "name"
        elif pet_template is not None:
            for where in (pet_near, (out.me[0] + out.me[2] / 2, out.me[1]) if out.me else None):
                if where is not None and out.pet is None:
                    ph = find_self(frame, pet_template, near=where, radius=160, min_score=pet_score, edges=False,
                                   ui=ui)
                    if ph is not None and not _overlap(ph[:4], out.me):
                        out.pet, out.pet_how = (ph[0], ph[1], ph[2], ph[3], round(float(ph[4]), 3)), "template"
        if out.pet is None:
            out.pet_why = out.pet_why or "pet tag not found"
    if hit is not None and phit is not None and _overlap(hit.box, phit.box):
        if hit.on_top >= 0.9 > phit.on_top:
            out.on_top = "self"
        elif phit.on_top >= 0.9 > hit.on_top:
            out.on_top = "pet"
    me_b, pet_b = load_body(name), load_body(pet) if pet else None
    if out.me is not None and me_b:
        out.me_body = body_box(out.me, me_b)
    if out.pet is not None and pet_b:
        out.pet_body = body_box(out.pet, pet_b)
    return out


def split_tags(boxes, me=None, pet=None, min_w: int = 12) -> list[tuple[tuple, str]]:
    """find_tags boxes labelled "self", "pet" or "other". find_tags merges touching tags ("Kagai" + "Brown Puppy",
    or a stranger's beside ours) into one box: such a box is cut at our and the pet's tag boxes, and what's left
    beside them (at least `min_w` px wide) is "other". Boxes (x, y, w, h); me / pet: tag boxes or None."""
    out = []
    mine = [(b, k) for b, k in ((me, "self"), (pet, "pet")) if b is not None]
    for box in boxes:
        x, y, w, h = (int(v) for v in box[:4])
        hits = [(b, k) for b, k in mine if _overlap((x, y, w, h), b)]
        if not hits:
            out.append(((x, y, w, h), "other"))
            continue
        spans = sorted((max(x, int(b[0])), min(x + w, int(b[0] + b[2])), k) for b, k in hits)
        for a, e, k in spans:
            out.append(((a, y, e - a, h), k))
        cut = x
        for a, e, _ in spans:
            if a - cut >= min_w:
                out.append(((cut, y, a - cut, h), "other"))
            cut = max(cut, e)
        if x + w - cut >= min_w:
            out.append(((cut, y, x + w - cut, h), "other"))
    return out
