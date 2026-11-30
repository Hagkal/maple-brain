"""Cut our own name-tag template from a labelled frame -> assets/self_tags/<name>.npy (+ <name>.json: where from).

    python tools/make_self_tag.py --frame F.png --name Kagai --point 766,560     # tag found under that point
    python tools/make_self_tag.py --frame F.png --name Kagai --box 749,580,36,17  # or the box itself
    python tools/make_self_tag.py ... --check 'data/sessions/<id>/frames/*.png'   # then: found on how many frames

The bot finds itself by this picture (perception/selfpos.py), and refuses to start without one for the character
it plays (`load_self_tag`). Pick a frame where the tag stands alone: a pet's tag drawn against ours merges with it.
`--point` is any point on the character (its head or body): the tag is the nearest text line on a dark box under it.
Frames may be native 1366x768 or a Mac Retina recording (2x + a title bar): those are brought to native first, the
same way msc-trainer's eval/frames.py `game_picture` does. A preview (4x) is written next to the template: look at it.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maplebrain.perception.selfpos import SELF_TAGS, cut_self_tag, find_self, tag_box_under  # noqa: E402

GAME_W, GAME_H = 1366, 768
EXACT_SHARE = 0.99      # (msc-trainer eval/frames.py) lossless snapshot: 99.86% of 2x2 blocks one colour


def is_pixel_copy(picture: np.ndarray, k: int) -> bool:
    first = picture[0::k, 0::k]
    same = np.ones(first.shape[:2], bool)
    for dy in range(k):
        for dx in range(k):
            if dy or dx:
                same &= (picture[dy::k, dx::k] == first).all(axis=-1)
    return float(same.mean()) >= EXACT_SHARE


def game_picture(image: np.ndarray) -> np.ndarray:
    """The game's 1366x768 picture: drop the window chrome above it, then one pixel per kxk block (a lossless
    pixel copy) or an area resample (compressed video). Copied from msc-trainer src/msc_trainer/eval/frames.py."""
    h, w = image.shape[:2]
    if (w, h) == (GAME_W, GAME_H):
        return image
    game_h = round(w * GAME_H / GAME_W)
    if game_h > h:
        raise ValueError(f"a {w}x{h} frame is shorter than a 1366:768 game picture")
    picture = image[h - game_h:]
    k = w // GAME_W
    if k > 1 and w == k * GAME_W and is_pixel_copy(picture, k):
        return np.ascontiguousarray(picture[k - 1::k, k - 1::k])
    return cv2.resize(picture, (GAME_W, GAME_H), interpolation=cv2.INTER_AREA)


def load_native(path) -> np.ndarray:
    im = cv2.imread(str(path))
    if im is None:
        raise SystemExit(f"can't read {path}")
    return game_picture(im)


def ints(s: str, n: int) -> tuple:
    v = tuple(int(x) for x in s.split(","))
    if len(v) != n:
        raise argparse.ArgumentTypeError(f"expected {n} comma-separated numbers, got {s!r}")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", required=True, help="a frame showing our tag clearly (png)")
    ap.add_argument("--name", required=True, help="the character's name, as on its tag (file name of the template)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--box", type=lambda s: ints(s, 4), help="x,y,w,h of the tag in native 1366x768 pixels")
    g.add_argument("--point", type=lambda s: ints(s, 2), help="x,y of a point on the character, tag below it")
    ap.add_argument("--out", type=Path, default=SELF_TAGS, help="folder (default assets/self_tags)")
    ap.add_argument("--note", default="", help="free text kept in the provenance file")
    ap.add_argument("--check", help="glob of frames: report on how many the new template finds a tag (and where)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing template")
    a = ap.parse_args(argv)

    frame = load_native(a.frame)
    box = a.box or tag_box_under(frame, a.point)
    if box is None:
        print(f"no tag found under {a.point}: pass --box x,y,w,h instead", file=sys.stderr)
        return 1
    tpl = cut_self_tag(frame, box)
    a.out.mkdir(parents=True, exist_ok=True)
    npy, meta, prev = a.out / f"{a.name}.npy", a.out / f"{a.name}.json", a.out / f"{a.name}_preview.png"
    if npy.exists() and not a.force:
        print(f"{npy} exists: --force to replace it", file=sys.stderr)
        return 1
    np.save(npy, tpl)
    src = Path(a.frame).resolve()
    meta.write_text(json.dumps({
        "name": a.name,
        "frame": str(src),
        "frame_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "box": [int(v) for v in box],
        "how": "box given" if a.box else f"auto: tag under point {list(a.point)}",
        "native": "frame brought to 1366x768 with game_picture (msc-trainer eval/frames.py)",
        "shape": list(tpl.shape),
        "made_at": dt.datetime.now().isoformat(timespec="seconds"),
        "tool": "tools/make_self_tag.py",
        "note": a.note,
    }, indent=2) + "\n", encoding="utf-8")
    cv2.imwrite(str(prev), cv2.resize(tpl, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    print(f"{a.name}: box {tuple(int(v) for v in box)} -> {npy} ({tpl.shape[1]}x{tpl.shape[0]}), preview {prev}")

    if a.check:
        paths = sorted(glob.glob(a.check))
        hits = []
        for p in paths:
            me = find_self(load_native(p), tpl)
            hits.append(me)
            print(f"  {Path(p).name}: " + (f"({me[0]}, {me[1]}) {me[4]:.2f}" if me else "-"))
        print(f"found on {sum(h is not None for h in hits)} of {len(paths)} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
