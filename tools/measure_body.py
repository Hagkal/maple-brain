"""Measure where a character's (or a pet's) body is around its name tag, into assets/bodies.json.

    python tools/measure_body.py --name Kagai --name "Brown Puppy" <lossless frames or dirs...>

Each frame is brought to 1366x768 with make_self_tag.game_picture (msc-trainer's, copied) when it isn't already.
The tag is found by its name's letters (tagtext.find_name, every letter pixel seen: score 1.0), and the picture
around it is cut, aligned on the tag box's top centre. Over many frames the background changes and the body
doesn't: a pixel within 12 levels of the stack's median in at least AGREE of the frames is body. The box holds
the rows and columns with at least 2 such pixels. Poses and facing vary (walking, attacking, a pet turning), so
the box is what stays put, not every claw; --preview writes the median picture for a look (keep it out of git:
other players' tags ghost through the stacked background).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from maplebrain.perception import hud, tagtext  # noqa: E402
from maplebrain.perception.selfpos import BODIES  # noqa: E402

W, ABOVE, BELOW = 160, 120, 4        # the crop around the tag's top centre
AGREE = 0.2                          # share of frames a body pixel matches the median in (background: ~0)
CLOSE = 12                           # ... within this many levels on every channel


def native(path: Path) -> np.ndarray:
    """A frame at the client's 1366x768 (Retina 2x snapshots undone: make_self_tag.game_picture)."""
    f = cv2.imread(str(path))
    if f.shape[:2] == (768, 1366):
        return f
    from make_self_tag import game_picture
    return game_picture(f)


def measure(frames, name: str, reader=None) -> tuple[dict | None, np.ndarray | None]:
    stack = []
    for f in frames:
        hit = tagtext.find_name(f, name, reader)
        if hit is None or hit.score < 1.0:
            continue
        cx, top = hit.box[0] + hit.box[2] // 2, hit.box[1]
        x0, y0 = cx - W // 2, top - ABOVE
        if x0 < 0 or y0 < 0 or x0 + W > f.shape[1]:
            continue
        stack.append(f[y0:top + BELOW, x0:x0 + W].astype(np.int16))
    if len(stack) < 10:
        return None, None
    s = np.stack(stack)
    med = np.median(s, 0)
    agree = (np.abs(s - med).max(-1) <= CLOSE).mean(0)[:ABOVE - 1]     # rows above the tag box
    m = agree >= AGREE
    rows, cols = np.nonzero(m.sum(1) >= 2)[0], np.nonzero(m.sum(0) >= 2)[0]
    if len(rows) == 0:
        return None, med
    body = {"left": int(cols.min()) - W // 2, "right": int(cols.max()) - W // 2,
            "top": int(rows.min()) - ABOVE, "bottom": int(rows.max()) - ABOVE,
            "frames": len(stack), "agree": AGREE,
            "how": "tools/measure_body.py: pixels matching the median of tag-aligned crops; px from the tag box's "
                   "top centre"}
    return body, med.astype(np.uint8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--ui", default="mac", help="hud UI layout (mac | windows)")
    ap.add_argument("--preview", help="folder to write each median picture to (not committed: other tags show in "
                                      "the stacked background)")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    hud.set_ui_layout(a.ui)
    files = []
    for p in map(Path, a.paths):
        files += sorted(p.glob("*.png")) if p.is_dir() else [p]
    frames = [native(p) for p in files]
    reader = tagtext.TagReader()
    data = json.loads(BODIES.read_text(encoding="utf-8")) if BODIES.exists() else {}
    for name in a.name:
        body, med = measure(frames, name, reader)
        if body is None:
            print(f"{name}: too few frames with its tag whole ({len(frames)} looked at)")
            continue
        body["measured_at"] = time.strftime("%Y-%m-%d")
        body["source"] = sorted({"/".join(p.parent.parts[-3:]) for p in files})
        data[name] = body
        if a.preview:
            cv2.imwrite(str(Path(a.preview) / f"body_{name.replace(' ', '_')}.png"), med)
        print(f"{name}: x {body['left']}..{body['right']}, y {body['top']}..{body['bottom']} "
              f"({body['right'] - body['left'] + 1}x{body['bottom'] - body['top'] + 1}) from {body['frames']} frames")
    BODIES.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
