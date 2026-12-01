"""Build assets/tag_glyphs.npz, the letters the name-tag reader matches (maplebrain/perception/tagtext.py).

    python tools/tag_glyphs.py [tests/fixtures/private/tagtext/glyphs.json]
    python tools/tag_glyphs.py --show <crop.png> [x0,x1]     # a tag line's runs, to write its "runs"

The source (tests/fixtures/private/tagtext/glyphs.json: most letters come from other players' tags, so it and
those crops stay out of git) lists tag crops (tests/fixtures/tagtext or private/tagtext: lossless frames at 1:1,
each folder's labels.json gives each crop's find_tags box) and the text a person read, run by run, as banner_glyphs.py does: runs of inked columns separated by
spaces, letters that touch share a run ("S a mt h e" ...); a space between words is written "_". `x` limits the line
to those crop columns (another tag beside it); `cap`: 5 for a mob's name (printed 2 rows lower in its box). Every line is read back with the letters cut; any misread stops the
build and nothing is written.

Spacing (assets/tag_spacing.json): the gap between two letters in different runs is the first one's right bearing
plus the second's left bearing, plus SPACE columns between words; fitted here from the same tags, and any gap that
doesn't fit stops the build too (the font is a bitmap: they fit exactly).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maplebrain.nav.banner import _runs, _trim, harvest  # noqa: E402
from maplebrain.perception.tagtext import (_explain, BOX_PAD_L, BOX_PAD_R, CAP_Y, GLYPHS, MAX_ERR,  # noqa: E402
                                          SPACING, save_glyphs, save_spacing, tag_line)

FIX = ROOT / "tests" / "fixtures" / "tagtext"                  # crops naming only us, our pet, NPCs, mobs
PRIVATE = ROOT / "tests" / "fixtures" / "private" / "tagtext"  # crops naming other players: gitignored, local only
DIRS = (FIX, PRIVATE)


def crop(file: str) -> Path:
    """A crop's path, in the public or the private folder."""
    for d in DIRS:
        if (d / file).exists():
            return d / file
    raise FileNotFoundError(f"{file}: in neither {FIX} nor {PRIVATE}")


def _boxes() -> dict:
    out = {}
    for d in DIRS:
        if (d / "labels.json").exists():
            spec = json.loads((d / "labels.json").read_text(encoding="utf-8"))
            out.update({t["file"]: t["box"] for t in spec["tags"]})
    return out


def line_of(file: str, x=None, box=None, cap=CAP_Y) -> np.ndarray:
    """The tag line's CELL-row ink mask in crop `file`, cut to columns `x` and to its ink."""
    frame = cv2.imread(str(crop(file)))
    ln = tag_line(frame, box or _boxes()[file])
    if ln is None or ln.top is None:
        raise ValueError(f"{file}: no tag line with a box seen")
    m = ln.mask(cap).copy()
    if x is not None:
        m[:, :x[0]] = False
        m[:, x[1]:] = False
    return _trim(m)


def show(file: str, x=None) -> None:
    m = line_of(file, x)
    rs = _runs(m.any(0))
    print(f"{len(rs)} runs, widths {[b - a for a, b in rs]}, gaps {[c - b for (_, b), (c, _) in zip(rs, rs[1:])]}")
    for r in m:
        print("".join("#" if v else "." for v in r))


def fit_spacing(gaps, box_l=None, box_r=None):
    """Right and left bearings per letter and the space's width from observed gaps (a, b, gap, spaced): gap = rb[a] +
    lb[b] (+ space). Pairs only fix sums, so letters linked by pairs form groups whose bearings are known up to a
    shift; a group holding a letter whose box margin was measured (box_l = lb + BOX_PAD_L, box_r = rb + BOX_PAD_R)
    is pinned by it (group 0). Each other group is shifted so its smallest left bearing is 1 and keeps its own
    number: the reader allows a column of slack between letters of different unpinned groups. A letter with no
    bearing at all (seen only after a space) takes `default`. Returns ({lb, rb, group, default, space}, gaps that
    don't fit, contradictions)."""
    box_l, box_r = box_l or {}, box_r or {}
    eqs = {}
    for a, b, g, sp in gaps:
        if not sp:
            eqs.setdefault(("rb", a), []).append((("lb", b), g))
            eqs.setdefault(("lb", b), []).append((("rb", a), g))
    pins = {**{("lb", k): v - BOX_PAD_L for k, v in box_l.items()}, **{("rb", k): v - BOX_PAD_R for k, v in box_r.items()}}
    value, group, bad = {}, {}, []
    nodes = sorted(set(eqs) | set(pins))
    gid = 0
    for start in sorted(nodes, key=lambda n: n not in pins):      # pinned groups first
        if start in value:
            continue
        pinned = start in pins
        g = 0 if pinned else (gid := gid + 1)
        value[start] = pins[start] if pinned else 1
        group[start], queue = g, [start]
        while queue:
            n = queue.pop()
            for m, gap in eqs.get(n, []):
                want = gap - value[n]
                if m not in value:
                    value[m], group[m] = want, g
                    queue.append(m)
                elif value[m] != want:
                    bad.append(f"bearing {m} is {value[m]} and {want}")
            if n in pins and value[n] != pins[n]:
                bad.append(f"bearing {n} fits pairs as {value[n]}, its box margin as {pins[n]}")
    for g in {g for g in group.values() if g}:                     # unpinned: smallest left bearing 1
        lbs = [value[n] for n in value if group[n] == g and n[0] == "lb"]
        shift = (min(lbs) - 1) if lbs else 0
        for n in value:
            if group[n] == g:
                value[n] += -shift if n[0] == "lb" else shift
    lb = {k: v for (side, k), v in value.items() if side == "lb"}
    rb = {k: v for (side, k), v in value.items() if side == "rb"}
    default = 1
    exact = [(a, b, g) for a, b, g, sp in gaps if sp and group.get(("rb", a), -1) == group.get(("lb", b), -2) == 0]
    spaces = {g - rb[a] - lb[b] for a, b, g in exact} or \
        {g - rb.get(a, default) - lb.get(b, default) for a, b, g, sp in gaps if sp}
    space = min(spaces) if spaces else None
    misfit = [(a, b, g, sp) for a, b, g, sp in gaps if abs(g - rb.get(a, default) - lb.get(b, default)
                                                         - (space if sp else 0)) > _slack(group, a, b)]
    return {"lb": dict(sorted(lb.items())), "rb": dict(sorted(rb.items())),
            "group": {f"{side}:{k}": g for (side, k), g in sorted(group.items())},
            "default": default, "space": space}, misfit, bad


def _slack(group, a, b) -> int:
    ga, gb = group.get(("rb", a)), group.get(("lb", b))
    return 0 if ga is not None and ga == gb else 1


def box_offsets(ends):
    """Where a tag's box starts and ends around its first and last letters, measured on the source tags whose box
    edges show: box_l[letter] = first ink column - box's first column, box_r[letter] = first column past the box -
    last ink column. Letters measured differently in two tags are reported."""
    from maplebrain.perception.tagtext import box_edges
    seen_l, seen_r = {}, {}
    for t, first, last in ends:
        frame = cv2.imread(str(crop(t["file"])))
        ln = tag_line(frame, t.get("box") or _boxes()[t["file"]])
        cols = np.nonzero(ln.mask(t.get("cap", CAP_Y)).any(0))[0]
        if t.get("x"):
            cols = cols[(cols >= t["x"][0]) & (cols < t["x"][1])]
        a, b = int(cols[0]), int(cols[-1])
        edges = box_edges(frame, ln.top, a - 6, b + 8, ln.ink)
        ls = [a - c for c, k in edges if k == "L" and 1 <= a - c <= 4]
        rs = [c - b for c, k in edges if k == "R" and 2 <= c - b <= 6]
        if len(ls) == 1:
            seen_l.setdefault(first, set()).add(ls[0])
        if len(rs) == 1:
            seen_r.setdefault(last, set()).add(rs[0])
    bad = [f"box edge beside {ch!r} measured {sorted(v)}" for ch, v in {**seen_l, **seen_r}.items() if len(v) > 1]
    return ({k: min(v) for k, v in sorted(seen_l.items())}, {k: min(v) for k, v in sorted(seen_r.items())}, bad)


def main(argv: list[str]) -> int:
    if len(argv) > 2 and argv[1] == "--show":
        show(argv[2], [int(v) for v in argv[3].split(",")] if len(argv) > 3 else None)
        return 0
    source = Path(argv[1] if len(argv) > 1 else PRIVATE / "glyphs.json")
    if not source.exists():
        print(f"no glyph source at {source}: most letters were cut from other players' tags, kept out of git "
              "(tests/fixtures/README.md says how to restore the private folder)")
        return 1
    spec = json.loads(source.read_text(encoding="utf-8"))
    lines, gaps, ends = [], [], []
    for t in spec["tags"]:
        tokens = t["runs"].split(" ")
        groups = [g for g in tokens if g != "_"]
        m = line_of(t["file"], t.get("x"), cap=t.get("cap", CAP_Y))
        lines.append((m, groups))
        if t.get("cap", CAP_Y) == CAP_Y:            # mobs' boxes have their own margins
            ends.append((t, groups[0][0], groups[-1][-1]))
        rs = _runs(m.any(0))
        if len(rs) == len(groups):
            spaced = [tokens[k - 1] == "_" for k in range(len(tokens)) if tokens[k] != "_"]
            gaps += [(a[-1], b[0], c - e, sp) for (_, e), (c, _), a, b, sp in zip(rs, rs[1:], groups, groups[1:], spaced[1:])]
    glyphs = harvest(lines)
    box_l, box_r, bad_ends = box_offsets(ends)
    spacing, misfit, bad_fit = fit_spacing(gaps, box_l, box_r)
    spacing["box_l"], spacing["box_r"] = box_l, box_r
    spacing["source"] = {}                          # each letter's first source frame (an id, not a name)
    for t in spec["tags"]:
        for g in t["runs"].split(" "):
            for ch in g.replace("_", ""):
                spacing["source"].setdefault(ch, t["file"].split("_")[0] if not t["file"].startswith("snap_")
                                             else "_".join(t["file"].split("_")[:2]))
    spacing["source"] = dict(sorted(spacing["source"].items()))
    flat = [(ch, f, max(int(f.sum()), 1)) for ch, forms in glyphs.items() for f in forms]
    bad = [f"gap {a!r}->{b!r} {g} doesn't fit the bearings" for a, b, g, sp in misfit] + bad_ends + bad_fit
    for m, groups in lines:
        got = [_explain(m[:, a:b], flat, MAX_ERR) for a, b in _runs(m.any(0))]
        if got != groups:
            bad.append(f"{' '.join(groups)}  read  {got}")
    if bad:
        print("misread, nothing written:", *bad, sep="\n  ")
        return 1
    save_glyphs(glyphs, GLYPHS)
    save_spacing(spacing, SPACING)
    print(f"{sum(len(v) for v in glyphs.values())} forms of {len(glyphs)} letters "
          f"({''.join(sorted(glyphs))}) from {len(lines)} tags -> {GLYPHS}")
    groups = sorted(set(spacing["group"].values()))
    print(f"bearings for {len(spacing['lb'])} left / {len(spacing['rb'])} right (groups {groups}, 0 = pinned by box "
          f"margins), space {spacing['space']}, {len(gaps)} gaps fit -> {SPACING}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
