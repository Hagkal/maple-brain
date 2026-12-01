"""Measure the name-tag reader (maplebrain/perception/tagtext.py) on the labelled tags.

    python tools/tag_eval.py [-v]

tests/fixtures/tagtext/labels.json lists tag crops read by eye (only our name, our pet's, NPCs and mobs), and
tests/fixtures/private/tagtext/labels.json, when present, the crops showing other players' names (kept out of git):
`whole` names a reader should give, `maybe` names it may give or abstain on. Counts every name given as right (in `whole`), maybe (in `maybe`) or WRONG (anything else),
and every `whole` name not given as abstained, with the reasons. -v lists each abstention.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maplebrain.perception.tagtext import TagReader, canon  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "tagtext"
PRIVATE = ROOT / "tests" / "fixtures" / "private" / "tagtext"


def folders(private: bool = True) -> list[Path]:
    """The labelled folders present: the public one, and the private one when it's there and asked for."""
    return [d for d in (FIX, PRIVATE if private else None) if d is not None and (d / "labels.json").exists()]


def evaluate(reader: TagReader | None = None, verbose: bool = False, dirs: list[Path] | None = None) -> dict:
    reader = reader or TagReader()
    out, why, wrong, ms = Counter(), Counter(), [], []
    tags = []
    for d in dirs if dirs is not None else folders():
        tags += [(d, t) for t in json.loads((d / "labels.json").read_text(encoding="utf-8"))["tags"]]
    for d, t in tags:
        frame = cv2.imread(str(d / t["file"]))
        t0 = time.perf_counter()
        reads = reader.read(frame, t["box"])
        ms.append(1000 * (time.perf_counter() - t0))
        whole, maybe = {canon(w) for w in t["whole"]}, {canon(w) for w in t["maybe"]}
        got = [r.text for r in reads if r.text]
        for g in got:
            key = "right" if canon(g) in whole else "maybe" if canon(g) in maybe else "wrong"
            out[key] += 1
            if key == "wrong":
                wrong.append((t["file"], g, t["whole"]))
        for w in sorted(whole - {canon(g) for g in got}):
            out["abstained"] += 1
            near = [r for r in reads if r.letters and set(r.letters.replace(" ", "")) & set(w)]
            reason = (near[0].why if near else "nothing read") or "?"
            why[reason.split(" (")[0]] += 1
            if verbose:
                print(f"abstained {t['file']}: {w!r} <- {[(r.letters, r.why) for r in reads]}")
    out["names"] = sum(len(t["whole"]) for _, t in tags)
    out["crops"] = len(tags)
    return {"counts": dict(out), "abstained_why": dict(why.most_common()), "wrong": wrong,
            "ms_per_box": sum(ms) / len(ms)}


def main(argv: list[str]) -> int:
    bad = 0
    sets = [("public", [FIX])] + ([("private", [PRIVATE])] if PRIVATE in folders() else []) + \
        ([("all", folders())] if len(folders()) > 1 else [])
    for label, dirs in sets:
        print(f"[{label}] ", end="")
        bad += report(evaluate(verbose="-v" in argv, dirs=dirs))
    if len(folders()) == 1:
        print("(private crops absent: tests/fixtures/README.md says how to restore them)")
    return 1 if bad else 0


def report(r: dict) -> int:
    c = r["counts"]
    print(f"{c['crops']} crops, {c['names']} whole names: {c.get('right', 0)} read right, {c.get('abstained', 0)} "
          f"abstained, {c.get('wrong', 0)} wrong; {c.get('maybe', 0)} 'maybe' names read; "
          f"{r['ms_per_box']:.1f} ms a box")
    for k, v in r["abstained_why"].items():
        print(f"  {v:3d} abstained: {k}")
    for w in r["wrong"]:
        print("  WRONG", *w)
    return len(r["wrong"])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
