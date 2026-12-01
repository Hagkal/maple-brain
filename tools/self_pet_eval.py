"""Measure finding our tag and our pet's (selfpos.find_self_and_pet) against the template alone (find_self).

    python tools/self_pet_eval.py --name Kagai --pet "Brown Puppy" [--pet-template <npy>] <lossless frames or dirs>

Per frame: our tag by the template alone (today's find_self, near-less), and by find_self_and_pet (our letters,
then the template); the pet's tag by name (and by a pet template, if given, as msc-trainer's live bridge does).
Frames where the two tags overlap are counted apart, with which one is on top, and find_tags boxes holding both
tags (merged) with what split_tags makes of them. Places that disagree by more than 3 px are listed.
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from maplebrain.perception import hud, selfpos, tagtext  # noqa: E402
from maplebrain.perception.tags import find_tags  # noqa: E402
from measure_body import native  # noqa: E402


def near(a, b, tol=3) -> bool:
    return a is not None and b is not None and abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--pet")
    ap.add_argument("--pet-template")
    ap.add_argument("--ui", default="mac")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    hud.set_ui_layout(a.ui)
    files = []
    for p in map(Path, a.paths):
        files += sorted(p.glob("*.png")) if p.is_dir() else [p]
    tpl = selfpos.load_self_tag(a.name)
    pet_tpl = np.load(a.pet_template) if a.pet_template else None
    reader = tagtext.TagReader()
    c, ms, odd = Counter(), Counter(), []
    me_near = pet_near = None
    for p in files:
        f = native(p)
        t0 = time.perf_counter()
        old = selfpos.find_self(f, tpl)
        t1 = time.perf_counter()
        sp = selfpos.find_self_and_pet(f, a.name, a.pet, template=tpl, reader=reader, near=me_near,
                                       pet_near=pet_near, pet_template=pet_tpl)
        me_near = (sp.me[0] + sp.me[2] / 2, sp.me[1]) if sp.me else None       # tracked frame to frame, as the
        pet_near = (sp.pet[0] + sp.pet[2] / 2, sp.pet[1]) if sp.pet else None  # bridge does
        t2 = time.perf_counter()
        ms["template"] += 1000 * (t1 - t0)
        ms["by name (+pet)"] += 1000 * (t2 - t1)
        c["frames"] += 1
        c["me: template"] += old is not None
        c["me: find_self_and_pet"] += sp.me is not None
        c[f"me how: {sp.me_how}"] += 1
        if old is not None and sp.me is not None and not near(old, sp.me):
            odd.append((p.name, "me differs", old[:2], sp.me[:2]))
        if a.pet:
            c["pet: find_self_and_pet"] += sp.pet is not None
            c[f"pet how: {sp.pet_how}"] += 1
            if pet_tpl is not None:
                ph = selfpos.find_self(f, pet_tpl, min_score=0.7, edges=False)
                c["pet: template alone"] += ph is not None
                if ph is not None and sp.pet is not None and not near(ph, sp.pet):
                    odd.append((p.name, "pet differs", ph[:2], sp.pet[:2]))
        both = sp.me is not None and sp.pet is not None and selfpos._overlap(sp.me, sp.pet)
        if both:
            c["overlap frames"] += 1
            c["overlap: me kept (template alone)"] += old is not None
            c["overlap: me kept (find_self_and_pet)"] += 1
            c[f"overlap: on top {sp.on_top}"] += 1
        if sp.me is not None and sp.pet is not None:
            for box in find_tags(f):
                hit = [k for k in ("me", "pet") if selfpos._overlap(box, getattr(sp, k))]
                if len(hit) == 2:
                    c["find_tags boxes holding both tags"] += 1
                    parts = selfpos.split_tags([box], sp.me[:4], sp.pet[:4])
                    kinds = sorted(k for _, k in parts)
                    c[f"  split into {'+'.join(kinds)}"] += 1
    n = c["frames"]
    for k, v in c.items():
        print(f"{v:5d}  {k}")
    for k, v in ms.items():
        print(f"{v / n:7.1f} ms a frame: {k}")
    for o in odd:
        print("  ", *o)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
