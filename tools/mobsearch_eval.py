"""Whole-screen monster search on the labelled frames (tests/fixtures/mobsearch): time per pass, recall, false boxes.

    PYTHONPATH=. python tools/mobsearch_eval.py [--mode find_all|find] [--candidates N] [--warm N] [--repeat N]

`find` is the old way the live mirror called it: `find(frame, 692, above=692)`. `--warm N` runs N passes on the frame
before the timed ones (camouflage state settles: it is built over passes / seconds). A hit matches a label when its
centre lies in the label's box (+8 px) and the other way round; one hit per label, best score first.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from maplebrain.perception.sprites import SpriteDetector  # noqa: E402

FX = ROOT / "tests" / "fixtures" / "mobsearch"
MCW = ROOT / "assets" / "mcw"
PLAY_H = 700


def _in(p, b, pad=8):
    return b[0] - pad <= p[0] <= b[0] + b[2] + pad and b[1] - pad <= p[1] <= b[1] + b[3] + pad


def match(hits, labels):
    """(matched [(label, hit)], unmatched labels, false hits)"""
    left = list(labels)
    pairs, false = [], []
    for h in sorted(hits, key=lambda h: -h[2]):
        b = h[0]
        c = (b[0] + b[2] / 2, b[1] + b[3] / 2)
        best = None
        for lab in left:
            lb = lab["box"]
            lc = (lb[0] + lb[2] / 2, lb[1] + lb[3] / 2)
            if _in(c, lb) and _in(lc, b):
                d = (c[0] - lc[0]) ** 2 + (c[1] - lc[1]) ** 2
                if best is None or d < best[0]:
                    best = (d, lab)
        if best is None:
            false.append(h)
        else:
            left.remove(best[1])
            pairs.append((best[1], h))
    return pairs, left, false


def load():
    meta = json.loads((FX / "labels.json").read_text())
    return [(n, f, cv2.imread(str(FX / f"{n}.webp"))) for n, f in meta["frames"].items()]


def run(mode="find_all", candidates=None, warm=0, repeat=3, min_score=0.65, verbose=True, **kw):
    dets, rows = {}, []
    tot = dict(full=0, full_hit=0, part=0, part_hit=0, false=0, kind=0)
    for name, info, frame in load():
        mid = info["map"]
        if mid not in dets:
            ck = {} if candidates is None else {"max_candidates": candidates}
            dets[mid] = SpriteDetector.for_map(mid, MCW, min_score=min_score, **ck, **kw)
        det = dets[mid]
        if mode == "find":
            call = lambda: det.find(frame, PLAY_H - 8, above=PLAY_H - 8)  # noqa: E731
        else:
            call = lambda: det.find_all(frame, area=(0, 0, frame.shape[1], PLAY_H))  # noqa: E731
        for _ in range(warm):
            call()
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            hits = call()
            ts.append((time.perf_counter() - t0) * 1000)
        t = sorted(ts)[len(ts) // 2]
        pairs, miss, false = match(hits, info["mobs"])
        full = [m for m in info["mobs"] if not m["partial"]]
        part = [m for m in info["mobs"] if m["partial"]]
        fh = sum(1 for lab, _ in pairs if not lab["partial"])
        ph = sum(1 for lab, _ in pairs if lab["partial"])
        kind = sum(1 for lab, h in pairs if lab["mob"] != h[1])
        tot["full"] += len(full); tot["full_hit"] += fh; tot["part"] += len(part); tot["part_hit"] += ph
        tot["false"] += len(false); tot["kind"] += kind
        rows.append((name, t))
        if verbose:
            print(f"{name:16s} {t:7.1f} ms  full {fh}/{len(full)}  partial {ph}/{len(part)}  false {len(false)}"
                  f"{'  kind ' + str(kind) if kind else ''}"
                  + ("".join(f"\n      miss {m['mob']} {m['box']}{' (partial)' if m['partial'] else ''}"
                             for m in miss) if verbose > 1 else "")
                  + ("".join(f"\n      FALSE {h[1]} {list(h[0])} {h[2]:.3f}" for h in false) if verbose > 1 else ""))
    ms = sorted(t for _, t in rows)
    tot["ms_p50"], tot["ms_max"] = round(ms[len(ms) // 2], 1), round(ms[-1], 1)
    tot["ms_mean"] = round(sum(ms) / len(ms), 1)
    if verbose:
        print(f"TOTAL full {tot['full_hit']}/{tot['full']}  partial {tot['part_hit']}/{tot['part']}"
              f"  false {tot['false']}  wrong kind {tot['kind']}  ms p50 {tot['ms_p50']} mean {tot['ms_mean']} max {tot['ms_max']}")
    return tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="find_all", choices=["find_all", "find"])
    ap.add_argument("--candidates", type=int)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("-v", action="count", default=1)
    a = ap.parse_args()
    run(a.mode, a.candidates, a.warm, a.repeat, verbose=a.v)
