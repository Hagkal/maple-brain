"""Measure hudtext.read_level / read_exp_pct on msc-trainer's Mac sessions and the Windows fixtures.

    python tools/hudtext/measure.py /path/to/msc-trainer/data/sessions

Per session: reads, abstentions and wrong reads against the truth. Level truth was read by eye per session (the
session labels have no level; the 17-02-19 session levels up 11 -> 12 at f002814000). EXP % truth: the session's
*.label.json exp_pct where there is one; every other read is checked for consistency with the HUD's EXP points: within
one level, points / pct is the level's EXP to the next level, the same on every frame (to rounding of the 2 decimals).
Also prints the score/margin distributions the gates in hudtext.py were picked from, a leave-one-digit-out run (what
an unseen digit like '7' scores) and a cross-source run (Mac-only templates on Windows frames and back).
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from frames import game_picture  # noqa: E402
from make_templates import build_level, level_samples, mac_fixtures, windows_fixtures  # noqa: E402

from maplebrain.perception import hud, hudtext  # noqa: E402

SESSION_LEVEL = {"2026-11-27_2026-11-27-14-46-03": 9, "2026-11-27_maple-road-play": 9,
                 "2026-11-28_2026-11-29-00-30-31": 18, "2026-11-27_2026-11-27-17-02-19": 11}
LEVEL_UP = ("2026-11-27_2026-11-27-17-02-19", "f002814000", 12)


def truth_level(sess, frame):
    if sess == LEVEL_UP[0] and frame >= LEVEL_UP[1]:
        return LEVEL_UP[2]
    return SESSION_LEVEL[sess]


def one(p: str):
    f = game_picture(cv2.imread(p))
    lab = Path(p).with_suffix(".label.json")
    pct_label = json.loads(lab.read_text()).get("exp_pct") if lab.exists() else None
    return Path(p).stem, hudtext.read_level(f), hudtext.read_exp_pct(f), hud.exp_points(f), pct_label


def stats(xs):
    xs = np.array(xs)
    if not len(xs):
        return "-"
    return f"n={len(xs)} min={xs.min():.3f} p1={np.percentile(xs, 1):.3f} p50={np.median(xs):.3f}"


def main(argv):
    sessions = Path(argv[1])
    rows, ok_lv, ok_pct = [], [], []
    for sess in sorted(SESSION_LEVEL):
        paths = sorted(str(p) for p in (sessions / sess / "frames").glob("*.png"))
        with Pool(8) as pool:
            res = pool.map(one, paths, chunksize=8)
        c = defaultdict(int)
        need = defaultdict(list)                    # level -> (frame, points / pct) for the consistency check
        for frame, lv, pct, pts, plab in res:
            tl = truth_level(sess, frame)
            c["frames"] += 1
            if lv.value is None:
                c["lv_abstain"] += 1
            elif lv.value == tl:
                c["lv_ok"] += 1
                ok_lv.append((lv.score, lv.margin))
            else:
                c["lv_wrong"] += 1
                print("  LEVEL WRONG", sess, frame, lv)
            if pct.value is None:
                c["pct_abstain"] += 1
                continue
            c["pct_read"] += 1
            ok_pct.append((pct.score, pct.margin))
            if plab is not None:
                c["pct_labeled"] += 1
                if abs(pct.value - plab) > 1e-6:
                    c["pct_wrong_label"] += 1
                    print("  PCT WRONG vs label", sess, frame, pct, plab)
            if pts is not None and pct.value > 0:
                need[tl].append((frame, pts, pct.value))
        for lvl, xs in need.items():                # one EXP-to-next per level: points / pct agree to rounding
            est = np.median([p / (v / 100) for _, p, v in xs if v >= 1])
            for frame, p, v in xs:
                if abs(p / est * 100 - v) > 0.0051 + 0.01:      # 2 decimals: half a step + the estimate's slack
                    c["pct_inconsistent"] += 1
                    print(f"  PCT vs points {sess} {frame}: {v} % but {p} pts / {est:.0f} = {p / est * 100:.2f} %")
            c[f"lv{lvl}_needs~"] = int(round(est))
        rows.append((sess, dict(c)))
        print(sess, dict(c), flush=True)

    print("\ncorrect level reads: score", stats([s for s, _ in ok_lv]), "| margin", stats([m for _, m in ok_lv]))
    print("pct reads:           score", stats([s for s, _ in ok_pct]), "| margin", stats([m for _, m in ok_pct]))

    mac = [(n, f, lab["level"], lab["lossless"]) for n, f, lab in mac_fixtures() if "perturbed" not in lab]
    win = windows_fixtures()
    samples = level_samples(mac) + level_samples(win)
    tpl = build_level(samples)
    sep = hudtext._separation(tpl)
    right, runner, lead = defaultdict(list), defaultdict(list), defaultdict(list)
    for _, d, cell, _ in samples:
        sc = hudtext._level_scores(cell, tpl)
        right[d].append(sc[d])
        runner[d].append(max(v for k, v in sc.items() if k != d))
        lead[d].append(hudtext._rank(sc, sep)[2] if max(sc, key=sc.get) == d else -1.0)
    print("\nper digit (all sources): right score / best other score / lead (share of the template gap)")
    for d in sorted(right):
        print(f"  {d}: right {stats(right[d])}   other max={max(runner[d]):.3f}   lead {stats(lead[d])}")
    print("leave one digit out (that digit's best score among the others = an unseen digit):")
    for d in sorted(right):
        t = build_level([s for s in samples if s[1] != d])
        best = [max(hudtext._level_scores(c, t).values()) for _, dd, c, _ in samples if dd == d]
        print(f"  {d}: max {max(best):.3f}  p50 {np.median(best):.3f}")
    print("cross-source (templates from one source, read on the other):")
    for name, src, dst in (("mac->win", level_samples(mac), level_samples(win)),
                           ("win->mac", level_samples(win), level_samples(mac))):
        t = build_level(src)
        tsep = hudtext._separation(t)
        sc = [(d, hudtext._level_scores(c, t)) for _, d, c, _ in dst if not np.isnan(t[d]).any()]
        right = [s[d] for d, s in sc]
        marg = [hudtext._rank(s, tsep)[2] for d, s in sc]
        wrong = sum(max(s, key=s.get) != d for d, s in sc)
        print(f"  {name}: {len(sc)} boxes, right {stats(right)}, margin {stats(marg)}, argmax wrong {wrong}")
    print("\n| session | frames | level read / abstain / wrong | % read / abstain | % vs label (n / wrong) | % vs points inconsistent |")
    print("|---|---|---|---|---|---|")
    wl = [(hudtext.read_level(f).value, lv) for _, f, lv in win]
    rows.append(("Windows fixtures (tests/fixtures, level only)",
                 {"frames": len(wl), "lv_ok": sum(v == lv for v, lv in wl), "lv_abstain": sum(v is None for v, _ in wl),
                  "lv_wrong": sum(v is not None and v != lv for v, lv in wl)}))
    for sess, c in rows:
        print(f"| {sess} | {c['frames']} | {c.get('lv_ok', 0)} / {c.get('lv_abstain', 0)} / {c.get('lv_wrong', 0)} | "
              f"{c.get('pct_read', 0)} / {c.get('pct_abstain', 0)} | {c.get('pct_labeled', 0)} / "
              f"{c.get('pct_wrong_label', 0)} | {c.get('pct_inconsistent', 0)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
