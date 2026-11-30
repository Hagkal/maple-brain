"""Cut the HUD-text fixtures (tests/fixtures/hudtext/) from msc-trainer's Mac sessions (read only).

    python tools/hudtext/cut_fixtures.py /path/to/msc-trainer/data/sessions

Each fixture is the native 1366x768 HUD row y 736-759, x 300-879 (level boxes and the EXP text), as PNG. labels.json
gets the level a person read on the crop (the session labels have no level) and exp_pct: the session's label where
there is one, else read by eye on the crop. Then the perturbed copies the readers must read right or abstain on.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import game_picture  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "hudtext"
CROP = (736, 760, 300, 880)            # y0, y1, x0, x1 in the native picture

LOSSLESS = "2026-11-28_2026-11-29-00-30-31"
# (session, frame, level read by eye, exp_pct by eye or None = take the session's label; "abstain" = HUD hidden/dark)
PICKS = [
    (LOSSLESS, "f000000000", 18, 70.87), (LOSSLESS, "f000100009", 18, 71.70), (LOSSLESS, "f000160004", 18, 74.15),
    (LOSSLESS, "f000240009", 18, 78.65), (LOSSLESS, "f000400005", 18, 86.37), (LOSSLESS, "f000480008", 18, 90.17),
    (LOSSLESS, "f000126005", 18, 72.73), (LOSSLESS, "f000234010", 18, 78.24), (LOSSLESS, "f000414006", 18, 87.02),
    (LOSSLESS, "f000064010", 18, 70.87),                      # the map-change fade: HUD dimmed, still 18 / 70.87 %
    (LOSSLESS, "f000318005", 18, 82.55),                      # deeper in the fade
    (LOSSLESS, "f000288004", "abstain", "abstain"),           # black between maps
    ("2026-11-27_2026-11-27-17-02-19", "f000000000", 11, None),
    ("2026-11-27_2026-11-27-17-02-19", "f002010000", 11, None),
    ("2026-11-27_2026-11-27-17-02-19", "f002400000", 11, None),
    ("2026-11-27_2026-11-27-17-02-19", "f002640000", 11, None),
    ("2026-11-27_2026-11-27-17-02-19", "f002812000", 11, None),   # the last frame before the level-up (99.36 %)
    ("2026-11-27_2026-11-27-17-02-19", "f002814000", 12, None),   # the first after it (0.34 %)
    ("2026-11-27_2026-11-27-17-02-19", "f002840000", 12, None),
    ("2026-11-27_2026-11-27-17-02-19", "f002918000", 12, None),
    ("2026-11-27_2026-11-27-14-46-03", "f000000000", 9, 29.15),
    ("2026-11-27_2026-11-27-14-46-03", "f001198000", 9, 43.00),
    ("2026-11-27_2026-11-27-14-46-03", "f002998000", 9, 43.00),
    ("2026-11-27_maple-road-play", "f000000000", 9, None),
    ("2026-11-27_maple-road-play", "f000220000", 9, None),
    ("2026-11-27_maple-road-play", "f000420000", 9, None),
]


PERTURB_BASES = ["003031_f000000000.png", "170219_f002814000.png", "144603_f000000000.png"]
LV_GLYPH_AT = (345 - 300, 750 - 736)    # crop coords on a level glyph: the 2nd of 2 boxes, the right of 1 box
PCT_AT = (800 - 300, 743 - 736)          # crop coords inside the % text


def perturb(name: str) -> dict:
    """The perturbed copies of one fixture: {file: kind}. Readers must give the truth or None on each."""
    im = cv2.imread(str(OUT / name))
    stem, out = name[:-4], {}
    pdir = OUT / "perturbed"
    pdir.mkdir(exist_ok=True)

    def put(kind, img, ext=".png", params=()):
        fn = f"{stem}_{kind}{ext}"
        cv2.imwrite(str(pdir / fn), img, list(params))
        out[f"perturbed/{fn}"] = kind

    for kind, (x, y) in (("blob_level", LV_GLYPH_AT), ("blob_pct", PCT_AT)):
        b = im.copy()                    # a grey blob on one glyph (a cursor, a damage number)
        cv2.circle(b, (x, y), 2, (90, 90, 90), -1)
        put(kind, b)
    put("jpeg60", im, ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 60))
    small = cv2.resize(im, None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)
    r = np.zeros_like(im)
    r[:small.shape[0], :small.shape[1]] = small
    put("scale090", r)
    put("shift1", np.concatenate([im[:, :1], im[:, :-1]], axis=1))     # 1 px right, the edge column repeated
    return out


def main(argv):
    sessions = Path(argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {}
    y0, y1, x0, x1 = CROP
    for sess, frame, level, pct in PICKS:
        p = sessions / sess / "frames" / f"{frame}.png"
        if not p.exists():
            print("missing", p)
            continue
        crop = game_picture(cv2.imread(str(p)))[y0:y1, x0:x1]
        name = f"{sess[-8:].replace('-', '')}_{frame}.png"
        cv2.imwrite(str(OUT / name), crop)
        lab = p.with_suffix(".label.json")
        if pct is None:
            pct = json.loads(lab.read_text())["exp_pct"] if lab.exists() else None
            src = "session label"
        else:
            src = "by eye"
        labels[name] = {"session": sess, "frame": frame, "lossless": sess == LOSSLESS,
                        "level": None if level == "abstain" else level,
                        "exp_pct": None if pct == "abstain" else pct, "exp_pct_from": src, "level_from": "by eye"}
    for base in PERTURB_BASES:
        for fn, kind in perturb(base).items():
            labels[fn] = dict(labels[base], perturbed=kind, of=base)
    (OUT / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    print(len(labels), "fixtures ->", OUT)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
