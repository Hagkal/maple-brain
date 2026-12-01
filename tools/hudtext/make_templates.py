"""Build the HUD-text templates that maplebrain/perception/hudtext.py matches.

    python tools/hudtext/make_templates.py

assets/level_digits.npy  (10, 9, 9) float32: the white digit in an orange level box, blue channel, the box's
                         rows 746-754 x its columns +1..+9. Each is the mean of the lossless boxes showing that digit
                         (exact pixels) or, for a digit no lossless frame shows, of every labelled box showing it,
                         aligned to the first by the best 1 px shift. A digit no frame shows is drawn (DRAWN: the
                         7, fitted to an online screenshot); with neither it is NaN and read_level abstains on it.
    Sources (levels read by eye, see the json files):
      tests/fixtures/hudtext/labels.json      Mac sessions (msc-trainer): 18 (lossless), 11 and 12 (across a
                                              level-up), 9 -> digits 1, 2, 8, 9; live mirror 19 (lossless, 2026-11-30)
      tests/fixtures/hudtext/windows_levels.json  the Windows fixtures already in tests/fixtures: 30, 16, 12, 11, 10,
                                              9, 6, 5, 4, 3, 2 -> digits 0-6, 9 (rescaled, mostly JPEG)
assets/exp_pct_glyphs.npz  'digits' (10x7x6), 'dot' (7x4) and 'pct' (7x7): the EXP percentage's glyphs, in hud.py's
                         6x7 EXP font, grey, the mean over the lossless Mac fixtures (2026-11-28 session, exact pixels;
                         % values read by eye). Own digits rather than hud.py's exp_digits.npy: those were cut from
                         blurred frames, and in that font 6/8/9 differ by 1-2 pixels (their 6 and 8 correlate 0.88,
                         leaving a right '6' a 0.04 lead on lossless frames).

Every labelled fixture is then read back with the new templates; any misread or abstention on a fixture that should
read stops the build and nothing is written.
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from maplebrain.perception import hudtext  # noqa: E402
from maplebrain.perception.hud import NUM_Y, EXP_ROWS  # noqa: E402
from maplebrain.perception.hudtext import green_cols  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
HUDTEXT = FIX / "hudtext"
CROP_Y, CROP_X = 736, 300            # where the hudtext fixtures sit in the frame (tools/hudtext/cut_fixtures.py)


def fixture_frame(name: str) -> np.ndarray:
    """A hudtext fixture crop put back at its place in a black 1366x768 frame."""
    crop = cv2.imread(str(HUDTEXT / name))
    f = np.zeros((768, 1366, 3), np.uint8)
    f[CROP_Y:CROP_Y + crop.shape[0], CROP_X:CROP_X + crop.shape[1]] = crop
    return f


def mac_fixtures() -> list[tuple[str, np.ndarray, dict]]:
    labels = json.loads((HUDTEXT / "labels.json").read_text())
    return [(name, fixture_frame(name), lab) for name, lab in labels.items()]


def windows_fixtures() -> list[tuple[str, np.ndarray, int]]:
    spec = json.loads((HUDTEXT / "windows_levels.json").read_text())
    out = []
    for pat, level in spec.items():
        if pat.startswith("_"):
            continue
        for p in sorted(glob.glob(str(FIX / pat))):
            im = cv2.imread(p)
            if im is not None and im.shape[:2] == (768, 1366):
                out.append((str(Path(p).resolve().relative_to(ROOT)), im, level))
    return out


def level_samples(items, lossless: bool = False) -> list[tuple[str, int, np.ndarray, bool]]:
    """(source, digit, 11x11 cell, lossless) for every box of every (name, frame, level[, lossless]) whose boxes fit
    the level's digits."""
    out = []
    for name, frame, level, *rest in items:
        exact = bool(rest[0]) if rest else lossless
        if level is None:
            continue
        xs, why = hudtext.level_boxes(frame)
        if len(xs) != len(str(level)):
            print(f"  not a source: {name} (level {level}, {why})")      # e.g. the HUD dimmed by a map change
            continue
        out += [(name, int(d), hudtext.level_cell(frame, x), exact) for d, x in zip(str(level), xs)]
    return out


# Digits no recorded frame shows, drawn on the box's 9x9 grid (rows 746-754, columns +1..+9; '#' = white glyph).
# Used only while no labelled box shows the digit; a frame that does replaces it.
#   '7' (2026-12-01): fitted to an online screenshot of a level-77 HUD (1280x720, compressed; the level boxes land on
#   our 329/341 when scaled to 1366x768). Every 2-px-stroke '7' the font allows (712) was painted into the live
#   lossless Lv 19 frame, scaled to 1280x720, compressed and scaled back; this one reproduces both blurred 7s best
#   in 4 of 6 scaling/quality settings (corr 0.93, runner-ups 0.92 differ by 1-2 px). If the true glyph is one of
#   those runner-ups it still reads 7 (score 0.93-0.97); a whole stroke row off abstains (0.86). No real box of
#   another digit scores above 0.52 against it. tests/fixtures/hudtext/online_lv77_rescaled.png is the crop.
DRAWN = {
    7: ["         ",
        " ####### ",
        "      ## ",
        "     ##  ",
        "    ##   ",
        "    ##   ",
        "   ##    ",
        "   ##    ",
        "         "],
}
DRAWN_ON, DRAWN_OFF = 255.0, 16.0          # a lossless box: white glyph, blue channel of the orange (BGR 16,136,255)


def drawn(rows: list[str]) -> np.ndarray:
    return np.array([[DRAWN_ON if ch == "#" else DRAWN_OFF for ch in r] for r in rows], np.float32)


def build_level(samples) -> np.ndarray:
    tpl = np.full((10, 9, 9), np.nan, np.float32)
    for d in range(10):
        cells = [c for _, dd, c, _ in samples if dd == d and c.std() >= 1]
        exact = [c for _, dd, c, lossless in samples if dd == d and lossless and c.std() >= 1]
        cells = exact or cells          # lossless boxes are the glyph's exact pixels; averaging in rescaled JPEG ones
                                        # blurs it, and a sharp live '9' then leads the 8 by only 0.45 (2026-11-30)
        if not cells:
            if d in DRAWN:
                tpl[d] = drawn(DRAWN[d])
            continue
        ref = cells[0][1:10, 1:10]
        acc = []
        for c in cells:
            r = cv2.matchTemplate(c, ref, cv2.TM_CCOEFF_NORMED)
            dy, dx = np.unravel_index(int(np.argmax(r)), r.shape)
            acc.append(c[dy:dy + 9, dx:dx + 9])
        tpl[d] = np.mean(acc, axis=0)
    return tpl


def build_pct_glyphs(mac) -> dict:
    dots, signs, digits = [], [], {d: [] for d in range(10)}
    for name, frame, lab in mac:
        if not lab["lossless"] or lab["exp_pct"] is None:
            continue
        x0, x1 = hudtext.PCT_X
        cols = np.nonzero(green_cols(frame, x0, x1))[0]
        if len(cols) == 0:                          # dimmed by a map change: the brackets aren't green enough
            continue
        left = x0 + int(cols[0])
        text = f"{lab['exp_pct']:.2f}".replace(".", "")
        n = len(text) - 2
        g = cv2.cvtColor(frame[NUM_Y:NUM_Y + EXP_ROWS], cv2.COLOR_BGR2GRAY).astype(np.float32)
        ds = iter(text)
        for kind, off, w in hudtext._pct_layout(n):
            if kind == "d":
                digits[int(next(ds))].append(g[:, left + off:left + off + w])
            elif kind == ".":
                dots.append(g[:, left + off:left + off + w])
            elif kind == "%":
                signs.append(g[:, left + off:left + off + w])
    missing = [d for d, v in digits.items() if not v]
    if missing:
        raise SystemExit(f"no lossless fixture shows the % digit(s) {missing}")
    return {"dot": np.mean(dots, axis=0).astype(np.float32), "pct": np.mean(signs, axis=0).astype(np.float32),
            "digits": np.stack([np.mean(digits[d], axis=0) for d in range(10)]).astype(np.float32)}


def main() -> int:
    mac, win = mac_fixtures(), windows_fixtures()
    src = [m for m in mac if "perturbed" not in m[2]]          # the perturbed copies are only read back
    samples = level_samples([(n, f, lab["level"], lab["lossless"]) for n, f, lab in src]) + level_samples(win)
    tpl = build_level(samples)
    glyphs = build_pct_glyphs(src)
    # read every fixture back with the new templates before writing anything
    hudtext._tpl.clear()
    hudtext._tpl.update(level=tpl, **glyphs)
    bad = []
    for name, frame, lab in mac:
        lv, pct = hudtext.read_level(frame), hudtext.read_exp_pct(frame)
        if lv.value != lab["level"] and not (lab["level"] is not None and lv.value is None):
            bad.append(f"{name}: level {lv.value} != {lab['level']} ({lv.why})")
        if pct.value != lab["exp_pct"] and not (lab["exp_pct"] is not None and pct.value is None):
            bad.append(f"{name}: exp % {pct.value} != {lab['exp_pct']} ({pct.why})")
    for name, frame, level in win:
        lv = hudtext.read_level(frame)
        if lv.value is not None and lv.value != level:
            bad.append(f"{name}: level {lv.value} != {level} ({lv.why})")
    hudtext._tpl.clear()
    if bad:
        print("misread, nothing written:", *bad, sep="\n  ")
        return 1
    np.save(ROOT / "assets" / "level_digits.npy", tpl)
    np.savez(ROOT / "assets" / "exp_pct_glyphs.npz", **glyphs)
    seen = [d for d in range(10) if not np.isnan(tpl[d]).any()]
    print(f"level digits {seen} from {len(samples)} boxes; '.' and '%' -> assets/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
