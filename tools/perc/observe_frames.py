"""Run the Perceiver over a recorded session's frames, offline (no capture, no input), and check review #6's
rules on every Observation: no made-up defaults, ages grow while a reader misses, a covered HUD reads None.

    python tools/perc/observe_frames.py <session dir> [--limit N] [--jsonl out.jsonl]

A session dir holds session.json + frames/*.png (msc-trainer's layout: Mac Retina 2x captures with a title bar;
`game_picture` turns each into the native 1366x768 picture, copied from msc_trainer.eval.frames). Frames are fed at
their t_ms. Labelled frames (frames/<id>.label.json with hp / hp_max) are compared with the HUD reading."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from maplebrain.config import Config  # noqa: E402
from maplebrain.perception.perceiver import Perceiver  # noqa: E402

GAME_W, GAME_H = 1366, 768
EXACT_SHARE = 0.99
TAG = Path(__file__).resolve().parents[2] / "assets" / "self_tag_gray.npy"


def is_pixel_copy(picture, k) -> bool:
    first = picture[0::k, 0::k]
    same = np.ones(first.shape[:2], bool)
    for dy in range(k):
        for dx in range(k):
            if dy or dx:
                same &= (picture[dy::k, dx::k] == first).all(axis=-1)
    return float(same.mean()) >= EXACT_SHARE


def game_picture(image):
    """msc_trainer.eval.frames.game_picture: crop the title bar, scale to native 1366x768."""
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


AGED = {"hp": ("hp_now", "hp_age_s"), "mp": ("mp_now", "mp_age_s"), "exp_points": ("exp_points", "exp_points_age_s"),
        "hp_potions": ("hp_potions", "hp_potions_age_s"), "mp_potions": ("mp_potions", "mp_potions_age_s")}
SHARES = ("hp", "hp_raw", "mp")
LISTS = ("bar_mobs", "known_mobs", "sprite_mobs", "drops", "mobs")


def check(obs, prev) -> list[str]:
    """Rule violations in one Observation (prev: the one before it, or None)."""
    bad = []
    for f in SHARES:                             # a share is there only with the exact numbers it came from
        v, now = getattr(obs, f), getattr(obs, f"{f[:2]}_now")
        if (v is None) != (now is None):
            bad.append(f"{f}={v} but {f[:2]}_now={now}")
    for f, (val, age) in AGED.items():
        v, a = getattr(obs, val), getattr(obs, age)
        if v is None and f not in obs.blind:
            bad.append(f"{f} None without a blind reason")
        if v is not None and f in obs.blind:
            bad.append(f"{f}={v} but blind: {obs.blind[f]}")
        if v is not None and a is None:
            bad.append(f"{f}={v} with no age")
        if prev is not None and v is None and a and getattr(prev, age) is not None:    # (a == 0.0: read now, a
            # value not given yet - the EXP median waits for 3 reads, a new max for its 2nd read)
            want = round(getattr(prev, age) + (obs.t - prev.t), 3)
            if abs(a - want) > 0.002:
                bad.append(f"{age} {a} while missing, expected {want} (grows with t)")
    for f in LISTS:
        if getattr(obs, f) is None and f not in obs.blind:
            bad.append(f"{f} None without a blind reason")
    if obs.me is None and "me" not in obs.blind:
        bad.append("me None without a blind reason")
    return bad


def run(session: Path, limit=None, out=None, perceiver=None):
    meta = json.loads((session / "session.json").read_text())
    frames = meta["frames"][:limit] if limit else meta["frames"]
    p = perceiver or Perceiver(Config(), np.load(TAG), log_caps=False)
    rows, prev, n_bad = [], None, 0
    for fr in frames:
        img = cv2.imread(str(session / fr["file"]))
        if img is None:
            continue
        obs = p.observe(game_picture(img), fr["t_ms"] / 1000.0)
        bad = check(obs, prev)
        lab_path = session / "frames" / f"{fr['frame_id']}.label.json"
        lab = json.loads(lab_path.read_text()) if lab_path.exists() else None
        if lab is not None and lab.get("hp") is not None and obs.hp_now is not None:
            if (obs.hp_now, obs.hp_max) != (lab["hp"], lab["hp_max"]):
                bad.append(f"hp {obs.hp_now}/{obs.hp_max} vs label {lab['hp']}/{lab['hp_max']}")
        n_bad += bool(bad)
        rows.append({"frame": fr["frame_id"], "t": obs.t, "hp": [obs.hp_now, obs.hp_max], "hp_age_s": obs.hp_age_s,
                     "mp": [obs.mp_now, obs.mp_max], "exp": obs.exp_points, "exp_age_s": obs.exp_points_age_s,
                     "me": obs.me, "blind": obs.blind, "bad": bad,
                     "label_hp": None if lab is None else [lab.get("hp"), lab.get("hp_max")]})
        prev = obs
    if out:
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows, n_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jsonl")
    a = ap.parse_args()
    rows, n_bad = run(a.session, a.limit, a.jsonl)
    n = len(rows)
    hp_read = sum(r["hp"][0] is not None for r in rows)
    me = sum(r["me"] is not None for r in rows)
    lab = [r for r in rows if r["label_hp"] and r["label_hp"][0] is not None]
    lab_ok = sum(r["hp"] == r["label_hp"] for r in lab)
    lab_none = sum(r["hp"][0] is None for r in lab)
    print(f"{a.session.name}: {n} frames, hp read {hp_read}, self tag {me}, rule breaks in {n_bad} frames; "
          f"labelled hp {len(lab)}: {lab_ok} equal, {lab_none} None (abstained), "
          f"{len(lab) - lab_ok - lab_none} wrong")
    for r in rows:
        if r["bad"]:
            print(" ", r["frame"], r["bad"])
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
