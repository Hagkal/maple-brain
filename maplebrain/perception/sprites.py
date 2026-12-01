"""Finding mobs by their game sprites (assets/mcw, see assets/README.md) - including ones nobody has hit yet.

`find` (the bot's band over our feet) works in two stages, so it fits the ~20 fps loop:
1. colour: each mob's sprite has a few saturated "signature" hues (a snail's shell: teal / blue / red); pixels of
   those hues in the ground band are grouped into blobs (cheap, whole band);
2. shape: around each blob, the mob's sprite frames (both facing directions) are matched with their alpha mask
   (only in that small window, at full resolution).
`find_all` (the whole screen, ~5-10 passes/s on CPU) matches every pose everywhere instead: `MaskedNCC`.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..geometry import overlaps

ANIMS = ("stand", "move", "hit1")      # what a live mob looks like (searched for everywhere)
DIE = "die1"                           # its death animation: only checked where our target was


@dataclass(frozen=True)
class Pose:
    """Which sprite frame matched: animation, frame number in play order, facing, and the frame's origin (the
    client's feet point, from mob.json 'frames') inside the drawn box - flipped with the sprite."""
    anim: str
    n: int
    facing: str             # "left" (the client draws mobs facing left) / "right" (mirrored)
    ox: int
    oy: int


@dataclass
class MobSprites:
    mob_id: int
    name: str
    frames: list            # [(bgr, mask)] both facing directions, stand first
    hues: list              # [(lo, hi)] OpenCV hue ranges (0-179) of the signature colours
    max_w: int
    max_h: int
    sig_px: int = 0         # signature-colour pixels in one sprite frame (median): expected blob size
    die: list = None        # [(bgr, mask)] death animation frames, both facing directions
    scan_idx: tuple = (0, 1)  # distinct frames, slid over the whole band when the mob is camouflaged
    shape_key: bytes = b""  # mobs drawn alike (Stump / Dark Stump: same masks) share one scan
    poses: list = None      # [Pose] parallel to `frames`
    die_poses: list = None  # [Pose] parallel to `die`


def hue_mask(hsv, hues, sat=120, val=60):
    sv = (hsv[..., 1] > sat) & (hsv[..., 2] > val)
    m = np.zeros(hsv.shape[:2], bool)
    for lo, hi in hues:
        m |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
    return (m & sv).astype(np.uint8)


def widen(hues, by: int) -> list:
    """`hues` widened by `by` on both sides (hue wraps at 180: a red range spills over 0)."""
    out = []
    for lo, hi in hues:
        lo, hi = lo - by, hi + by
        out += [(max(lo, 0), min(hi, 179))]
        if lo < 0:
            out.append((180 + lo, 179))
        if hi > 179:
            out.append((0, hi - 180))
    return out


def signature_hues(rgba_frames, min_share=0.15, sat=120, val=60) -> list:
    """Hue ranges (5-wide bins, neighbours merged) holding >= min_share of the sprite's saturated pixels."""
    h = np.zeros(36)
    for im in rgba_frames:
        hsv = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_BGR2HSV)
        px = hsv[(im[..., 3] > 200) & (hsv[..., 1] > sat) & (hsv[..., 2] > val)]
        h += np.bincount(px[:, 0] // 5, minlength=36)[:36]
    if h.sum() == 0:
        return []
    keep = [i for i in range(36) if h[i] / h.sum() >= min_share]
    keep = sorted(set(keep) | {j for i in keep for j in (i - 1, i + 1) if 0 <= j < 36 and h[j] / h.sum() >= 0.04})
    ranges, start = [], None
    for i in range(37):
        if i < 36 and i in keep:
            start = i if start is None else start
        elif start is not None:
            ranges.append((start * 5, i * 5 - 1))
            start = None
    return ranges


def load_mob(mob_dir: Path) -> MobSprites:
    info = json.loads((mob_dir / "mob.json").read_text(encoding="utf-8"))
    paths = sorted((p for p in mob_dir.glob("*.png") if p.stem.rsplit("_", 1)[0] in ANIMS),
                   key=lambda p: (ANIMS.index(p.stem.rsplit("_", 1)[0]), p.stem))      # stand first
    meta = {}                                           # file name -> its mob.json frame entry (origin)
    for anim, fs in (info.get("frames") or {}).items():
        for i, f in enumerate(fs or []):
            meta[f.get("file")] = (anim, i, f.get("origin"))
    loaded = [(p, cv2.imread(str(p), cv2.IMREAD_UNCHANGED)) for p in paths]
    loaded = [(p, im) for p, im in loaded if im is not None and im.ndim == 3 and im.shape[2] == 4]
    rgba = [im for _, im in loaded]

    def pose_pair(p, im):
        anim, n = p.stem.rsplit("_", 1)
        _, i, o = meta.get(p.name, (anim, int(n), None))
        h, w = im.shape[:2]
        ox, oy = o if o else (w // 2, h)                # no origin known: bottom centre
        return [Pose(anim, i, "left", int(ox), int(oy)), Pose(anim, i, "right", int(w - ox), int(oy))]
    poses = [q for p, im in loaded for q in pose_pair(p, im)]
    hues = signature_hues(rgba)
    sig = [int((hue_mask(cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_BGR2HSV), hues)
                & (im[..., 3] > 200)).sum()) for im in rgba]
    frames = []
    for im in rgba:
        for t in (im, np.ascontiguousarray(im[:, ::-1])):
            frames.append((np.ascontiguousarray(t[..., :3]), (t[..., 3] > 200).astype(np.uint8)))
    die, die_poses = [], []
    for p in sorted(mob_dir.glob(f"{DIE}_*.png"), key=lambda p: int(p.stem.rsplit("_", 1)[1])):
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4 or (im[..., 3] > 200).sum() < 60:
            continue                                     # (the last frames fade to almost nothing)
        for t in (im, np.ascontiguousarray(im[:, ::-1])):
            die.append((np.ascontiguousarray(t[..., :3]), (t[..., 3] > 200).astype(np.uint8)))
        die_poses += pose_pair(p, im)
    scan, seen = [], set()                              # every distinct pose (stand_0 == move_0 for a Stump)
    for j, (t, m) in enumerate(frames):
        h = t.tobytes() + m.tobytes() + bytes(str(t.shape), "ascii")
        if h not in seen:
            seen.add(h)
            scan.append(j)
    key = b"".join(frames[j][1].tobytes() + bytes(str(frames[j][1].shape), "ascii") for j in scan)
    return MobSprites(int(info["id"]), info.get("name", ""), frames, hues,
                      max(im.shape[1] for im in rgba), max(im.shape[0] for im in rgba), int(np.median(sig)), die,
                      tuple(scan), key, poses, die_poses)


def pose_similarity(small: list) -> np.ndarray:
    """S[i, j]: best masked match of pose i on pose j (drawn on mid-gray, a few px of room to slide)."""
    n = len(small)
    S = np.full((n, n), -1.0)
    for j, (tj, mj) in enumerate(small):
        h, w = tj.shape[:2]
        pad = 6
        img = np.full((h + 2 * pad, w + 2 * pad, 3), 128, np.uint8)
        img[pad:pad + h, pad:pad + w][mj > 0] = tj[mj > 0]
        for i, (ti, mi) in enumerate(small):
            if ti.shape[0] <= img.shape[0] and ti.shape[1] <= img.shape[1]:
                r = cv2.matchTemplate(img, ti, cv2.TM_CCOEFF_NORMED, mask=mi)
                r[~np.isfinite(r)] = -1
                S[i, j] = float(r.max())
    return S


def _cover(S: np.ndarray, cover: float) -> list:
    """Fewest poses (greedy) such that every pose matches one of them >= `cover`; stand poses win ties."""
    left, reps = set(range(len(S))), []
    while left:
        i = max(range(len(S)), key=lambda i: (sum(S[i, j] >= cover for j in left), -i))
        if not any(S[i, j] >= cover for j in left):
            i = min(left)        # a flat picture doesn't even match itself (score -1): take it alone, never loop
        reps.append(i)
        left -= {j for j in left if S[i, j] >= cover} | {i}
    return reps


def feet_of(box, pose: Pose) -> tuple:
    """The mob's feet (its origin in the client) in the coordinates of `box` (the matched sprite frame)."""
    return box[0] + pose.ox, box[1] + pose.oy


def _inside(p, box) -> bool:
    return box[0] <= p[0] <= box[0] + box[2] and box[1] <= p[1] <= box[1] + box[3]


_INV = cv2.DFT_INVERSE | cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE
_POOLS = {}


def _pool(n: int) -> ThreadPoolExecutor:
    """One pool of `n` worker threads per process (cv2 releases the GIL in the transforms)."""
    if n not in _POOLS:
        _POOLS[n] = ThreadPoolExecutor(max_workers=n, thread_name_prefix="sprites")
    return _POOLS[n]


class MaskedNCC:
    """cv2.matchTemplate(img, t, TM_CCOEFF_NORMED, mask=m) (colour, binary mask) for many templates on one image, the
    image's spectra computed once: per template 5 inverse DFTs instead of OpenCV's ~13 transforms each call (same
    numbers to 1e-4; 62 Field poses on 0.5x 1366x700: 265 ms -> 86 ms on 6 threads vs ~2.7 s with matchTemplate).
    Masks shared by several templates (Stump / Dark Stump) pay their 4 mask-only transforms once per image.

    score[y, x] = sum_c sum_M T'_c I_c / sqrt(|T'|^2 * (sum_M sum_c I_c^2 - sum_c (sum_M I_c)^2 / n)),
    T'_c = M (T_c - mean_M T_c): the numerator is one correlation of the channel sum (linear), the denominator the
    mask's correlation with I_c and with sum_c I_c^2."""

    def __init__(self, shape, max_th: int, max_tw: int):
        self.h, self.w = shape[:2]
        self.H, self.W = cv2.getOptimalDFTSize(self.h + max_th), cv2.getOptimalDFTSize(self.w + max_tw)
        self.spec = {}                       # template key -> its spectra (fixed for this image size)
        self.Fi = self.Fi2 = None
        self.var = {}                        # mask key -> masked variance map (this image)

    def _dft(self, a):
        p = np.zeros((self.H, self.W), np.float32)
        p[:a.shape[0], :a.shape[1]] = a
        return cv2.dft(p, nonzeroRows=a.shape[0])

    def add(self, key, t, m, mkey) -> None:
        tf, mf = t.astype(np.float32), m.astype(np.float32)
        n = float(mf.sum())
        tp = [(tf[..., c] - float(tf[..., c][m > 0].mean())) * mf for c in range(3)] if n else [tf[..., 0] * 0] * 3
        nt = float(sum((x * x).sum() for x in tp))
        self.spec[key] = ([self._dft(x) for x in tp], mkey, n, nt, t.shape[:2])
        if ("m", mkey) not in self.spec:
            self.spec[("m", mkey)] = self._dft(mf)

    def image(self, img) -> None:
        """The image all following `score` calls are on (same shape as built for)."""
        f = img.astype(np.float32)
        self.Fi = [self._dft(f[..., c]) for c in range(3)]
        self.Fi2 = self._dft((f * f).sum(2))
        self.var = {}

    def _var(self, mkey, n, oh, ow):
        v = self.var.get(mkey)
        if v is None:                        # (two threads may both compute it: same result, no lock needed)
            Fm, mul = self.spec[("m", mkey)], cv2.mulSpectrums
            v = cv2.dft(mul(self.Fi2, Fm, 0, conjB=True), flags=_INV, nonzeroRows=oh)[:oh, :ow]
            for c in range(3):
                s = cv2.dft(mul(self.Fi[c], Fm, 0, conjB=True), flags=_INV, nonzeroRows=oh)[:oh, :ow]
                v -= s * s * (1.0 / n)
            np.maximum(v, 12.0 * n, out=v)   # flat (std < 2 levels a channel): no shape to compare, score ~0
            self.var[mkey] = v
        return v

    def score(self, key) -> np.ndarray:
        Ft, mkey, n, nt, (th, tw) = self.spec[key]
        oh, ow = self.h - th + 1, self.w - tw + 1
        if oh < 1 or ow < 1 or not n or not nt:
            return np.full((max(oh, 0), max(ow, 0)), -1.0, np.float32)
        mul = cv2.mulSpectrums
        acc = mul(self.Fi[0], Ft[0], 0, conjB=True)
        acc += mul(self.Fi[1], Ft[1], 0, conjB=True)
        acc += mul(self.Fi[2], Ft[2], 0, conjB=True)
        num = cv2.dft(acc, flags=_INV, nonzeroRows=oh)[:oh, :ow]
        return num / np.sqrt(self._var(mkey, n, oh, ow) * nt)


class SpriteDetector:
    def __init__(self, mobs: list, min_score=0.7, quick_score=0.45, blob_range=(0.3, 3.0), max_candidates=8,
                 scale=0.5, good_score=0.85, camo_share=0.25, scan_scale=0.375, camo_frames=15,
                 quick_cover=0.5, quick_gray=True, camo_score=0.70, camo_clear_share=0.125, camo_clear_frames=40,
                 camo_s=None, camo_clear_s=None, all_score=None, all_camo_score=0.68, all_colour=0.5, threads=None):
        self.mobs = [m for m in mobs if m.frames and m.hues]
        self.camo_share, self.scan_scale = camo_share, scan_scale   # see camouflaged() / _scan()
        self.scan_cache, self.camo_ids, self.camo_frames = {}, set(), camo_frames
        # the camouflage flag (camouflaged()): set after `camo_frames` frames IN A ROW with the mob's colour over
        # `camo_share` of the band, cleared after `camo_clear_frames` in a row under `camo_clear_share`; in between
        # it holds. Was: votes that never decayed and a flag kept for the session (CV review 2026-11-29 #4).
        # 15 frames ~ 0.75 s and 40 ~ 2 s at the loop's ~20 fps; clear at half the set cut. Measured shares in the band
        # (session 2026-11-29-00-30-31): Slime 0.27-0.38 on the 3 Ellinia forests (set), 0.12-0.23 in Dungeon, Southern
        # Forest III (never set); Bubbling on Line 1 <= 0.015.
        self.camo_clear_share, self.camo_clear_frames = camo_clear_share, camo_clear_frames
        # ... in seconds since 2026-11-30: the streaks used to count calls, assuming ~20 a second; the live mirror
        # calls ~5 a second (a 15-call streak took 3 s there). `camo_frames` / `camo_clear_frames` still work: N calls
        # in a row at 20 a second span (N - 1) / 20 s.
        self.camo_s = (camo_frames - 1) / 20 if camo_s is None else camo_s
        self.camo_clear_s = (camo_clear_frames - 1) / 20 if camo_clear_s is None else camo_clear_s
        self.camo_on, self.camo_off, self.share = {}, {}, {}     # mob id -> when the streak began / the last share
        # A hit where the mob's colour covers the band (a scan peak, or a colour blob there) must score `camo_score`
        # on the all-pose match at `scale` (_verify): the colour says nothing there, only the shape does. Was: any
        # scan peak >= min_score (0.65). Measured on msc-trainer's lossless session 2026-11-29-00-30-31 (the 4 Ellinia
        # forest maps, 2 s apart, every peak >= 0.6 labelled by eye) and the Perion fixtures:
        #   scan (0.375x) score   Slime on trunks/foliage/UI <= 0.758 (155 peaks >= 0.65 on 36 frames, f000538005
        #                         among them); real Slimes 0.72-0.94; real Perion Stumps 0.68-0.78 -> no cut works
        #                         (the review's 0.85 would drop every Stump in tests/fixtures)
        #   verify (0.5x, all poses)  false <= 0.673 (201 peaks), Perion false <= 0.50; real Slimes 0.749-0.994
        #                         (one at 0.652: half behind our character), real Stumps 0.80-0.94, a washed-out
        #                         Stump (perion_stumps.png x 1216) 0.696
        # 0.70: 0.027 over the worst false peak; the washed-out Stump is abstained on. Colour blobs on f000538005's
        # trunk scored 0.650, real Slimes there 0.822 / 0.93.
        self.camo_score = camo_score
        self.scan_small = {m.mob_id: [self._shrink(*m.frames[k], scale=scan_scale) + (k,) for k in m.scan_idx]
                           for m in self.mobs}
        self.min_score, self.quick_score, self.good_score = min_score, quick_score, good_score
        self.last_frame = {}                    # mob id -> index of the frame that matched last
        self.blob_range, self.max_candidates, self.scale = blob_range, max_candidates, scale
        # everything is matched at `scale` (4x fewer pixels at 0.5; measured: same recall as full size)
        self.small = {m.mob_id: [self._shrink(t, k) for t, k in m.frames] for m in self.mobs}
        self.small_die = {m.mob_id: [self._shrink(t, k) for t, k in (m.die or [])] for m in self.mobs}
        # the quick check, on every candidate before all poses: representative poses - every pose resembles one of
        # them >= quick_cover (_cover; Snails 2, Pig 5, Ribbon Pig 6) - in gray (3x cheaper), then in colour the
        # best one's look-alikes. The old check (quick_cover=None: the stand_0 pair only) missed Pigs, whose stand_0
        # scores 0.36-0.44 on a Pig in another pose (Rain-Forest 2026-11-02: 22 of 52 Pigs found; now 52, 17 -> 33
        # ms/frame; other maps unchanged)
        self.quick_gray = quick_gray
        self.quick, self.groups = {}, {}
        for m in self.mobs:
            if quick_cover is None:
                self.quick[m.mob_id] = [0, 1]
                continue
            S = pose_similarity(self.small[m.mob_id])
            self.quick[m.mob_id] = q = _cover(S, quick_cover)
            # per representative: the poses it stands for, most alike first (tried in colour after a gray hit)
            self.groups[m.mob_id] = {i: sorted((j for j in range(len(S)) if j != i and S[i, j] >= quick_cover),
                                               key=lambda j: -S[i, j]) for i in q}
        self.small_gray = {k: [(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), m) for t, m in v] for k, v in self.small.items()}
        # find_all (whole screen; see there): built on its first call
        self.all_score = min_score if all_score is None else all_score
        self.all_camo_score, self.all_colour = all_camo_score, all_colour
        self.threads = threads or max(1, min(6, os.cpu_count() or 1))
        self._poses, self._ncc_by_shape = None, {}
        self._peak_kernel = np.ones((5, 5), np.uint8)
        # the colour check's hues: the signature +-8 - the game draws a Blue Snail's shell at hue 109-111, its
        # sprite at 100-109 (perion_corner_1: a 0.958 match had 33 of 82 shell pixels inside the sprite's range)
        self._gate_hues = {m.mob_id: widen(m.hues, 8) for m in self.mobs}

    def _shrink(self, t, m, scale=None):
        scale = self.scale if scale is None else scale
        if scale == 1:
            return t, m
        ts = cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ms = cv2.resize(m * 255, (ts.shape[1], ts.shape[0]), interpolation=cv2.INTER_AREA)
        return ts, (ms > 160).astype(np.uint8)

    @classmethod
    def for_map(cls, map_id: int, root: Path, **kw) -> "SpriteDetector":
        m = json.loads((root / "maps" / str(map_id) / "map.json").read_text(encoding="utf-8"))
        ids = sorted({int(x["id"]) for x in m.get("mobs") or []})
        return cls([load_mob(root / "mobs" / str(i)) for i in ids if (root / "mobs" / str(i) / "mob.json").exists()],
                   **kw)

    def dying(self, frame, x, feet, radius=45, mob_id=None) -> float:
        """Best match of a death-animation frame centred within `radius` px of `x` on the ground line at `feet`
        (only `mob_id`'s frames if given). Cheap: one small window. pkg_human5m 242 s: another player killed our
        Shroom just as our first hit landed; we swung at the empty spot for 1 s, then swept its drop with Z."""
        sc, best = self.scale, 0.0
        for mob in self.mobs:
            if mob_id is not None and mob.mob_id != mob_id:
                continue
            frames = self.small_die.get(mob.mob_id) or []
            if not frames:
                continue
            x0 = max(0, int(x - radius - mob.max_w))
            x1 = min(frame.shape[1], int(x + radius + mob.max_w))
            y0, y1 = max(0, int(feet) - mob.max_h - 30), min(frame.shape[0], int(feet) + 10)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            win = cv2.resize(frame[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc != 1                 else frame[y0:y1, x0:x1]
            for t, m in frames:
                if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
                    continue
                r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=m)
                r[~np.isfinite(r)] = -1
                best = max(best, float(r.max()))
        return best

    def __len__(self):
        return len(self.mobs)

    @property
    def max_h(self) -> int:
        """The tallest sprite of this map's mobs (the band over our feet must hold a whole one)."""
        return max((m.max_h for m in self.mobs), default=60)

    def camouflaged(self, hsv, mob: MobSprites, now=None) -> bool:
        """The mob's signature colour covers much of the band (perion1/2: Stumps on Perion's brown rock - the blob
        was the whole floor, 0.1 mobs found per frame): find it by shape instead (`_scan`). Call once per frame.

        Set after `camo_frames` frames in a row over `camo_share` (not one odd frame: a band of blue sky once flagged
        Blue Snail in a test). Held while the share sits between the two cuts: on a slope the band is half sky, the
        share drops below the cut and the colour path is still blind there (perion4 9-12 s: Stumps down the slope,
        never seen, stood "waiting for a spawn"). Cleared after `camo_clear_frames` frames in a row under
        `camo_clear_share` (the background changed: another part of the map, a map change).

        Streaks are timed (`camo_s` / `camo_clear_s` seconds from the first call of the streak to this one), not
        counted: `now` = this frame's time (s, default time.monotonic())."""
        mid = mob.mob_id
        t = time.monotonic() if now is None else now
        share = self.share[mid] = float(hue_mask(hsv, mob.hues).mean())
        if share > self.camo_share:
            self.camo_off.pop(mid, None)
            t0 = self.camo_on.setdefault(mid, t)
            if t - t0 >= self.camo_s - 1e-6:
                self.camo_ids.add(mid)
        elif share < self.camo_clear_share:
            self.camo_on.pop(mid, None)
            t0 = self.camo_off.setdefault(mid, t)
            if t - t0 >= self.camo_clear_s - 1e-6:
                self.camo_ids.discard(mid)
        else:
            self.camo_on.pop(mid, None)               # a streak needs frames in a row; the flag itself holds
        return mid in self.camo_ids

    def candidates(self, hsv, mob: MobSprites) -> list:
        """Centres (x, y) of blobs in the mob's signature colours."""
        mask = cv2.morphologyEx(hue_mask(hsv, mob.hues), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        expect = max(mob.sig_px, 1) * self.scale ** 2
        lo, hi = (r * expect for r in self.blob_range)                  # shell-sized blobs (part hidden is fine)
        ok = [i for i in range(1, n) if lo <= stats[i, cv2.CC_STAT_AREA] <= hi]
        ok.sort(key=lambda i: abs(stats[i, cv2.CC_STAT_AREA] - expect))
        return [tuple(cent[i]) for i in ok[:self.max_candidates]]

    def _scan(self, band, mob: MobSprites, y0: int) -> list:
        """[(score, mob_id, box)] of a camouflaged mob: every distinct pose (both ways) slid over the whole band,
        peaks >= min_score one mob-width apart (candidates: find() checks each with `_verify`). Each pose matters
        (perion2: a Stump in its move_1 pose scored 0.95 and <= 0.51 with every other frame). ~3.5 ms per pose; mobs drawn alike (Stump / Dark Stump) share one
        scan per frame (`scan_cache`)."""
        if mob.shape_key in self.scan_cache:
            return [(s, mob.mob_id, b, k) for s, _, b, k in self.scan_cache[mob.shape_key]]
        sc, peaks = self.scan_scale, []
        band = cv2.resize(band, None, fx=sc / self.scale, fy=sc / self.scale, interpolation=cv2.INTER_AREA)
        for t, m, k in self.scan_small[mob.mob_id]:
            if band.shape[0] < t.shape[0] or band.shape[1] < t.shape[1]:
                continue
            r = cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED, mask=m)
            r[~np.isfinite(r)] = -1
            ys, xs = np.nonzero(r >= self.min_score)
            full = mob.frames[k][0].shape
            peaks += [(float(r[y, x]), mob.mob_id, (int(x / sc), int(y0 + y / sc), full[1], full[0]), k)
                      for y, x in zip(ys, xs)]
        peaks.sort(key=lambda p: -p[0])
        out, gap = [], mob.max_w * 0.6
        for p in peaks:
            if all(abs(p[2][0] - o[2][0]) > gap for o in out):
                out.append(p)
        self.scan_cache[mob.shape_key] = out
        return out

    def _verify(self, band, mob: MobSprites, box, y0: int, pad=8):
        """(score, box, pose index) of the best of every pose of `mob` at `scale` around a scan peak's `box` (frame
        coordinates; `band` = the frame from y0 at `scale`), or None. Colour and finer detail: a round green trunk
        bulge looks like a Slime at 0.375x, not at 0.5x in colour (numbers: __init__, camo_score)."""
        sc = self.scale
        x0, y = max(0, int((box[0] - pad) * sc)), max(0, int((box[1] - y0 - pad) * sc))
        win = band[y:int((box[1] - y0 + box[3] + pad) * sc) + 1, x0:int((box[0] + box[2] + pad) * sc) + 1]
        best = None
        for k, (t, m) in enumerate(self.small[mob.mob_id]):
            if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
                continue
            r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=m)
            r[~np.isfinite(r)] = -1
            _, s, _, loc = cv2.minMaxLoc(r)
            if best is None or s > best[0]:
                full = mob.frames[k][0].shape
                best = (float(s), (int((x0 + loc[0]) / sc), int(y0 + (y + loc[1]) / sc), full[1], full[0]), k)
        return best

    def find(self, frame, feet, below=0, above=75, exclude=(), with_pose=False, hsv=None, now=None) -> list:
        """[(box, mob_id, score)] of mobs in the band from `above` px over `feet` to `below` px under it;
        `with_pose`: [(box, mob_id, score, Pose)] (`feet_of(box, pose)` = the mob's exact feet point).
        `hsv`: the whole frame's HSV if the caller has it (sampled every 1/scale px; else the band is converted);
        `now`: the frame's time (s) for the camouflage streaks (default time.monotonic()). Whole screen: `find_all`."""
        y0, y1 = max(0, int(feet) - above), min(frame.shape[0], int(feet) + 8 + int(below))
        if y1 - y0 < 8:
            return []
        sc = self.scale
        band = frame[y0:y1] if sc == 1 else cv2.resize(frame[y0:y1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        if hsv is not None and sc in (1, 0.5):
            st = int(round(1 / sc))
            hsv = hsv[y0:y1:st, ::st][:band.shape[0], :band.shape[1]]
        else:
            hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        hits = []
        self.scan_cache = {}
        for mob in self.mobs:
            mw, mh = int(mob.max_w * sc) + 1, int(mob.max_h * sc) + 1
            if self.camouflaged(hsv, mob, now):
                for h in self._scan(band, mob, y0):
                    if any(_inside((h[2][0] + h[2][2] / 2, h[2][1] + h[2][3] / 2), e) for e in exclude):
                        continue
                    v = self._verify(band, mob, h[2], y0)
                    if v is not None and v[0] >= self.camo_score:
                        hits.append((v[0], mob.mob_id, v[1], v[2]))
                continue
            # its colour all over the band but not flagged (yet / any more): a blob there is no evidence, only the
            # shape is (f000538005: a Slime blob on a tree trunk matched 0.650 >= min_score)
            need = self.camo_score if self.share[mob.mob_id] > self.camo_share else self.min_score
            for cx_, cy_ in self.candidates(hsv, mob):
                if any(_inside((cx_ / sc, y0 + cy_ / sc), e) for e in exclude):
                    continue                        # already known (e.g. under an HP bar)
                wx0, wy0 = max(0, int(cx_) - mw), max(0, int(cy_) - mh)
                win = band[wy0:int(cy_) + mh, wx0:int(cx_) + mw]
                best = None
                frames = self.small[mob.mob_id]
                quick = self.quick[mob.mob_id]
                hint = self.last_frame.get(mob.mob_id)
                if self.quick_gray:                 # quick poses in gray (3x cheaper), then every pose in colour
                    gwin = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
                    q, qk = -1.0, quick[0]
                    for k in quick:
                        t, m = self.small_gray[mob.mob_id][k]
                        if gwin.shape[0] >= t.shape[0] and gwin.shape[1] >= t.shape[1]:
                            r = cv2.matchTemplate(gwin, t, cv2.TM_CCOEFF_NORMED, mask=m)
                            r[~np.isfinite(r)] = -1
                            if float(r.max()) > q:
                                q, qk = float(r.max()), k
                    if q < self.quick_score:
                        continue                    # not this mob
                    # colour: the last matched pose, the best gray pose and its look-alikes; the rest only if
                    # those already score like this mob
                    first = list(dict.fromkeys(([hint] if hint is not None else []) + [qk]
                                               + self.groups[mob.mob_id].get(qk, [])))
                    order = first + [k for k in range(len(frames)) if k not in first]
                    nq = len(first)
                else:
                    first = [hint] if hint is not None and hint not in quick else []
                    order = list(quick) + first + [k for k in range(len(frames)) if k not in quick and k not in first]
                    nq = len(quick)
                for n, k in enumerate(order):
                    t, m = frames[k]
                    if n == nq and (best is None or best[0] < self.quick_score):
                        break                       # the quick poses say: not this mob
                    if best is not None and best[0] >= self.good_score:
                        break                       # clearly this mob: no need to try every frame
                    if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
                        continue
                    r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=m)
                    r[~np.isfinite(r)] = -1
                    _, s, _, loc = cv2.minMaxLoc(r)
                    if best is None or s > best[0]:
                        full = mob.frames[k][0].shape
                        best = (s, (int((wx0 + loc[0]) / sc), int(y0 + (wy0 + loc[1]) / sc), full[1], full[0]), k)
                if best and best[0] >= need:
                    self.last_frame[mob.mob_id] = best[2]           # mobs walk on: try this pose first next time
                    hits.append((float(best[0]), mob.mob_id, best[1], best[2]))
        hits.sort(reverse=True)
        out = []
        poses = {m.mob_id: m.poses for m in self.mobs}
        for s, mid, b, k in hits:
            centre = (b[0] + b[2] / 2, b[1] + b[3] / 2)    # a snail pressed against a known mob is still its own
            if not any(overlaps(b, o[0], pad=-8) for o in out) and not any(_inside(centre, e) for e in exclude):
                out.append((b, mid, s, poses[mid][k]) if with_pose else (b, mid, s))
        return out

    # --- whole-screen search (find_all) ---------------------------------------------------------------------------

    def _all_poses(self) -> list:
        """[(mob, k, small bgr, small mask, mask key, expected signature share)] - every distinct pose of every mob
        at `scale`, built on first use (find() callers never pay for it)."""
        if self._poses is None:
            poses, masks = [], {}
            for mob in self.mobs:
                for k in mob.scan_idx:
                    t, m = self.small[mob.mob_id][k]
                    mk = masks.setdefault(m.tobytes() + bytes(str(m.shape), "ascii"), len(masks))
                    sig = hue_mask(cv2.cvtColor(t, cv2.COLOR_BGR2HSV), self._gate_hues[mob.mob_id]) & m
                    poses.append((mob, k, t, m, mk, float(sig.sum()) / max(1, int(m.sum()))))
            self._poses = poses
        return self._poses

    def _ncc(self, shape) -> MaskedNCC:
        ncc = self._ncc_by_shape.get(shape)
        if ncc is None:
            poses = self._all_poses()
            ncc = MaskedNCC(shape, max(p[2].shape[0] for p in poses), max(p[2].shape[1] for p in poses))
            for i, (_, _, t, m, mk, _) in enumerate(poses):
                ncc.add(i, t, m, mk)
            self._ncc_by_shape[shape] = ncc
        return ncc

    def warm(self, shape=(768, 1366), area=None) -> None:
        """Build find_all's template spectra for frames of `shape` now (~0.4 s once per map) instead of on the
        first pass."""
        x0, y0, x1, y1 = area or (0, 0, shape[1], shape[0])
        sc = self.scale
        self._ncc((int(round((y1 - y0) * sc)), int(round((x1 - x0) * sc))))

    def find_all(self, frame, area=None, hsv=None, exclude=(), with_pose=False) -> list:
        """[(box, mob_id, score)] of every mob of this map on the whole picture (or `area` = (x0, y0, x1, y1)), like
        `find`'s output (`with_pose`: + Pose; not centred in an `exclude` box). No state between calls: each pass
        stands alone (no camouflage streak, no candidate cap).

        Every distinct pose of every mob (stand / move / hit1, both ways) is matched over the whole area at `scale`
        in colour with its alpha mask (`MaskedNCC`: ~60-90 ms for a 4-mob map, 1366x700, 6 threads). A local peak
        is a mob when
        - its score >= `all_score` (default min_score), or >= `all_camo_score` while the mob's signature colour
          covers > `camo_share` of the area in THIS frame (a Slime's green all over an Ellinia forest: the colour says
          nothing there, only the shape does);
        - the sprite's signature colour (+-8 hue) is there: >= `all_colour` of the share the pose itself has, under
          its mask
          (a green Snail on Perion's rock scored 0.673, a Slime on a tree trunk 0.68 - neither has the colour);
        then the best of overlapping boxes wins. Measured on tests/fixtures/mobsearch (tools/mobsearch_eval.py).

        `hsv`: the frame's HSV (full size, as cv2.cvtColor(frame, COLOR_BGR2HSV)), if the caller has it already;
        sampled every 1/scale px. Otherwise the area is converted at `scale` (~1 ms).
        One call at a time per detector (the image's spectra live in it); `warm` builds the templates' ahead."""
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = area or (0, 0, W, H)
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
        sc = self.scale
        if x1 - x0 < 8 or y1 - y0 < 8 or not self.mobs:
            return []
        img = frame[y0:y1, x0:x1]
        small = img if sc == 1 else cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        if hsv is not None and sc in (1, 0.5):
            st = int(round(1 / sc))
            hs = hsv[y0:y1:st, x0:x1:st][:small.shape[0], :small.shape[1]]
        else:
            hs = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        share = {m.mob_id: float(hue_mask(hs, m.hues).mean()) for m in self.mobs}
        poses = self._all_poses()
        ncc = self._ncc(small.shape[:2])
        ncc.image(small)
        need = {m.mob_id: self.all_camo_score if share[m.mob_id] > self.camo_share else self.all_score
                for m in self.mobs}
        low = min(need.values())

        def peaks(i):
            r = ncc.score(i)
            if r.size == 0:
                return []
            np.minimum(r, 1.0, out=r)
            ys, xs = np.nonzero((r >= low) & (r >= cv2.dilate(r, self._peak_kernel)))
            return [(float(r[y, x]), i, int(x), int(y)) for y, x in zip(ys, xs)]

        found = [p for ps in _pool(self.threads).map(peaks, range(len(poses))) for p in ps]
        found.sort(reverse=True)
        hits = []
        for s, i, x, y in found:
            mob, k, t, m, _, exp = poses[i]
            if s < need[mob.mob_id]:
                continue
            th, tw = m.shape
            got = float((hue_mask(hs[y:y + th, x:x + tw], self._gate_hues[mob.mob_id]) & m).sum())
            if got < self.all_colour * exp * m.sum():
                continue
            fh, fw = mob.frames[k][0].shape[:2]
            hits.append((s, mob.mob_id, (int(x0 + x / sc), int(y0 + y / sc), fw, fh), k))
        out = []
        pose_of = {m.mob_id: m.poses for m in self.mobs}
        for s, mid, b, k in hits:
            centre = (b[0] + b[2] / 2, b[1] + b[3] / 2)
            if not any(overlaps(b, o[0], pad=-8) for o in out) and not any(_inside(centre, e) for e in exclude):
                out.append((b, mid, s, pose_of[mid][k]) if with_pose else (b, mid, s))
        return out
