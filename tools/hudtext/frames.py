"""Mac recordings -> the game's own 1366x768 picture.

A copy of `game_picture` in msc-trainer (src/msc_trainer/eval/frames.py), which runs in msc-trainer's own env: a
Retina capture is 2 x (1366 x 768) plus a 56 px title bar. A lossless frame is a 2x2 pixel copy of the game's
picture, so one pixel of each block gives it back exactly; compressed video is scaled down by averaging instead.
"""
import cv2
import numpy as np

GAME_W, GAME_H = 1366, 768
EXACT_SHARE = 0.99      # share of kxk blocks that are one colour in a lossless snapshot (99.86 %; video: far fewer)


def is_pixel_copy(picture: np.ndarray, k: int) -> bool:
    first = picture[0::k, 0::k]
    same = np.ones(first.shape[:2], bool)
    for dy in range(k):
        for dx in range(k):
            if dy or dx:
                same &= (picture[dy::k, dx::k] == first).all(axis=-1)
    return float(same.mean()) >= EXACT_SHARE


def game_picture(image: np.ndarray) -> np.ndarray:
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
