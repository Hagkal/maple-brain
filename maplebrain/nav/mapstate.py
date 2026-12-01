"""Which map we're on and the minimap locator for it, kept honest for the whole hunt - not set once at its start.

Before, the map, its locator and the canvas' place on screen were found at F7 and never questioned again on a minimap
that doesn't scroll: a Kerning City locator fed frames of five other maps kept reporting positions thousands of px
outside Kerning City, `lost` False. Now:

* The banner's name is read every BANNER_EVERY_S (~2 a second, 2-12 ms a read). A new name -> the map changed: the
  locator and its origin are dropped and rebuilt for the new map. The banner gone (a map change fades it out, or the
  window was closed) -> dropped too: no position until it's back and the canvas is placed again. A banner read but
  naming no known map -> no map at all (the crop can be saved for the letter harvest), never a picture guess.
* Without a banner from the start (the compact minimap: maple-brain's own Windows recordings) the map is the one
  identified at the start, the locator checks its canvas is still in place every tick (MinimapLocator.follow), and
  a locator lost for REIDENTIFY_S asks the minimap picture which map this is.
* A position outside the map's vrBounds is refused (MinimapLocator.to_map).

Pure: frames in, state out. The runner swaps `locator` into its Perceiver; tests replay recorded sessions through it.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import banner as _banner
from ..perception import hud

BANNER_EVERY_S = 0.5    # the banner read this often: a map change fades it out for ~1 s (the 4 frames of 264 the
                        # lossless session couldn't name were all mid-fade), so this catches every one
CALIBRATE_EVERY_S = 1.0  # the canvas searched at most this often while not placed (perceiver.py's rate)
REIDENTIFY_S = 2.0      # compact minimap: a locator lost this long -> which map is this?


@dataclass
class MapEvent:
    t: float
    kind: str               # "map" (a map named: first or a change), "reset" (locator dropped), "unknown", "lost"
    map_id: int | None
    why: str


@dataclass
class MapState:
    ident: object                                   # nav.identify.MapIdentifier (names, banner reader, minimaps)
    make_locator: Callable[[int], object]           # map id -> MinimapLocator, or None (no minimap picture)
    save_unknown: Path | None = None                # banner crops that read as no known name go here
    banner_every_s: float = BANNER_EVERY_S
    map_id: int | None = None                       # the map we're on; None: don't know (fading, unknown, no banner)
    last_map: int | None = None                     # the last map named (kept through a fade)
    locator: object = None                          # MinimapLocator of map_id, or None
    source: str = ""                                # what named map_id: "banner", "banner+minimap", "minimap"
    banner_mode: bool = False                       # a banner was ever read: its absence then means a fade
    events: list = field(default_factory=list)
    _t_banner: float = -1e9
    _t_calibrate: float = -1e9
    _t_lost: float | None = None
    _saved: set = field(default_factory=set)

    # ------------------------------------------------------------------------------------------------ map identity
    def start(self, map_id: int | None, t: float = 0.0, source: str = "minimap") -> None:
        """The map identified at the start of a hunt (runner._init_map), before any banner is read."""
        if map_id is not None:
            self._name(map_id, t, source, "identified at the start")

    def update(self, frame, t: float) -> None:
        """Every tick: read the banner when it's due and act on what it says."""
        if t - self._t_banner < self.banner_every_s:
            return
        self._t_banner = t
        read = self.ident.banner_reader().read(frame)
        if read.status == _banner.CANDIDATES:
            self.banner_mode = True
            self._on_names(frame, read, t)
        elif read.status == _banner.INEXACT:
            self._on_inexact(frame, read, t)        # colours off: never a reset, a name only if the minimap agrees
        elif read.status == _banner.UNKNOWN:
            self.banner_mode = True
            if self.map_id is not None or self.locator is not None or not self._was("unknown"):
                self._drop(t, "unknown", f"the banner reads /{read.pattern}/, no known map's name")
            self.map_id = None
            self._save(frame, read)
        elif self.banner_mode and (self.map_id is not None or self.locator is not None):
            self._drop(t, "reset", "the banner is gone (a map change fading, or the window closed)")
            self.map_id = None

    def _on_inexact(self, frame, read, t: float) -> None:
        """A banner in shifted colours (another capture colour space). It is there, so the map hasn't changed (a change
        fades it out first); it names a map only when its corrected reading and the minimap agree."""
        if not read.names or (self.map_id is not None and self.ident.names.get(self.map_id) in read.names):
            return
        m = self.ident.identify([frame])
        if m.map_id is not None and self.ident.names.get(m.map_id) in read.names:
            self._name(m.map_id, t, m.source or "banner~+minimap", m.why)

    def _was(self, kind: str) -> bool:
        return bool(self.events) and self.events[-1].kind == kind

    def _on_names(self, frame, read, t: float) -> None:
        names = read.names
        if self.map_id is not None and self.ident.names.get(self.map_id) in names:
            return                                  # same map, still named
        if self.map_id is None and self.last_map is not None and self.ident.names.get(self.last_map) in names:
            ids = [self.last_map]                   # back after a fade, same name: the same map (Mushroom Town...)
        else:
            ids = [k for k, n in self.ident.names.items() if n in names]
        if len(ids) == 1:
            self._name(ids[0], t, "banner", "read from the banner")
            return
        m = self.ident.identify([frame])            # several maps of that name: their minimaps decide
        if m.map_id is not None and m.map_id in ids:
            self._name(m.map_id, t, m.source or "banner+minimap", m.why)
        elif self.map_id is not None or not self._was("reset"):
            self._drop(t, "reset", f"the banner reads one of {sorted(names)}; {m.why}")
            self.map_id = None

    def _name(self, map_id: int, t: float, source: str, why: str) -> None:
        if map_id != self.map_id or self.locator is None:
            self.locator = self.make_locator(map_id)
            self._t_calibrate, self._t_lost = -1e9, None
        self.map_id, self.last_map, self.source = map_id, map_id, source
        self.events.append(MapEvent(t, "map", map_id, why))

    def _drop(self, t: float, kind: str, why: str) -> None:
        self.locator, self._t_lost = None, None
        self.events.append(MapEvent(t, kind, self.map_id, why))

    def _save(self, frame, read) -> None:
        if self.save_unknown is None or read.pattern in self._saved:
            return
        import cv2
        self._saved.add(read.pattern)
        self.save_unknown.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.save_unknown / f"banner_unknown_{len(self._saved)}.png"), read.crop(frame))

    # --------------------------------------------------------------------------------------------- map position
    def locate(self, frame, t: float) -> tuple | None:
        """Map (x, y) of our feet, or None. What Perceiver._locate does with `locator`, for replays without one:
        place the canvas (at most once a CALIBRATE_EVERY_S while not placed), follow it, read the dot, map it."""
        loc = self.locator
        if loc is None:
            return None
        if (loc.origin is None or loc.lost) and t - self._t_calibrate >= CALIBRATE_EVERY_S:
            self._t_calibrate = t
            loc.calibrate(frame)
        loc.follow(frame)
        self.check_lost(t, frame)
        return loc.to_map(hud.minimap_dot(frame, loc.dot_box()))

    def check_lost(self, t: float, frame=None) -> None:
        """Compact minimap (no banner to say so): a locator whose canvas stopped matching for REIDENTIFY_S may be on
        another map - ask the minimap picture."""
        loc = self.locator
        if loc is None or not (loc.lost or loc.origin is None):
            self._t_lost = None
            return
        if self._t_lost is None:
            self._t_lost = t
            return
        if self.banner_mode or frame is None or t - self._t_lost < REIDENTIFY_S:
            return
        self._t_lost = t
        m = self.ident.identify([frame])
        if m.map_id is not None and m.map_id != self.map_id:
            self._drop(t, "lost", f"the canvas of {self.map_id} stopped matching; the minimap shows {m.map_id}")
            self._name(m.map_id, t, m.source, m.why)


def replay(state: MapState, frames, dt: float = 0.5):
    """Feed `frames` (in order, `dt` s apart) through `state`: yields (map_id, map_pos, raw_pos) per frame, raw_pos
    being the position before the vrBounds check (tests: it must hold without that last guard too)."""
    for i, fr in enumerate(frames):
        t = i * dt
        state.update(fr, t)
        pos = state.locate(fr, t)
        raw = None
        loc = state.locator
        if loc is not None and loc.origin is not None and not loc.lost:
            raw = loc.to_map(hud.minimap_dot(fr, loc.dot_box()), check=False)
        yield state.map_id, pos, raw


def frame_from_crop(crop: np.ndarray, at: tuple = (0, 0)) -> np.ndarray:
    """A 1366x768 frame, black but for `crop` placed at `at` (x, y): replays of the minimap corner only."""
    f = np.zeros((768, 1366, 3), np.uint8)
    x, y = at
    f[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return f
