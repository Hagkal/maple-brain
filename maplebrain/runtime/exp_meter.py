"""EXP per session and per hour, from the HUD's EXP points above the bar (party EXP included: it's the HUD total).

Total = current points - points at the start, never a sum of rises (a misread that comes back cancels out). A level-up
resets the points: what was gained up to the last reading is kept and counting goes on from the new number; the bit
gained between that reading and the level-up is left out. Time = the hunt's, breaks included, focus pauses not.

Level-ups: the HUD's level (perception.hudtext.read_level) is the truth when it's read - a level that went up is a
level-up, an unchanged level means a low points reading was a misread. Only while the level is unreadable is a level-up
guessed (LEVEL_UP_READS low readings in a row); if a level read later shows the guess was wrong, it's undone.
The EXP % (read_exp_pct) is an optional check: within a level, points / % is that level's EXP to the next level (learned
from the readings themselves, no EXP table), so a points reading that disagrees with the % is a misread.
"""
from collections import deque

WINDOW_S = 300.0                # "last 5 min" rate, and how often it is logged
SAMPLE_S = 1.0                  # the window's history: one (t, total) per second, not per tick
LEVEL_UP_READS = 5              # readings in a row under half the points: a level-up, not a misread (level unread)
PCT_TOL = 0.02                  # % shown with 2 decimals: points / EXP-to-next agrees within 0.015 on every frame of
PCT_TOL_REL = 0.001             # 4 Mac sessions (tools/hudtext/measure.py); + 0.1 % of the value for the estimate
NEEDED_MIN_PCT = 1.0            # learn EXP-to-next only from % >= 1 (below, 2 decimals are too coarse)
NEEDED_SAMPLES = 3              # ... and use it once this many readings agree on a median


class ExpMeter:
    def __init__(self):
        self.start_t = self.now = None
        self.base = self.last = None            # points when counting (re)started, latest points
        self.banked = 0                         # gained in the levels already finished
        self.level_ups = 0
        self.paused_s = 0.0
        self.low_reads = 0
        self.level = None                       # the HUD level, once read
        self.needs: list = []                   # points * 100 / % at this level (EXP to the next level)
        self.last_pct = None
        self.misreads = 0                       # points readings dropped: contradicted by the level or the %
        self._guess = None                      # the state before a guessed level-up, until a level read settles it
        self.samples: deque = deque()
        self.next_report = None

    @property
    def total(self) -> int:
        return 0 if self.base is None else self.banked + self.last - self.base

    @property
    def elapsed(self) -> float:
        return 0.0 if self.start_t is None else self.now - self.start_t

    def pause(self, seconds: float) -> None:
        """The hunt stood still this long (game not focused): not part of the session's time."""
        self.paused_s += seconds

    def update(self, t: float, points: int | None, level: int | None = None, pct: float | None = None) -> str | None:
        """Feed one tick; returns a log line when the next WINDOW_S is over. `points` None = unreadable; `level` and
        `pct` (the HUD's level and EXP %) None = unreadable or not read."""
        t -= self.paused_s
        if points is not None:
            self._read(t, points, level, pct)
        if self.start_t is None:
            return None
        self.now = t
        if not self.samples or t - self.samples[-1][0] >= SAMPLE_S:
            self.samples.append((t, self.total))
        while len(self.samples) > 1 and self.samples[1][0] <= t - WINDOW_S:
            self.samples.popleft()              # keeps the one sample at or just before the window's start
        if t < self.next_report:
            return None
        self.next_report += WINDOW_S
        return (f"EXP {self.total:,} this session = {self.per_hour():,.0f}/hour; "
                f"last 5 min {self.recent_per_hour():,.0f}/hour")

    def _read(self, t: float, points: int, level: int | None, pct: float | None) -> None:
        if self.base is None:
            self.base = self.last = points
            self.start_t, self.next_report = t, t + WINDOW_S
            self.level = level
            self._keep(points, pct)
        elif level is not None:
            self._read_with_level(points, level, pct)
        elif points < self.last / 2:            # a level-up, or a misread: the level can't tell, so guess
            if pct is not None and self.last_pct is not None and pct >= self.last_pct:
                self.misreads += 1              # the % didn't go round: the points were misread
                return
            self.low_reads += 1
            if self.low_reads >= LEVEL_UP_READS:
                self._guess = (self.banked, self.base, self.last, self.level_ups, self.level, self.needs,
                               self.last_pct)
                self._level_up(points, 1, pct)
        elif not self._agrees(points, pct):
            self.misreads += 1
        else:
            self._keep(points, pct)

    def _read_with_level(self, points: int, level: int, pct: float | None) -> None:
        if self._guess is not None:
            if self._guess[4] is not None and level == self._guess[4]:     # the guessed level-up never happened
                (self.banked, self.base, self.last, self.level_ups, self.level, self.needs,
                 self.last_pct) = self._guess
            self._guess = None
        if self.level is None:
            self.level = level
        if level > self.level:
            self._level_up(points, level - self.level, pct)
        elif level < self.level:
            self.misreads += 1                  # a level never goes down: not this character's HUD, or a misread
        elif points < self.last / 2 or not self._agrees(points, pct):
            self.misreads += 1                  # same level: the points were misread, it's no level-up
            self.low_reads = 0
        else:
            self._keep(points, pct)

    def _level_up(self, points: int, n: int, pct: float | None) -> None:
        self.banked += self.last - self.base
        self.base = self.last = points
        self.level_ups += n
        if self.level is not None:
            self.level += n
        self.needs, self.last_pct, self.low_reads = [], None, 0
        self._keep(points, pct)

    def _keep(self, points: int, pct: float | None) -> None:
        self.last, self.low_reads = points, 0
        if pct is not None:
            self.last_pct = pct
            if pct >= NEEDED_MIN_PCT:
                self.needs = (self.needs + [points * 100 / pct])[-15:]

    @property
    def needed(self) -> float | None:
        """EXP from this level to the next, from the readings' points / % (None until NEEDED_SAMPLES of them)."""
        return float(sorted(self.needs)[len(self.needs) // 2]) if len(self.needs) >= NEEDED_SAMPLES else None

    def _agrees(self, points: int, pct: float | None) -> bool:
        need = self.needed
        if pct is None or need is None:
            return True
        return abs(points * 100 / need - pct) <= PCT_TOL + PCT_TOL_REL * pct

    def per_hour(self) -> float:
        return 3600 * self.total / max(self.elapsed, 1.0)

    def recent_per_hour(self) -> float:
        if not self.samples:
            return 0.0
        t, total = self.samples[0]
        return 3600 * (self.total - total) / max(self.now - t, 1.0)

    def summary(self) -> str:
        if self.start_t is None:
            return "session EXP: never read"
        return (f"session EXP {self.total:,} in {self.elapsed / 60:.1f} min = {self.per_hour():,.0f}/hour "
                f"({self.level_ups} level-ups)")
