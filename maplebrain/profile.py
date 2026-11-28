"""The character's profile (PLAN-tracker.md design 9; docs/state_model.md section 6): ONE TOML FILE PER CHARACTER in
`profiles/`, edited by the user - which key holds what, the skills and their levels, the weapon type, the picture
perception finds US by. No key, skill or item is bound in code: a class or a moved item is an edit of this file
(the user, 2026-11-27: "Hotkeys should be fully modular"). `config.Keys`' game keys are filled from the ACTIVE
profile; config.py itself keeps only the bot's own keys (F7-F12).

    [character]        name, job (the client's job id: 130 = Spearman, 410 = Assassin), speed, jump (the character's
                       BASE values with its items only, no skills: passive / active skills add on top from Skill.img,
                       `speed()` / `jump()` below), tag (our own name tag's picture, a path beside this file), weapon
                       (attacks.json's weapon type)
    [[skill]]          name, key (left out for a passive), level (a number, or "?" = not known yet), use (single /
                       area / mobility / buff; passive when it has no key), hold (a held key keeps casting)
    [[basic_action]]   name (attack = the plain attack, jump, loot ...), key
    [[item]]           name (or "?": the hotkey reader names what is on the bar), key, use (hp / mp / ...)

No item or skill NUMBERS here: a skill's numbers per level come from the client files (assets/mcw/skills.json), a
potion's heal is measured (track/measure.py). How the character PLAYS is the brain's, not the profile's.

The active character: `--character NAME` on the command line (`set_active`), else the environment variable
MAPLE_CHARACTER, else JenkinsJob. `Watcher` re-reads a changed file while running: every changed value is a `fact`
event (track/facts.py), no restart.
"""
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PROFILES = Path(__file__).resolve().parents[1] / "profiles"
DEFAULT = "JenkinsJob"
USES = ("single", "area", "mobility", "buff", "passive")
UNKNOWN = "?"

# What a skill adds to our Speed / Jump while it applies, by the level field that holds it (Skill.img). The fields
# named for it first; Polearm Mastery keeps its bonus in the all-purpose `x` (its text: "Polearm Mastery level 1,
# Speed +1" .. "level 10, Speed +20").
SPEED_FIELDS = ("indieSpeed", "speed")
JUMP_FIELDS = ("indieJump", "jump")
SPEED_BY_ID = {1300001: "x"}


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    key: str | None                     # None: a passive
    level: int | None                   # None: not known yet ("?" in the file)
    use: str                            # USES
    hold: bool = False


@dataclass(frozen=True)
class BasicAction:
    name: str
    key: str


@dataclass(frozen=True)
class Item:
    name: str | None                    # None: not named ("?")
    key: str
    use: str


@dataclass(frozen=True)
class Profile:
    name: str
    job: int
    speed: int
    jump: int
    tag: str
    weapon: str
    skills: tuple = ()
    basic_actions: tuple = ()
    items: tuple = ()
    path: Path | None = field(default=None, compare=False)

    # ------------------------------------------------------------------ the roles config.Keys is filled from
    def roles(self) -> dict:
        """The game keys of config.Keys: attack = the first `single` skill, basic_attack = the plain attack, jump,
        pickup = loot, hp_potion / mp_potion = the first hp / mp item. A role the profile lacks is not in it."""
        out = {}
        for s in self.skills:
            if s.use == "single" and s.key:
                out["attack"] = s.key
                break
        for role, action in (("basic_attack", "attack"), ("jump", "jump"), ("pickup", "loot")):
            for b in self.basic_actions:
                if b.name == action:
                    out[role] = b.key
                    break
        for role, use in (("hp_potion", "hp"), ("mp_potion", "mp")):
            for i in self.items:
                if i.use == use:
                    out[role] = i.key
                    break
        return out

    def key_map(self) -> dict:
        """{key: ("skill" / "action" / "item", its name)} - every key the profile binds."""
        out = {s.key: ("skill", s.name) for s in self.skills if s.key}
        out.update({b.key: ("action", b.name) for b in self.basic_actions})
        out.update({i.key: ("item", i.name) for i in self.items})
        return out

    def skill(self, name: str) -> Skill | None:
        return next((s for s in self.skills if s.name == name), None)

    def self_tag(self):
        """Our own name tag's picture (a gray array: perception/selfpos.py)."""
        import numpy as np
        return np.load(self.tag_path())

    def tag_path(self) -> Path:
        return ((self.path.parent if self.path else PROFILES) / self.tag).resolve()

    def job_tree(self) -> tuple:
        """The job ids whose skills this character can have: beginner, the first job, its own."""
        return tuple(sorted({0, self.job // 100 * 100, self.job}))

    # ------------------------------------------------------------------ Skill.img's numbers for this character
    def skill_data(self, name: str, skills: dict) -> dict | None:
        """The skills.json entry of a skill this profile names, looked up in the character's own job tree."""
        tree = self.job_tree()
        for sid, s in skills.items():
            if s.get("name") == name and s.get("job") in tree:
                return s
        return None

    def missing(self, skills: dict) -> list:
        """The skills this profile names that the client files (assets/mcw/skills.json) lack."""
        return [s.name for s in self.skills if self.skill_data(s.name, skills) is None]

    def _bonus(self, skills: dict, fields: tuple, by_id: dict, active: tuple) -> tuple:
        total, parts, unknown = 0, [], []
        for s in self.skills:
            d = self.skill_data(s.name, skills)
            if d is None:
                continue
            f = by_id.get(d["id"]) or next((k for k in fields if any(k in lv for lv in d["levels"].values())), None)
            if f is None or not (s.use == "passive" or s.name in active):
                continue
            if s.level is None:
                unknown.append(s.name)
                continue
            v = (d["levels"].get(str(s.level)) or {}).get(f)
            if v:
                total += int(v)
                parts.append((s.name, s.level, int(v)))
        return total, parts, unknown

    def speed_now(self, skills: dict, active: tuple = ()) -> tuple:
        """(our Speed now, [(skill, level, its bonus)], [skills whose level is not known]): the base (items only)
        + every passive skill's bonus + that of each buff in `active` (the names of the buffs running), from the
        files. A skill of unknown level adds nothing and is named."""
        add, parts, unknown = self._bonus(skills, SPEED_FIELDS, SPEED_BY_ID, tuple(active))
        return self.speed + add, parts, unknown

    def jump_now(self, skills: dict, active: tuple = ()) -> tuple:
        add, parts, unknown = self._bonus(skills, JUMP_FIELDS, {}, tuple(active))
        return self.jump + add, parts, unknown

    def flat(self) -> dict:
        """Every value as `name -> value` (the facts a changed file is compared by)."""
        out = {"profile.name": self.name, "profile.job": self.job, "profile.speed": self.speed,
               "profile.jump": self.jump, "profile.tag": self.tag, "profile.weapon": self.weapon}
        for s in self.skills:
            p = f"profile.skill.{s.name}"
            out.update({p + ".key": s.key, p + ".level": s.level, p + ".use": s.use, p + ".hold": s.hold})
        for b in self.basic_actions:
            out[f"profile.action.{b.name}.key"] = b.key
        for n, i in enumerate(self.items):
            p = f"profile.item.{i.key}"
            out.update({p + ".name": i.name, p + ".use": i.use})
        return out


def _need(d: dict, k: str, where: str, kind=None):
    if k not in d:
        raise ProfileError(f"{where}: `{k}` is missing")
    v = d[k]
    if kind is not None and (not isinstance(v, kind) or isinstance(v, bool) and kind is not bool):
        raise ProfileError(f"{where}: `{k}` = {v!r} is not {kind.__name__}")
    return v


def parse(d: dict, path: Path | None = None) -> Profile:
    """A profile from its parsed TOML. Refuses what it cannot read (a wrong `use`, one key bound twice), by name."""
    where = str(path or "profile")
    c = _need(d, "character", where, dict)
    skills, actions, items, keys = [], [], [], {}

    def bind(key, what):
        if not isinstance(key, str) or not key:
            raise ProfileError(f"{where}: {what}: `key` = {key!r} is not a key name")
        if key in keys:
            raise ProfileError(f"{where}: the key {key!r} is bound twice ({keys[key]}, {what})")
        keys[key] = what
        return key

    for s in d.get("skill") or []:
        name = _need(s, "name", where + " [[skill]]", str)
        w = f"skill {name!r}"
        key = s.get("key") or None
        use = s.get("use") or ("passive" if key is None else None)
        if use not in USES or (key is None) != (use == "passive"):
            raise ProfileError(f"{where}: {w}: `use` = {use!r} - one of single / area / mobility / buff with a key, "
                               f"no key and no `use` for a passive")
        lv = s.get("level", UNKNOWN)
        if lv != UNKNOWN and (not isinstance(lv, int) or isinstance(lv, bool) or lv < 1):
            raise ProfileError(f"{where}: {w}: `level` = {lv!r} is not a level or \"?\"")
        skills.append(Skill(name, bind(key, w) if key else None, None if lv == UNKNOWN else lv, use,
                            bool(s.get("hold", False))))
    for b in d.get("basic_action") or []:
        name = _need(b, "name", where + " [[basic_action]]", str)
        actions.append(BasicAction(name, bind(_need(b, "key", where, str), f"action {name!r}")))
    for i in d.get("item") or []:
        name = _need(i, "name", where + " [[item]]", str)
        items.append(Item(None if name == UNKNOWN else name, bind(_need(i, "key", where, str), f"item {name!r}"),
                          _need(i, "use", where + f" item {name!r}", str)))
    return Profile(_need(c, "name", where, str), _need(c, "job", where, int), _need(c, "speed", where, int),
                   _need(c, "jump", where, int), _need(c, "tag", where, str), _need(c, "weapon", where, str),
                   tuple(skills), tuple(actions), tuple(items), path)


def path_of(name) -> Path:
    p = Path(name)
    return p if p.suffix == ".toml" else PROFILES / f"{name}.toml"


def load(name=None) -> Profile:
    """The profile of a character (its name: profiles/<name>.toml, or a path to a .toml file); None: the active one."""
    p = path_of(name or active_name())
    if not p.exists():
        have = sorted(x.stem for x in PROFILES.glob("*.toml"))
        raise ProfileError(f"no profile {p} - the characters with one: {', '.join(have) or 'none'}")
    try:
        return parse(tomllib.loads(p.read_text(encoding="utf-8")), p)
    except tomllib.TOMLDecodeError as e:
        raise ProfileError(f"{p}: {e}") from None


_active: dict = {"name": None, "key": None, "profile": None}


def active_name() -> str:
    return _active["name"] or os.environ.get("MAPLE_CHARACTER") or DEFAULT


def set_active(name) -> Profile:
    """The character serve / run / record / goto use from here on (`--character NAME`); -> its profile."""
    p = load(name)
    _active.update(name=str(name), key=None, profile=None)
    return p


def active() -> Profile:
    """The active character's profile (read again when its file changed)."""
    name = active_name()
    p = path_of(name)
    key = (str(p), p.stat().st_mtime_ns if p.exists() else None)
    if _active["key"] != key:
        _active.update(key=key, profile=load(name))
    return _active["profile"]


class Watcher:
    """Re-reads a profile's file when it changes while running. `poll(t)` -> the new Profile when the file changed
    and reads well, else None; a file that does not read (half saved, a mistake) keeps the last good profile and
    is named in `error` until it reads again."""

    def __init__(self, profile: Profile, every_s: float = 1.0):
        self.profile, self.every_s = profile, every_s
        self.error = None
        self._t = None
        self._stamp = self._stat()

    def _stat(self):
        try:
            st = self.profile.path.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def poll(self, t: float) -> Profile | None:
        if self._t is not None and t - self._t < self.every_s:
            return None
        self._t = t
        stamp = self._stat()
        if stamp == self._stamp or stamp is None:
            return None
        self._stamp = stamp
        try:
            new = load(self.profile.path)
        except ProfileError as e:
            self.error = str(e)
            return None
        self.error = None
        if new == self.profile:
            return None
        self.profile = new
        return new
