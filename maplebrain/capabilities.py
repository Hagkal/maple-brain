"""What this install can do, said out loud (review #8): every optional part reads "on: <how>" or "off: <why>", never
missing silently. Built once per process (`capabilities()`); a Perceiver adds which readers it runs
(`capabilities(perceiver)`). `log_capabilities()` prints the block at startup; a recorder / msc-trainer writes the
dict into session.json.

    {"torch": "off: not installed", "pillow": "on: 13.0.0", "banner_glyphs": "on: 71 letters", ...}

Nothing here imports torch unless it is installed (find_spec first); the CUDA check imports it once (~1-2 s)."""
import importlib.util
import logging
import sys
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
LIE_ASSETS = ("lie_detector_panel.npy", "lie_detector_game.npy", "lie_detector_blue_title.npy",
              "lie_detector_question.npy")
log = logging.getLogger("maplebrain.capabilities")


def on(how: str = "") -> str:
    return f"on: {how}" if how else "on"


def off(why: str) -> str:
    return f"off: {why}"


def is_on(value: str) -> bool:
    return value == "on" or value.startswith("on:")


def _torch() -> dict:
    if importlib.util.find_spec("torch") is None:
        return {"torch": off("not installed"), "cuda": off("no torch"),
                "gpu_tracker": off("no torch: no whole-screen mob tracker (--gpu / brain v2 can't start)")}
    try:
        import torch
    except Exception as e:                                  # a broken install is off too, with its reason
        return {"torch": off(f"import failed: {e!r}"), "cuda": off("no torch"),
                "gpu_tracker": off("torch doesn't import")}
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return {"torch": on(torch.__version__), "cuda": on(name), "gpu_tracker": on(f"cuda ({name})")}
    return {"torch": on(torch.__version__), "cuda": off("torch sees no CUDA device"),
            "gpu_tracker": on("CPU fallback: slow (90-650 ms a frame for the feet band)")}


def _pillow() -> str:
    try:
        import PIL
    except ImportError:
        return off("Pillow not installed: map identification by the minimap's name line can't render names")
    return on(PIL.__version__)


def _font() -> str:
    from .nav.identify import NAME_FONT
    if not Path(NAME_FONT).exists():
        return off(f"{NAME_FONT} not found: map identification by the minimap's name line is off")
    return on(str(NAME_FONT))


def _glyphs() -> str:
    from .nav.banner import GLYPHS, load_glyphs
    if not Path(GLYPHS).exists():
        return off(f"{GLYPHS.name} missing: the banner name falls back to the picture path (191/264 vs 260/264)")
    try:
        g = load_glyphs(GLYPHS)
    except Exception as e:
        return off(f"{GLYPHS.name} unreadable: {e!r}")
    return on(f"{len(g)} letters") if g else off(f"{GLYPHS.name} holds no letters")


def _files(names, what) -> str:
    missing = [n for n in names if not (ASSETS / n).exists()]
    if missing:
        return off(f"missing {', '.join(missing)}: {what}")
    return on(", ".join(names))


def _capture() -> str:
    if sys.platform != "win32":
        return off(f"Win32 screen capture and input only (this is {sys.platform}): offline frames only")
    return on("win32")


@lru_cache(maxsize=1)
def _install() -> dict:
    """The parts that don't depend on a run: built once per process."""
    out = {"platform": sys.platform, "capture": _capture()}
    out.update(_torch())
    out["pillow"] = _pillow()
    out["name_font"] = _font()
    out["banner_glyphs"] = _glyphs()
    out["lie_detector_assets"] = _files(LIE_ASSETS, "the Lie Detector (anti-bot test) can't be seen")
    out["self_tag_asset"] = _files(("self_tag_gray.npy",), "our own name tag can't be found")
    out["hud_digit_assets"] = _files(("exp_digits.npy", "hud_slash.npy"), "HP/MP/EXP numbers can't be read")
    out["mcw_assets"] = (on(str(ASSETS / "mcw")) if (ASSETS / "mcw" / "manifest.json").exists()
                         else off("assets/mcw/manifest.json missing: no maps, sprites or navmaps"))
    return out


def readers(perceiver) -> dict:
    """Which readers this Perceiver runs this session (on / off: why)."""
    p = perceiver
    out = {"reader.hud_text": on("HP/MP [cur/max], EXP points, quickslots"),
           "reader.self_tag": on("name tag template") if getattr(p, "tpl", None) is not None
           else off("no self tag template")}
    out["reader.lie_detector"] = (on() if p.lie_detector is not None
                                  else off("no LieDetector given: obs.lie_detector stays None"))
    out["reader.minimap_locator"] = (on("map position, platform, rope") if p.locator is not None
                                     else off("no locator (no --map): map_pos / platform / rope stay None"))
    if p.sprites is None:
        out["reader.mobs"] = on("HP bars + remembered appearances (no sprites: no --map)")
    else:
        out["reader.mobs"] = on(f"game sprites ({type(p.sprites).__name__})")
    out["reader.drops"] = on() if p.drops is not None else off("no DropSpotter given: obs.drops stays None")
    if p.world is not None:
        out["reader.tracker"] = on("world tracker: obs.mobs, cam, me_map")
        out["reader.platform_shift"] = (on() if getattr(p, "plat_shift", None) is not None
                                        else off("no navmap or perception.platform_shift off: camera from scene"))
    else:
        out["reader.tracker"] = off("no --gpu tracker: obs.mobs / cam / me_map stay None")
    return out


def capabilities(perceiver=None) -> dict:
    """The install's capabilities, plus the given Perceiver's readers. A fresh dict each call (safe to edit)."""
    out = dict(_install())
    if perceiver is not None:
        out.update(readers(perceiver))
    return out


def summary(caps: dict) -> list[str]:
    """Printable lines: a header with the count of parts off, then one line per part (off ones marked)."""
    offs = [k for k, v in caps.items() if k != "platform" and not is_on(v)]
    lines = [f"CAPABILITIES ({len(offs)} off: {', '.join(offs) or 'none'})"]
    for k, v in caps.items():
        lines.append(f"  {'!! ' if k in offs else '   '}{k}: {v}")
    return lines


def log_capabilities(caps: dict | None = None, say=None) -> dict:
    """Print the block loudly (WARNING for each part that is off) and return the dict. `say`: also send each line
    there (the run log)."""
    caps = capabilities() if caps is None else caps
    lines = summary(caps)
    any_off = "(0 off" not in lines[0]
    for i, line in enumerate(lines):          # with no logging set up, WARNING still reaches stderr (lastResort)
        loud = line.lstrip().startswith("!!") or (i == 0 and any_off)
        (log.warning if loud else log.info)(line)
        if say is not None:
            say(line)
    return caps
