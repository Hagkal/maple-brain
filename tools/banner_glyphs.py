"""Build assets/banner_glyphs.npz, the letters the minimap banner's reader matches (maplebrain/nav/banner.py).

    python tools/banner_glyphs.py [tests/fixtures/banner/glyphs.json]

The source lists banner crops (lossless frames at 1:1) and the text a person read in each, run by run. Every line is
read back with the letters cut; any misread stops the build and nothing is written. To teach it a new map's letters,
add a crop of that map's banner and its text, and run this again.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maplebrain.nav.banner import GLYPHS, canon, harvest, load_source, read_line, save_glyphs  # noqa: E402


def main(argv: list[str]) -> int:
    source = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parents[1] / "tests/fixtures/banner/glyphs.json")
    lines = load_source(source)
    glyphs = harvest(lines)
    bad = [" ".join(g) for m, g in lines if not read_line(m, glyphs).fullmatch(canon("".join(g)))]
    if bad:
        print("misread, nothing written:", *bad, sep="\n  ")
        return 1
    save_glyphs(glyphs)
    print(f"{sum(len(v) for v in glyphs.values())} forms of {len(glyphs)} letters "
          f"({''.join(sorted(glyphs))}) from {len(lines)} lines -> {GLYPHS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
