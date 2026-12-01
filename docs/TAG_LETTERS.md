# Name-tag letters

The name-tag reader (`maplebrain/perception/tagtext.py`) matches the client's own letter pictures,
cut from real tags by `tools/tag_glyphs.py`. The source is 29 tags read by eye, most of them other
players' names, so it is kept out of git (`tests/fixtures/private/tagtext/glyphs.json`, see
`tests/fixtures/README.md`). Each letter's source frame id is in `assets/tag_spacing.json` under `source`. A tag with a letter not listed here is never given as a name. Its `letters` show `?` for that
run, and `why` says "run(s) with no known letters".

Tags use their own font, not the minimap banner's (`nav/banner.py`). Banner letters read none of the tags.

## Letters (46)

| | have | missing |
|---|---|---|
| digits | `1 6 8` | `0 2 3 4 5 7 9` |
| capitals | `A B C D E F G H J K L M N O P S T X Z` | `I Q R U V W Y` |
| lowercase | `a b c d e g h i j k l m n o p r s t u v w x y` | `f q z` |
| marks | `.` (from the NPC tag "Mr. Oh") | everything else |

There is one picture per letter (a bitmap font with no antialiasing).

A capital `I` has not been seen yet. If it is one column like `l`, it reads as `l`; compare names with
`tagtext.canon`. A name with a capital I and the same name with an l can't be told apart from the picture.

## Spacing (`assets/tag_spacing.json`)

- **Bearings.** The gap between letters in two runs is the right bearing of the first plus the left
  bearing of the second. All 205 gaps in the source fit exactly.
- **Pinned bearings.** A letter is pinned when it sits in a group with a letter whose box margin was
  measured at a tag's end. Then its gap and box edges are checked to the column.
  - Left margin measured: `8 A C D F K L M O P S T Z e k n w x`.
  - Right margin measured: `8 a e h i l n o r t w x y`.
- **Loose bearings.** `lb:E` and `rb:Z` are linked only to each other. `B G` have no left bearing (each was
  seen only after a space), and `.` has no right bearing (seen only before a space). These get a column of
  slack either way.
- **Space.** A space is 3 columns.

## Not read yet

- **Mob level boxes** (`Lv. 15`): a smaller font in their own box. They read as unknown runs. The mob's
  name beside them is read: Bubbling, Slime, Green Mushroom.
- **Yellow NPC tags**: read when given a box, for example Estelle. `tags.find_tags` doesn't return
  yellow tags, because it looks for unsaturated text.

## Adding letters

1. Cut a crop of a tag that shows the letter on a lossless 1366x768 frame at 1:1. Add it to
   `tests/fixtures/tagtext/` and its `labels.json`, with its `find_tags` box. If the crop shows another
   player's name, add it to `tests/fixtures/private/tagtext/` instead.
2. Add its runs to `tests/fixtures/private/tagtext/glyphs.json`. To see the runs, run `python tools/tag_glyphs.py --show <crop>`.
3. Run `python tools/tag_glyphs.py`. It stops if any source tag misreads or any gap doesn't fit.
4. Run `python tools/tag_eval.py`. It must report 0 wrong.
