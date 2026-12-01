# Test fixtures

## Other players' names stay out of git

This fork is public. A crop that shows another player's in-game name, even in part, goes in
`tests/fixtures/private/`, which is gitignored. Its label file (the names, read by eye) goes there too.
Crops that name only our character (Kagai), our pet (Brown Puppy), NPCs or monsters stay public.
So do the letter pictures cut from tags (`assets/tag_glyphs.npz`, `assets/tag_spacing.json`); their sources
are recorded as frame ids, never as names.

| folder | holds | in git |
|---|---|---|
| `tagtext/` | 122 tag crops and `labels.json`: our name, our pet's, NPCs, monsters | yes |
| `private/tagtext/` | 78 tag crops and `labels.json` with other players' names; `glyphs.json`, the source `tools/tag_glyphs.py` cuts the letters from | no |
| `private/kagai/` | crops for `tests/test_self_pet.py` that show other players' names | no |

Without `private/`:
- The tests that need it skip. The public tests (rendered tags and public crops) still cover the reader.
- `tools/tag_eval.py` reports the public crops only.
- `tools/tag_glyphs.py` can't rebuild the letters, but the shipped ones are used as they are.

## Restoring `private/` on a machine

The folder was made in the session that built the tag reader. Two copies are kept off git:

- that session's worktree: `.claude/worktrees/observation-unknowns-d00034/tests/fixtures/private/`
- the side-session notes folder:
  `~/Library/Application Support/Claude/side-session-notes/local_5e7b751e-afa3-43a2-b2a6-2dec5ad9de2c/private-fixtures/`

Copy either into `tests/fixtures/private/` of a checkout. For example:

```bash
cp -R ~/"Library/Application Support/Claude/side-session-notes/local_5e7b751e-afa3-43a2-b2a6-2dec5ad9de2c/private-fixtures" tests/fixtures/private
```

The crops are cut from msc-trainer's lossless session 2026-11-28 and live snaps. Each label's `source`
and `origin` say exactly where, so they can be cut again from those frames if both copies are lost.
The names themselves were read by eye; to rebuild the labels, read them again.
