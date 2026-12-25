# Start a new chapter

This template has the structure, tone, and depth of the pilot, [chapter 02](../chapters/ch02_flow_points/README.md). Read the pilot first. When in doubt, do what it does.

1. Copy the folder `templates/chapter` to `chapters/ch05_video`, with your own number and short name.
2. In all files of the copy, replace `chNN` with `ch05`, and `my_topic` with `video`.
3. Run `uv run python tools/build_chapters.py`, then `uv run python tools/check_chapters.py`. The second command lists everything that is still missing.
4. Write the tests first. Then replace each `TODO` and the small example, which only doubles a number.
5. Make the pictures with the chapter's own code, as `media/make_media.py` of the pilot does.
6. Commit, then measure with `uv run python tools/measure.py ch05 laptop`. Build again, and set `status = "ready"`.

## What made the pilot clear

- **One example for everything.** The numbers 2 and 6 return in every section, so nothing new must be learned twice.
- **By hand before code.** Each formula is first worked out with numbers that fit in your head. The test then checks the same numbers.
- **A picture for the hardest idea.** If readers can misunderstand only one thing, draw that thing.
- **Say what may be skipped.** Helpers for drawing or data are not the lesson, and the text says so.
- **Let readers guess first.** Ask before the surprising result, not after it.
- **Only true sentences.** Every claim about speed or quality was tried out first. If it was not, leave it out.
