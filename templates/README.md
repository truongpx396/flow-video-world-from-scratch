# Start a new chapter

This template has the structure, tone, and depth of the pilot, [chapter 02](../chapters/ch02_flow_points/README.md). Read the pilot first. When in doubt, do what it does.

1. Make the folder. Use your own number, short name, and title:

   ```bash
   uv run python tools/new_chapter.py ch05 video --title "From pictures to video"
   ```

   The command copies `templates/chapter`, fills in the names, builds the page, and lists everything that is still missing.
2. Write the tests first. Then replace each `TODO` and the small example, which only doubles a number.
3. Build and check as often as you like. The second command shows the list again:

   ```bash
   uv run python tools/build_chapters.py
   uv run python tools/check_chapters.py
   ```

4. Make the pictures with the chapter's own code, as `media/make_media.py` of the pilot does.
5. Commit, then measure with `uv run python tools/measure.py ch05 laptop`, and the same with `smoke`. Build again, and set `status = "ready"`.
6. Open a pull request. [CONTRIBUTING.md](../CONTRIBUTING.md) explains the way there.

## What made the pilot clear

- **One example for everything.** The numbers 2 and 6 return in every section, so nothing new must be learned twice.
- **By hand before code.** Each formula is first worked out with numbers that fit in your head. The test then checks the same numbers.
- **A picture for the hardest idea.** If readers can misunderstand only one thing, draw that thing.
- **Say what may be skipped.** Helpers for drawing or data are not the lesson, and the text says so.
- **Let readers guess first.** Ask before the surprising result, not after it.
- **Only true sentences.** Every claim about speed or quality was tried out first. If it was not, leave it out.
