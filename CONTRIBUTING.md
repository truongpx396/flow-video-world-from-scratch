# How to contribute

Thank you for helping. You can fix one sentence, share a number from your computer, or write a whole chapter. You do not need permission to start with something small.

| You want to | Do this |
|---|---|
| Tell us that something is unclear | Answer the [feedback questions](docs/feedback.md) |
| Fix a mistake, a link, or a sentence | [Send a small fix](#send-a-small-fix) |
| Share a report card or a measured result | [Share what you measured](#share-what-you-measured) |
| Improve or add a chapter | [Write a chapter](#write-a-chapter) |

## Set up

You need [uv](https://docs.astral.sh/uv/) and `git`. Make your own copy of the project with the Fork button on GitHub. Then download your copy, and run this in its folder:

```bash
uv sync
git switch -c fix-a-typo
```

The second command starts a branch. That is your own line of changes, and you can give it any name.

## Send a small fix

1. Change the source, not the generated page. For a chapter, the source is `main.py`. The files `README.md`, `main.ipynb`, and `summary.py` next to it are made from it. The notebook `exercises.ipynb` is made from `exercises.py`. So are most files in `flowworld/flow`, `flowworld/models`, `flowworld/train`, and `flowworld/data`. The first line of such a file names its source.
2. Build and check:

   ```bash
   uv run python tools/build_chapters.py
   uv run python tools/build_reference.py
   uv run python tools/check_chapters.py
   uv run ruff check .
   ```

3. Run the tests of the part that you changed, for example `uv run pytest chapters/ch02_flow_points`. The whole set needs a lot of time and memory. GitHub runs it for you on Linux, macOS, and Windows.
4. Commit, push, and open a pull request. The form asks a few questions. Delete the parts that do not fit your change.

If you change code, change a test too. The test must fail without your fix.

## Share what you measured

**A report card.** After the capstone, you can put your card on the [leaderboard](leaderboard/README.md). That page has all steps. A weak card is welcome.

**A result of a chapter.** A number on a chapter page comes only from a file in `results/`, and that file comes only from this command:

```bash
uv run python tools/measure.py ch05 laptop
```

It runs the chapter with 3 seeds and saves the lowest and highest values. It also saves the code version, the settings, the hardware, and the date.

- Commit first. The command refuses to run with unsaved changes, because the result must name the exact code.
- Close other heavy programs. They change the time and the memory.
- Never edit a result by hand, and never leave out a bad seed.
- If the result does not reach the goal on the page, send it anyway. Then we correct the goal in the open.
- The laptop results in this project come from one reference laptop, so that they can be compared. If yours is a different computer, do not replace a file that is already there. Copy your numbers and your hardware into the pull request or an issue instead.

**A speed-up that did not help** is also a result. Tell us about it in the same way.

## Write a chapter

A small change can start with code. A change as large as a chapter starts with words, so that nobody works for weeks in the wrong direction.

1. **Talk first.** Open an issue. Say what a learner can do after the chapter, and which chapters it needs.
2. **Specify, clarify, plan, and list the tasks.** The files are in `specs/001-video-world-curriculum/`. Change `spec.md` first, then `plan.md`, then `tasks.md`. The project uses [Spec Kit](https://github.com/github/spec-kit) for this, but a text editor is enough.
3. **Check your plan against our rules.** They are in the [constitution](.specify/memory/constitution.md). It has ten principles. An exception needs a reason in the table "Complexity Tracking" of `plan.md`. Two principles have no exceptions: prove it correct, and no unmeasured numbers.
4. **Make the folder:**

   ```bash
   uv run python tools/new_chapter.py ch05 video --title "From pictures to video"
   ```

   The command lists everything that is still missing. The [template guide](templates/README.md) explains the next steps, and what made the first chapter clear.
5. **Tests first, then code, then text.** Every model part is compared with PyTorch or with numbers worked out by hand. Every training must be able to memorize one small batch.
6. **Measure.** Use the command from the section above. Until then, the page says "not yet measured".

An unfinished chapter may be merged as a draft. Its tests must pass, and no page for learners may link to it yet.

### Optional bonus sections

A chapter may have bonus sections, for example one that tries a large open model. Three rules keep them out of the way:

- The word **optional** is in the text where the bonus starts.
- The rest of the chapter works without it, and the exercises and the quiz do not ask about it.
- Its scripts are in the folder `bonus/`. If they need more packages, those belong in the group `compare` in `pyproject.toml`.

### When is a chapter done?

All seven points must be true before a release:

1. Every part is there, and the checks for readable and accessible pages pass.
2. The tests and the quick run pass on Linux, macOS, and Windows. If the chapter trains something, that includes the test with one small batch.
3. The notebooks, the page, and the script match the source.
4. All needed results are measured, and none says "not yet measured".
5. The failure gallery, the efficiency ledger, the patterns, and the glossary are up to date.
6. All licenses are recorded. All links work, and they lead only to released chapters.
7. The [changelog](CHANGELOG.md) has a new line, and `last_checked` has the date of your last check.

The project owner reads the chapter and releases it.

## Licenses

- Your code will be under [Apache-2.0](LICENSE). Your text and pictures will be under [CC BY 4.0](LICENSE-text). Send only work that you may give away in this way.
- Do you adapt code from another project? Its license must allow that. Name the project, its license, and your changes at the top of the file, and add the project to our [credits](NOTICE).
- Code without a license, or only for non-commercial use, may be linked and explained. It may not be copied.
- A model or dataset from others needs an entry with its license and its limits. Models go in `flowworld/components.toml`, and datasets get a card in `data/cards/`.

## Two promises to learners

- **Honest numbers.** We never guess a result. Numbers from other people have a source, and they stay apart from ours.
- **No real people.** Examples do not imitate the face or voice of a real person. See [responsible use](docs/responsible_use.md).
