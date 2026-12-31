<!-- Delete every part that does not fit your change. For a typo, the first two parts are enough. -->

## What changes for a learner?

<!-- One or two sentences. -->

## How did you check it?

<!-- The commands that you ran, and what they showed. Say openly what you did not run. -->

- [ ] `uv run python tools/build_chapters.py --check` and `uv run python tools/build_reference.py --check` pass
- [ ] `uv run python tools/check_chapters.py` and `uv run ruff check .` pass
- [ ] The tests of the changed part pass

## The rules of this project

The numbers are the principles in the [constitution](https://github.com/truongpx396/flow-video-world-from-scratch/blob/main/.specify/memory/constitution.md).

- [ ] **I. Clear first.** The idea and a picture come before the formula and the code. New words are explained and in the glossary
- [ ] **II. See it early.** There is something to watch, play, or hear, and a bug to try on purpose
- [ ] **III. Honest from scratch.** The main path is written by hand. Every part trained by others is named, with its license
- [ ] **IV. Runs small.** The quick run takes less than 10 minutes on a laptop without a graphics card
- [ ] **V. Proven correct.** Each new part has a test against PyTorch or known values. *No exceptions*
- [ ] **VI. Measured, then optimized.** Each speed-up is compared with the simple version, also if it did not help
- [ ] **VII. No unmeasured numbers.** Each number comes from `results/` or names its outside source. *No exceptions*
- [ ] **VIII. Repeatable.** Seeds and settings are recorded, and long runs can continue after a stop
- [ ] **IX. Simple.** One source for each page, no copied code, and a reason in `plan.md` for each new package
- [ ] **X. Finished slices.** No page for learners links to a chapter that is not released

Exceptions, with a line in "Complexity Tracking" of `plan.md`: none

## If a chapter should be released

- [ ] All seven points under "When is a chapter done?" in [CONTRIBUTING.md](https://github.com/truongpx396/flow-video-world-from-scratch/blob/main/CONTRIBUTING.md#when-is-a-chapter-done) are true

## Licenses

- [ ] My code may be used under Apache-2.0, and my text and pictures under CC BY 4.0
- [ ] Work from others is allowed by its license, and is named in the file and in `NOTICE`
