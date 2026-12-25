# Changelog

All notable changes to the course and its library are listed here. The newest are at the top.

## Unreleased

### Added

- An installable, empty project: the `flowworld` package and command, with pinned packages.
- Automatic checks on Linux, macOS, and Windows for every change.
- Licenses: Apache-2.0 for code, and CC BY 4.0 for text and images.
- The Practice World, level 1: one moving object with exact answers, and scores that are tested on real and broken clips.
- Settings, run folders, checkpoints that resume exactly, and checked result files.
- Tools that build every view of a chapter from one source, and name what is missing.
- Shared pages: roadmap, conventions, glossary, patterns, responsible use, and feedback questions.
- Appendix A (framework primer) and appendix B (math refresher), as drafts.
- Weekly checks of all links and smoke runs.
- Chapter 02 (flow matching on 2D points), the pilot, as a draft. Its library parts are `flowworld/flow/paths.py`, `flowworld/models/point_mlp.py`, and `flowworld/train/loop.py`.
- `templates/chapter/`: a template made from the approved pilot, with a guide in `templates/README.md`.
- Chapter pages show their reading time, the date of the last check, and a quiz with folded answers.
- A test that runs every code cell of every chapter and compares it with its expected output.
- `tools/measure.py`: measures a chapter with several seeds and saves the ranges.
- Fix: the scores of the Practice World ignore a haze that nobody can see. Before, a perfect clip with a haze of 1 out of 255 scored 0.27 for `shape` instead of 1.
- Fix: the model of the trials starts with small label and action numbers. Before, it learned almost nothing in its first steps.
- Trials can pause and continue in another session, with the same result as without a pause.
- Chapters 01 (just enough deep learning), 03 (from points to pictures), 04 (the transformer), 05 (from pictures to video), and 06 (measuring), as drafts. They are not measured yet.
- Fix: the page of chapter 06 promised exact numbers that differ between computers. It now checks statements that hold everywhere.
- `flowworld/world/batches.py`: labeled batches of pictures and clips, and a way to save them as an animation. New scores in `flowworld/world/scores.py`: does a picture or clip show what was asked for?
- `notebooks/cloud_start.ipynb` and `tools/cloud.py`: run the trials, chapter 02, or the tests on a free cloud GPU, and keep the results.
