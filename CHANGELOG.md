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
- Chapters 07 (compress the video first), 08 (train faster), 09 (clean your data), and 10 (tell the model what to show), as drafts. They are not measured yet.
- The Practice World, level 2: rooms with two or three objects that bounce off each other, and a `prompt` score that compares a clip with its caption.
- `flowworld ledger`: tests each efficiency technique on your own computer. [docs/ledger.md](docs/ledger.md) will show our results.
- `flowworld fetch`: downloads a published file and checks that it is the right one. Nothing is published yet.
- Optional comparisons with open models. `uv sync --group compare` installs what they need. Each part is listed in `flowworld/components.toml` with its version, license, and limits.
- A data card for CoinRun, and a tool that makes a small sample of it without trusting the original files.
- Decision guides, six more patterns, appendix E (hardware and cost), and appendix H (license guide). Both appendices are drafts.
- Code for trials T2 and T3. The trials have not been run yet.
- Fix: the fast attention of chapter 04 was not fast for videos. With 5 dimensions, PyTorch silently uses its slow way. A test now fails if this happens again.
- Chapters 11 (one frame after the other), 12 (press a button), and 13 (worlds that last), as drafts. They are not measured yet. After a training run, chapter 12 lets you play in the terminal.
- The Practice World, levels 3 and 4: a wall that hides objects, and a white ball that follows your buttons. New scores: `action`, `memory`, and `drift`.
- A decision guide (whole clip or step by step?) and a pattern (prove that nothing leaks from the future).
- Chapter 14 (few steps, fast worlds), as a draft. It is not measured yet. It trains three fast copies of a slow world: with a teacher, on their own outputs, and as a shortcut model.
- `uv run flowworld play`: steer a world in your browser. Without a trained model, it opens the real Practice World.
- New scores: `variety` and `travel`. They show when a fast model always makes the same video.
- A decision guide: how to need fewer steps. It has no measured numbers yet.
- Chapters 15 (make sound) and 16 (sound that fits the picture), as drafts. They are not measured yet. Chapter 16 trains two designs: two linked streams, and one shared stream.
- The Practice World, level 5: each impact makes a tone. The shape gives the pitch, and the speed gives the loudness. New scores: `sync_ms`, the timing error, and `pitch` and `clean` for single tones.
- `save_movie`: saves a clip with its sound as an MP4 file.
- `uv run flowworld play` plays the sound of the real Practice World, and shows a mark at each impact.
- An optional comparison with an open sound codec, the Descript Audio Codec.
- A decision guide: how to add sound to a video model. It has no measured numbers yet.
- Code for trial T7, a tiny version of the whole capstone, and the plan of trial T9. Neither has an official result yet.
- Chapter 21 (capstone, the whole world in one command), as a draft. It is not measured yet. It joins the playable world and the sound into one model, and makes both fast together.
- `uv run flowworld capstone --tier smoke`, `laptop`, or `baseline`: builds a playable world with sound from zero, in seven stages. It can stop and go on, and it notices if a file is out of date. The `pro` tier only says that it is coming.
- Report cards with scores, speed, time, memory, and cost, and a [leaderboard](leaderboard/README.md) for each tier. There are no cards yet.
- `uv run flowworld play` can open a trained world with sound.
- Fix: trial T7 gave each frame the sound after it, which depends on a button that nobody has pressed yet. Now each frame gets the sound before it.
- Fix: `motion` excused a clip in which an object jumps far near the wall. Now only small doubts are excused.
- Fix: an impact of your ball at the exact end of a frame could get lost. Pictures do not change.
- Chapters 17 (think in budgets), 18 (many graphics cards, one model), 19 (teach a finished model something new), and 20 (smaller, faster, and out of the door), as drafts. They are not measured yet. The scaling of chapter 18 on two graphics cards is not measured either.
- `uv run flowworld plan --hours 24 --gpu rtx4090`: turns a budget into a model size, a data size, a time, and a cost. It shows every assumption, and refuses a budget that cannot work.
- New library parts: experts, window attention, training with several workers, small add-on tables (LoRA), tuning with pairs, smaller number formats, and a step cache.
- A decision guide: build a model from scratch, or tune a finished one? Two more patterns: a second score that the training does not see, and a comparison with the simplest way.
- Code for trial T10, small checks of these techniques. It has no official result yet.
- Appendix C: a map of open production models. It shows where each idea of the course lives in real code, and which weights you may use.
- Appendix G: a recipe that fine-tunes the open model Wan 2.1 on one graphics card, and turns it into a world that looks only back and listens to buttons. It is marked as coming: nobody has done a complete run yet.
- All boxes "In real models" were checked against the code that they link to. One was out of date: OmniForcing now makes its model causal first.
- New in the license list: the weights of LingBot-World version 2 are for non-commercial use only.
- The optional packages now include `accelerate`. Diffusers needs it to load Wan 2.1 with 16 bits.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to send a fix, share a result, or write a chapter. Each pull request now starts with a form that asks about the rules of the project.
- `tools/new_chapter.py`: starts a chapter from the template with one command, and lists what is still missing. The list now names each unfinished part of a chapter, not only the file.
- Fix: the arrow buttons of the live demo did nothing when they were used with the Enter key or a screen reader. Now they work. The page also tells a screen reader which button is pressed, and does not read the same text twice.
- [docs/feedback_log.md](docs/feedback_log.md): our goals next to the answers of learners. There are no answers yet, so every goal says "not yet measured".
- The plan of the pro tier, and a score that reads the buttons back from videos of a recorded game. Both are **not released**: `--tier pro` still only says that it is coming.
- The network for the score `fvd` of the pro tier is chosen: I3D, with an Apache-2.0 license. Its use is not built yet.
- A test that the handbook has all ten patterns and all six decision guides of the spec.
- Chapter 00 (setup and your first generated clip), as a draft. It is not measured yet.
- `uv run flowworld clip`: makes a clip with a small model that comes with the course, without internet. The model comes from a short run of chapter 05, with a tenth of the planned training steps, so some objects still jump or fade. The full run will replace it.
- `uv run flowworld doctor`: looks at the computer, suggests a track, and says what will not run there.
- `uv run flowworld world` saves a clip of the Practice World with all its facts. `uv run flowworld score` shows the scores of a run or a clip, next to what we expect.
- Fix: on Windows computers with some Intel processors, chapter 08 stopped with "Illegal instruction". The course now switches off the processor commands that cause it (AMX).
- All notebooks have a menu of the whole course, and links to the chapter before and after. On Colab and Kaggle, a setup cell downloads the course, and the pictures appear. Before, a chapter notebook stopped there at its first import.
- `exercises.ipynb`: the exercises of each chapter as a notebook, made from `exercises.py`.

### Quickstart check, 2026-12-31

We went through the 19 checks of the quickstart guide, mostly on a clean copy of the project, on an Apple M4 Pro. These are the differences:

- **Checks 1 and 2 failed on that day.** The commands `flowworld doctor` and `flowworld clip` did not exist yet. Since 2027-01-01 they do, and both work on a clean copy without internet. The 30 minutes from clone to clip are not measured, because our packages were already downloaded.
- **Checks 3, 4, 10, 17, 18, and 19 pass.** For the pro tier and appendix G, the right answer is still "coming".
- **Check 14 passes** in the automatic checks on Linux, macOS, and Windows. We did not repeat it by hand.
- **Check 12 passes in part.** The demo reacts to keys with 10 frames per second. But this was the real Practice World, not a trained model.
- **Checks 5, 6, 7, 8, 9, 11, 13, 15, and 16 were not tried.** Most of them need long training runs or a rented graphics card.

### Walk through the course on Google Colab, 2027-01-01

We went through chapters 00 to 21 on a free Colab machine with 2 processors, 13 GB of memory, and no graphics card.

- **All 22 pages** give the output that they promise, and **all 22 quick runs** end without an error. The pages also run as notebooks in Jupyter.
- We compared the pictures with the ones in the book by eye. One chart had another scale, in chapter 13.
- **Fixed:** the cloud notebook installed an old version of the course. Its jobs for chapter 02 and for the tests could not draw on Colab. It had no jobs for the other chapters.
- **Fixed:** on Linux, `flowworld doctor` showed `x86_64` instead of the name of the processor. The course needs about 6 GB of disk space there, not 5 GB.
- **Clearer:** in 11 chapters, the quick run ends in noise, blurry spots, or near silence. The pages now say that this is normal.
- **Not tried:** anything on an NVIDIA graphics card, the long runs, and the step that connects Google Drive. Kaggle refused a graphics card to our new account.

### How much time does the course take? 2027-01-02

- **New:** the page [Time plan](docs/time_plan.md) shows your own time and the time of a free T4 card for each chapter. The front page has a short version for each part. Your own time is a guess until learners tell us theirs. A tool builds both from the chapters and the results, so a measured time replaces its estimate by itself.

### First long runs on a graphics card, 2027-01-01

- **Measured:** the long runs of chapters 02, 03, 04, 06, 07, 15, 17, 18, 19, and 20, with 3 seeds each, on free Tesla T4 cards at Kaggle. The results are in `results/` and on the page [Expected results](docs/targets.md). The chapters stay drafts, because they promise numbers of a laptop.
- **Trials:** the early passes of T4 and of one method of T5 met their bars. T6, sound that matches the picture, missed its bar. [trials/README.md](trials/README.md#status) has the numbers.
- **Not as hoped:** chapters 19 and 20 start from a weak model, and two tricks did not help. [docs/hardware_notes.md](docs/hardware_notes.md#what-do-the-scores-say) lists them.
- **New:** `tools/measure_cloud.py` measures many chapters in one cloud session, with one training per card.

### First test on an NVIDIA graphics card, 2027-01-01

- **Checked:** on two free Tesla T4 cards at Kaggle, the quick runs of chapters 00 to 21 work, and their pages print what they promise. A stopped long run of chapter 05 continued there. [docs/hardware_notes.md](docs/hardware_notes.md) has the details, and an estimate of the time of each long run.
- **Checked:** the long run of chapter 18 on two real graphics cards. They reached 82% of a perfect speed-up, in one run.
- **Fixed:** trial T1 stopped with an error at its first score, on every computer. So the job `quick check` failed too.
- **Fixed:** if a command of a cloud job breaks, the last lines now say `FAILED`, and name the command.
- **Changed:** chapter 09 says what it does while it makes its videos. Before, it printed nothing for up to 15 minutes.
- **Changed:** the cloud notebook explains when Kaggle keeps your results.

### Long runs on a free cloud GPU, 2027-01-01

- **New:** the cloud notebook has a job for the long run of each chapter from 02 to 21, such as `chapter 05 long`. It copies the run to your storage every 5 minutes. In the next session, the same job goes on from there.
- **New:** the notebook explains how to make the most of free GPU time.
- **Fixed:** chapter 09 could not continue a stopped run, and it ignored `run.max_hours`.
- **Fixed:** a run could start from zero again, or not start at all, if the computer stopped in the middle of a save.
- **New:** `python -m flowworld` does the same as the command `flowworld`.
- **Checked:** we stopped the quick run of each chapter from 02 to 20 halfway, without a warning, and then continued it. All scores were the same as without a stop, except for measured times. Chapters 07, 09, and 19 and the capstone also ran through the cloud job. Three of these four were cut off twice, and we deleted the work folder after each session. One score of chapter 07 changed a little there (2.178 instead of 2.183). Its first session ended before the first save of the training, so the training started again with other random numbers.
- **Checked on a real Google Drive:** we trained chapter 05 on a free Colab machine and deleted the machine in the middle of the training. A new, empty machine brought the run back from Google Drive, and continued at the last save, step 1604. None of our files were in the trash.
- **Not tried:** the long runs from start to end.
