# Contract: Commands

One command, `flowworld`, with few subcommands. Chapters are run directly, so learners always see the code they run:

```bash
python chapters/ch05_video/summary.py --config chapters/ch05_video/configs/laptop.toml train.steps=500
```

## Learner commands

| Command | Purpose | Slice |
|---|---|---|
| `flowworld doctor [--device NAME]` | Check the machine, suggest a track, and say plainly what will not run here. Exit code 3 means that a small test calculation gave a wrong answer | 1 |
| `flowworld clip [COLOR SHAPE] [--steps N] [--seed N] [--device NAME] [--no-open]` | Generate the first clip with the model bundled in the repository, save it in `runs/clips/`, and open it. Works offline, and uses the processor unless told otherwise | 1 |
| `flowworld world [--features LIST] [--seed N] [--no-open]` | Save and describe a Practice World clip. Without a list, one bouncing object. With `sound`, it is a movie (MP4), otherwise a GIF | 1 |
| `flowworld score RUN_OR_CLIP` | Print scores next to the expected range. A run is compared with our result for exactly the same settings, or it says "not yet measured". A clip is a GIF with one object, and is compared with real clips | 1 |
| `flowworld fetch ID` | Download a checkpoint and verify its checksum | 2 |
| `flowworld ledger [--config {laptop,smoke}] [--resume] [--save]` | Measure each efficiency technique on this machine. `--save` is for authors and writes to `results/` | 2 |
| `flowworld play [CHECKPOINT] [--host HOST] [--port N] [--fps N] [--no-browser]` | Open the live world in a browser ([live-demo.md](./live-demo.md)). `CHECKPOINT` is a run folder or a file. Without it, the real Practice World opens | 3 |
| `flowworld capstone --tier {smoke,laptop,baseline,pro} [--resume] [--predict] [--usd-per-hour PRICE]` | Run or resume the full path. `--predict` only says what the training will take. `--usd-per-hour` adds the cost of a rented machine. Exit code 3 means that the world is ready, but its report card misses a rule. `pro` prints "coming" and stops until that tier is released (FR-051) | 4 |
| `flowworld plan --hours H --gpu {NAME,this} [--usd-per-hour PRICE] [--weights N] [--frames N] [--patches N] [--share S] [--tokens-per-weight N]` | Turn a budget into a model size, data size, time, and cost, and show every assumption. `--gpu this` measures this machine. `--weights` asks for the nearest size in our list, and the command refuses it if the time is too short. `--share` is the reached part of the speed on paper | 5 |

## Behavior shared by every run

- Prints hardware, settings file, seed, and expected time, memory, download size, and cost **before** starting.
- Settings can be changed with `section.key=value`. An unknown key stops the run and suggests the closest match.
- `--device {auto,cpu,cuda,mps}`. `auto` picks CUDA, then Apple graphics, then CPU.
- Never overwrites an earlier run: a second run with the same name goes to `<name>-2`.
- Writes to `runs/<name>/`: `settings.json`, `log.jsonl`, `samples/`, `checkpoints/`, `result.json`.
- Saves samples at regular intervals, and resumes with `--resume`.
- Exit codes: `0` success, `1` failure, `2` bad settings, `3` a check failed, `4` out of memory (prints what to reduce, in order).

## Contributor commands

| Command | Purpose | Slice |
|---|---|---|
| `notebooks/cloud_start.ipynb`, which calls `cloud.run(JOB)` in `tools/cloud.py` | Run trials, the quick or the long run of a chapter, or the tests on Colab or Kaggle. Save the results, and continue unfinished runs | 1 |
| `python tools/build_chapters.py [--check]` | Build notebooks with their menu, pages, scripts, and library files. `--check` fails on any difference | 1 |
| `python tools/new_chapter.py CHAPTER SLUG [--title TITLE]` | Start a chapter from the template, build it, and list what is still missing. It never writes over existing files | 1 |
| `python tools/measure.py CHAPTER CONFIG [--seeds N ...]` | Run a chapter with 3 seeds and save the ranges in `results/`. It refuses uncommitted code, and laptop runs on a computer that is already too full | 1 |
| `python tools/measure_cloud.py --name NAME --out FOLDER [--hours H] [--earlier FOLDER] CHAPTER...` | Measure chapters with 3 seeds on a cloud machine, one training per graphics card. It only starts what fits into the time, and a later session skips what is done. It also runs the trials: `trials`, `t1-split`, `t1-full`, `t6-whole`, and `t6-causal` | 1 |
| `python tools/check_chapters.py [--strict]` | Check chapter parts, readability, links, and licenses. Also checks the text and links of appendices, `docs/`, `README.md`, and `CONTRIBUTING.md`. Gaps in drafts are listed, and fail only with `--strict` | 1 |
| `python tools/check_leaderboard.py [--check]` | Check all shared report cards, and write one table per tier into `leaderboard/README.md` | 4 |
| `python tools/build_reference.py [--check]` | Build the targets page, failure gallery, ledger, and time plan from chapters, result files, and failure files. The front page gets a short time table | 1 |
