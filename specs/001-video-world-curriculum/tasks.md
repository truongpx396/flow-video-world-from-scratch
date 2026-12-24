# Tasks: Flow-Video-World-from-Scratch Learning Curriculum

**Input**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [contracts/](./contracts/), [quickstart.md](./quickstart.md)

**Tests**: required by constitution Principle V. Write them first and watch them fail.

**Organization**: one phase per user story. Stories follow the release slices.

| Release slice | Phases |
|---|---|
| 1 (MVP) | 1, 2, 3 |
| 2 | 4 |
| 3 | 5, 6 |
| 4 | 7, 8 |
| 5 | 9, 10 |
| Any time after slice 1 | 11 |

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: can run at the same time as neighboring tasks, once earlier tasks it names are done
- **[US1]** to **[US9]**: the user story it serves
- **OWNER**: the project owner must decide, approve, publish, or pay. An assistant prepares the work and then stops
- "Trial T1" to "trial T9" are the experiments in plan.md. They are not task numbers

## How chapter tasks work

Most chapters have four tasks, done in this order. Rules are in [chapter-anatomy.md](./contracts/chapter-anatomy.md).

1. **Tests**: write the test files that chapter-anatomy.md requires, including `test_smoke.py`.
2. **Build**: write the concept sections and code in `main.py`, each concept in the FR-009 order. Add `chapter.toml` and `configs/`. Run `tools/build_chapters.py`, and make the tests pass.
3. **Remaining parts**: summary and analogy, preview and diagram, "Break it on purpose" with `failures.toml`, common problems, "In real models", scale-up path, recap, quiz, exercises, solutions, links, and text descriptions. Add new terms to `docs/glossary.md`.
4. **Measure**: confirm the smoke run ends within 10 minutes on a CPU (FR-027). Then run on the reference laptop with 3 seeds. Each run takes at most 3 hours, or 10 for a milestone chapter, and stays under 16 GB of total memory use. Save the result file. Run every check, then set the status to `ready`.

A chapter is `ready` only when the constitution's Definition of Done holds. If a run misses its target, correct the target openly. Never hide the result.

Every release task also confirms SC-010 to SC-014: all chapter parts, quick runs, measured results, links, and licenses. It then measures SC-002 and SC-003 through the feedback form.

---

## Phase 1: Setup

**Purpose**: an installable, empty project that passes its own checks.

- [ ] T001 Install `uv` if missing (it was not on the reference laptop on 2026-12-24), then create `pyproject.toml` (Python 3.12, package and command `flowworld`, core packages from plan.md Technical Context, a `dev` group with pytest, Ruff, and Jupytext) and commit `uv.lock`
- [ ] T002 [P] Create the slice 1 folders from plan.md Project Structure with short `__init__.py` files in `flowworld/core/`, `flowworld/world/`, `flowworld/cli/`, `flowworld/flow/`, `flowworld/models/`, and `flowworld/train/`
- [ ] T003 [P] Configure Ruff and the pytest markers `gpu`, `network`, and `slow` in `pyproject.toml` and `tests/conftest.py`. Fix all random seeds in `tests/conftest.py`
- [ ] T004 [P] Add `LICENSE-text` (CC BY 4.0 for text and images), `NOTICE` (credit for tools adapted from Omni-from-Scratch, Apache-2.0), and `CHANGELOG.md` (FR-061, FR-063)
- [ ] T005 Add `.github/workflows/checks.yml`: run the five commands under "Every change" in quickstart.md on Linux, macOS, and Windows for each change. Skip a command whose tool does not exist yet, and say so in the log (FR-055)

**Checkpoint**: `uv sync` and `uv run pytest` work on a clean copy.

---

## Phase 2: Foundation and first trials

**Purpose**: everything the first chapter needs, and evidence that the shared model can work. **This phase blocks every user story** (FR-060, Principle X).

### 2A. Runs and settings

- [ ] T006 [P] Write failing tests in `tests/core/test_config.py`: unknown key stops with a suggestion, `extends` works one level only, `section.key=value` changes work, `run.seed` is required ([config.md](./contracts/config.md))
- [ ] T007 Implement settings loading in `flowworld/core/config.py` until T006 passes (FR-033)
- [ ] T008 [P] Write failing tests in `tests/core/test_run.py`: the run folder has every file listed in [cli.md](./contracts/cli.md), a stopped run resumes with identical results, and exit codes match
- [ ] T009 [P] Implement device choice, fastest-precision lookup, and peak memory measurement (total memory in use, including the system) in `flowworld/core/device.py`
- [ ] T010 [P] Implement the estimate printed before each run (time, memory, download, cost) in `flowworld/core/estimate.py` (FR-030)
- [ ] T011 [P] Implement safetensors checkpoints that store settings and data identity in `flowworld/core/checkpoint.py`
- [ ] T012 Implement run folders, logs, regular samples, time limit, and `--resume` in `flowworld/core/run.py` until T008 passes (FR-029)
- [ ] T013 Implement reading, writing, and checking of result files in `flowworld/core/results.py`, with tests in `tests/core/test_results.py`. Reference results need at least 3 seeds ([results-and-checkpoints.md](./contracts/results-and-checkpoints.md), FR-031, FR-032)

### 2B. Practice World, level 1

- [ ] T014 [P] Write failing tests in `tests/world/test_level1.py`: same seed gives the same clip, true positions match the drawn pixels, wall bounces are exact, and field shapes match [practice-world.md](./contracts/practice-world.md) (FR-022, FR-024)
- [ ] T015 [P] Choose the object colors in `flowworld/world/colors.py`. Add `tests/world/test_colors.py`, which simulates common kinds of color blindness and checks every pair stays distinct (FR-065)
- [ ] T016 Implement the clip record and level 1 in `flowworld/world/clip.py` and `flowworld/world/render.py` until T014 passes
- [ ] T017 Write failing tests in `tests/world/test_scores.py`: real clips score at least 0.99, and each broken clip fails its matching score. Add the broken-clip makers for frozen, melting, wrong-color, and teleporting clips in `flowworld/world/broken.py`
- [ ] T018 Implement `shape`, `steady`, `motion`, and `speed_ratio` in `flowworld/world/scores.py` until T017 passes (FR-025)

### 2C. Trials that could change the shared model

Trial code stays in `trials/` and never moves into chapters unchanged. Run these on a quiet machine. Another program can spoil the timing, as it did in the first attempt.

- [ ] T019 Implement the trial record check in `tools/records.py`, with tests in `tests/tools/test_trial_record.py`: `data-model.md` `Trial.question`, `Trial.pass_bar`, `Trial.fallback`, `Trial.blocks`, `Trial.outcome`, and `Trial.result`
- [ ] T020 Write `trial.toml` for the four trials **before any run**, using the bars in plan.md: `trials/t01_base_video/`, `trials/t04_actions/`, `trials/t05_few_steps/`, and `trials/t06_sound/`. For the last three, add a smaller bar for the early pass
- [ ] T021 Run trial T1 in `trials/t01_base_video/`: split and full attention on level 1, up to 10 hours each. Save scores, sample clips, time, and total memory use in `results/`. Update research.md with the outcome
- [ ] T022 Run the early pass of trial T4 in `trials/t04_actions/`: a tiny causal model with four arrow actions, using a small throwaway world feature (depends on T021)
- [ ] T023 Run the early pass of trial T5 in `trials/t05_few_steps/`: one tiny model with each few-step method from research.md D7 (depends on T021)
- [ ] T024 Run the early pass of trial T6 in `trials/t06_sound/`: a tiny two-stream model with impact sounds and a timing check (depends on T021)
- [ ] T025 OWNER: review the four outcomes. If a target was missed, correct `specs/001-video-world-curriculum/spec.md` openly, and update decisions D3, D7, and D8 in `research.md` before any chapter is written (FR-060)

### 2D. Smallest chapter tools

- [ ] T026 [P] Write failing tests with one good and several broken sample chapters in `tests/tools/test_build_chapters.py`, `tests/tools/test_check_chapters.py`, and `tests/tools/fixtures/`
- [ ] T027 Add the chapter record check to `tools/records.py`: `data-model.md` `Chapter.id`, `Chapter.slug`, `Chapter.title`, `Chapter.part`, `Chapter.slice`, `Chapter.status`, `Chapter.goals`, `Chapter.ideas`, `Chapter.needs`, `Chapter.tracks`, `Chapter.milestone`, `Chapter.runs`, `Chapter.exports`, `Chapter.starts_from`, `Chapter.real_model_links`, `Chapter.references`, and `Chapter.last_checked` (FR-001, FR-002)
- [ ] T028 [P] Add the failure record check to `tools/failure_records.py`: `data-model.md` `Failure example.id`, `Failure example.title`, `Failure example.bug`, `Failure example.looks_like`, `Failure example.loss_looks`, `Failure example.caught_by`, and `Failure example.fix`
- [ ] T029 Adapt Omni's builder into `tools/build_chapters.py`: notebook, page, `summary.py`, and library files, the "What changed" box, result placeholders, and `--check`. Enforce `data-model.md` `Library module.Owner`, `Library module.Order`, and `Library module.Change` (FR-010, FR-011)
- [ ] T030 [P] Adapt Omni's text rules into `tools/readability.py`: sentence length, reading time, code cell size, and unexplained terms (FR-005, FR-015, FR-016, FR-018)
- [ ] T031 Adapt Omni's checker into `tools/check_chapters.py`: chapter parts, readability, links, licenses, and accessibility. It must name each missing part (FR-008, FR-021, FR-065). Uses T027, T028, and T030
- [ ] T032 Implement `tools/build_reference.py`, which makes `docs/targets.md` and `docs/failure_gallery.md` from result and failure files. Test it in `tests/tools/test_build_reference.py`

**Checkpoint**: the trials have answers, the scorers are proven, and a sample chapter builds and passes the checks.

---

## Phase 3: User Story 1 - From zero to my own generated video (P1) 🎯 MVP

**Goal**: chapters 00 to 06. A beginner trains, scores, and debugs their own small video model. This is release slice 1.

**Independent test**: quickstart.md checks 1 to 7 pass on the reference laptop, using no later chapter.

### Shared pages for the first chapters

- [ ] T033 [P] [US1] Write `docs/conventions.md`: the fixed direction of time, a translation table for major papers and codebases, shared names, and the shared color list (FR-018, FR-019, FR-065)
- [ ] T034 [P] [US1] Start `docs/glossary.md` with every term used in chapter 02 (FR-016, FR-063)
- [ ] T035 [P] [US1] Start `docs/patterns.md`: `data-model.md` `Pattern.problem`, `Pattern.pattern`, `Pattern.where it is used`, `Pattern.measured benefit`, and `Pattern.when not to use it`. First entries: memorize one small batch, test against a trusted version, change one thing at a time, and look at samples (FR-047, FR-048)

### Chapter 02, the pilot

- [ ] T036 [P] [US1] Write failing tests in `chapters/ch02_flow_points/tests/`: the hand-worked step matches exactly, the target equals `data - noise`, one small batch can be memorized, and the smoke run ends within 10 minutes on a CPU
- [ ] T037 [US1] Build `chapters/ch02_flow_points/main.py` and `configs/`: noise-to-data paths, velocity prediction, training times, Euler steps, and the link to diffusion. Export `flowworld/flow/paths.py`, `flowworld/models/point_mlp.py`, and `flowworld/train/loop.py` (FR-009, FR-035)
- [ ] T038 [US1] Write the remaining parts of `chapters/ch02_flow_points/`: animations of moving points, formulas in words, numbers, and code (FR-017, FR-020), quiz, exercises, and links. Planned bug: flip the sign of the velocity
- [ ] T039 [US1] Run `chapters/ch02_flow_points/configs/laptop.toml` with 3 seeds, save `results/ch02-laptop.json`, and set the chapter to `ready`
- [ ] T040 [US1] OWNER: review and approve the pilot in `chapters/ch02_flow_points/README.md`. No other chapter starts before this (FR-057). Suggested: ask one beginner to read it first
- [ ] T041 [US1] Make `templates/chapter/` from the approved pilot, and confirm that a filled copy passes `tools/check_chapters.py` (FR-056)

### Chapters 01 and 03 to 06

- [ ] T042 [P] [US1] Write failing tests in `chapters/ch01_just_enough/tests/`: hand-made gradients match PyTorch, and a tiny network memorizes one batch
- [ ] T043 [US1] Build `chapters/ch01_just_enough/main.py` and `configs/`: tensors, gradients, the training loop, and only the math needed (FR-034). No library export
- [ ] T044 [US1] Write the remaining parts of `chapters/ch01_just_enough/`. Planned bug: a learning rate that is far too high
- [ ] T045 [US1] Time the runs in `chapters/ch01_just_enough/configs/`, save `results/ch01-smoke.json`, and set the chapter to `ready`
- [ ] T046 [P] [US1] Write failing tests in `chapters/ch03_points_to_pictures/tests/`: samplers agree with a known solution, guidance of 1 changes nothing, and one batch can be memorized
- [ ] T047 [US1] Build `chapters/ch03_points_to_pictures/main.py` and `configs/` on single Practice World frames: a small convolution network, Euler and Heun samplers, and guidance. Export `flowworld/models/conv_net.py`, `flowworld/flow/samplers.py`, and `flowworld/flow/guidance.py` (FR-035)
- [ ] T048 [US1] Write the remaining parts of `chapters/ch03_points_to_pictures/`. Planned bug: guidance set far too high
- [ ] T049 [US1] Run `chapters/ch03_points_to_pictures/configs/laptop.toml` with 3 seeds, save `results/ch03-laptop.json`, and set the chapter to `ready`
- [ ] T050 [P] [US1] Write failing tests in `chapters/ch04_transformer/tests/`: attention matches PyTorch, a block starts as "do nothing", the fast version agrees with the simple one, and one batch can be memorized
- [ ] T051 [US1] Build `chapters/ch04_transformer/main.py` and `configs/`: attention, picture patches, positions, and time conditioning. Export `flowworld/models/attention.py` and `flowworld/models/dit.py` (FR-034, FR-036)
- [ ] T052 [US1] Write the remaining parts of `chapters/ch04_transformer/`. Planned bug: remove the positions, so the pieces land in the wrong places
- [ ] T053 [US1] Run `chapters/ch04_transformer/configs/laptop.toml` with 3 seeds, save `results/ch04-laptop.json`, and set the chapter to `ready`
- [ ] T054 [P] [US1] Write failing tests in `chapters/ch05_video/tests/`: split attention matches a masked full version, positions shift correctly in time, height, and width, and one clip can be memorized
- [ ] T055 [US1] Build `chapters/ch05_video/main.py` and `configs/`: space-time patches, three-axis positions, and full against split attention. Export `flowworld/models/rope.py` and `flowworld/models/video_dit.py` (FR-036)
- [ ] T056 [US1] Write the remaining parts of `chapters/ch05_video/`, milestone 1 (FR-006). Planned bug: remove the positions in time
- [ ] T057 [US1] Run `chapters/ch05_video/configs/laptop.toml` with 3 seeds, up to 10 hours each. Save `results/ch05-laptop.json` and the model, and set the chapter to `ready` (FR-028)
- [ ] T058 [P] [US1] Write failing tests in `chapters/ch06_measure/tests/`: the feature distance is zero for equal sets, and each broken model is caught by its planned score
- [ ] T059 [US1] Build `chapters/ch06_measure/main.py` and `configs/`: known-answer scores, a standard video score and its weaknesses, side-by-side comparison, and honest ranges. Export `flowworld/train/evaluate.py` (FR-045)
- [ ] T060 [US1] Write the remaining parts of `chapters/ch06_measure/` with at least four small broken models, including one that is frozen, and their entries in `failures.toml` (FR-012)
- [ ] T061 [US1] Run `chapters/ch06_measure/configs/laptop.toml` with 3 seeds, save `results/ch06-laptop.json`, and set the chapter to `ready`

### Commands and chapter 00

- [ ] T062 [P] [US1] Write failing tests in `tests/cli/test_slice1.py` for `doctor`, `clip`, `world`, and `score`, including `clip` with the network blocked
- [ ] T063 [US1] Implement those four commands in `flowworld/cli/main.py`, `flowworld/cli/doctor.py`, `flowworld/cli/clip.py`, `flowworld/cli/world.py`, and `flowworld/cli/score.py` until T062 passes
- [ ] T064 [US1] Bundle a small copy of the chapter 05 model in `flowworld/assets/first_clip/`, and list it in `artifacts/manifest.toml` with its result, license, and checksum. Chapter 06 can start from it too (FR-007). Depends on T057
- [ ] T065 [US1] Build and write `chapters/ch00_first_clip/` with its smoke test: setup, choosing a track, and a first clip. Planned bug: one sampling step instead of many. Time it from a clean copy, save `results/ch00-smoke.json`, and set the chapter to `ready`

### Appendices, website, and release

- [ ] T066 [P] [US1] Write appendix A, the framework primer, in `appendices/appA_framework_primer/README.md`
- [ ] T067 [P] [US1] Write appendix B, the math refresher, in `appendices/appB_math_refresher/README.md`
- [ ] T068 [P] [US1] Write appendix D in `appendices/appD_troubleshooting/README.md`: out-of-memory steps in order, exploding training, hardware differences, and a link to the generated `docs/failure_gallery.md` (FR-063)
- [ ] T069 [P] [US1] Complete `docs/glossary.md` for chapters 00 to 06, and add `appendices/appF_glossary/README.md`, which points to it
- [ ] T070 [P] [US1] Write `docs/responsible_use.md` for generated video and sound (FR-064)
- [ ] T071 [P] [US1] Write `README.md` with the one-page visual roadmap, the four tracks, study time, and hardware. Link only to released chapters, and list others as "coming" (FR-002, FR-003, FR-004, FR-058)
- [ ] T072 [US1] Write the questions in `docs/feedback.md` so that they measure SC-001 to SC-004, ask whether the person is a beginner, and do not ask for a name or email. OWNER: create the anonymous online form and give its link (FR-057)
- [ ] T073 [US1] Configure the website in `zensical.toml` and `.github/workflows/site.yml`, and check that sound, video, and text descriptions work. OWNER: turn on GitHub Pages
- [ ] T074 [US1] Add `.github/workflows/weekly.yml`: all smoke runs on three systems, external links, and chapters not checked for 6 months (FR-055, SC-013, SC-014)
- [ ] T075 [US1] OWNER: release slice 1 after quickstart.md checks 1 to 7 pass. Then set chapters 00 to 06 to `released` in their `chapters/*/chapter.toml`, and update `CHANGELOG.md` and `README.md`

**Checkpoint**: the MVP is public. A beginner can finish chapters 00 to 06 alone.

---

## Phase 4: User Story 2 - Make it efficient and controllable (P1)

**Goal**: chapters 07 to 10. The learner compresses video, trains faster, cleans data, and guides clips with text or a picture. This is release slice 2.

**Independent test**: starting from the provided chapter 05 model, quickstart.md checks 8 and 9 pass.

- [ ] T076 [US2] OWNER: review the slice 1 feedback, and record the changes to make in `docs/feedback_log.md`. Fix slice 1 chapters first (FR-057)
- [ ] T077 [P] [US2] Write failing tests in `tests/world/test_level2.py`: collisions keep momentum, exact contact times are recorded, and objects in one clip differ in shape
- [ ] T078 [US2] Add level 2 to `flowworld/world/clip.py` and the `prompt` score to `flowworld/world/scores.py`, with real and broken clips in `tests/world/test_scores.py` (FR-023, FR-025)
- [ ] T079 [US2] Write the bar and run trial T2 in `trials/t02_frame_autoencoder/`: the self-built 64×64 autoencoder
- [ ] T080 [US2] Write the bar and run trial T3 in `trials/t03_prompts/`: short prompts on level 2
- [ ] T081 [US2] OWNER: review T2 and T3, and correct `specs/001-video-world-curriculum/spec.md` openly if a target was missed (FR-060)
- [ ] T082 [P] [US2] Add the reused-part check to `tools/component_records.py` and create `flowworld/components.toml`: `data-model.md` `Reused part.id`, `Reused part.source`, `Reused part.revision`, `Reused part.purpose`, `Reused part.license`, `Reused part.limits`, `Reused part.taught_in`, and `Reused part.scratch_option` (FR-053, FR-061)
- [ ] T083 [P] [US2] Implement checksum-verified downloads in `flowworld/cli/fetch.py`, with tests in `tests/cli/test_fetch.py` for a wrong checksum and a missing file
- [ ] T084 [P] [US2] Write the CoinRun card in `data/cards/coinrun.md`: `data-model.md` `Dataset card.Source`, `Dataset card.revision`, `Dataset card.size`, `Dataset card.license`, `Dataset card.limits`, `Dataset card.how it was collected`, `Dataset card.an alternative`, and `Dataset card.which chapters use it`. Include art credits
- [ ] T085 [US2] Write `tools/make_coinrun_sample.py`, which converts a small part of CoinRun into a file that needs no extra package. OWNER: approve and publish the sample. Then add it to `artifacts/manifest.toml`
- [ ] T086 [P] [US2] Write failing tests in `chapters/ch07_compress/tests/`: shapes, one batch can be memorized, each frame is compressed separately, and saved compressed clips equal fresh ones
- [ ] T087 [US2] Build `chapters/ch07_compress/main.py` and `configs/`: a small frame autoencoder, time compression as an idea, the open Wan2.2 one as a comparison, and saving compressed clips. Export `flowworld/models/frame_autoencoder.py` and `flowworld/data/latent_cache.py` (FR-037)
- [ ] T088 [US2] Write the remaining parts of `chapters/ch07_compress/`. Planned bug: compressed values are not scaled to a normal range
- [ ] T089 [US2] Run `chapters/ch07_compress/configs/laptop.toml` with 3 seeds, save `results/ch07-laptop.json` and the model, and set the chapter to `ready`
- [ ] T090 [P] [US2] Write failing tests in `tests/core/test_ledger.py` for the ledger fields: `data-model.md` `Ledger entry.technique`, `Ledger entry.chapter`, `Ledger entry.baseline_id`, `Ledger entry.speed_ratio`, `Ledger entry.memory_ratio`, `Ledger entry.quality_change`, and `Ledger entry.helped`
- [ ] T091 [US2] Implement the ledger in `flowworld/core/results.py` and `flowworld/cli/ledger.py` until T090 passes, and generate `docs/ledger.md` per device in `tools/build_reference.py` (FR-049)
- [ ] T092 [P] [US2] Write failing tests in `chapters/ch08_faster/tests/`: each speed-up agrees with the simple version within a stated tolerance, and Muon matches PyTorch's own version or a hand-worked step
- [ ] T093 [US2] Build `chapters/ch08_faster/main.py` and `configs/`: profiling first, then lower precision, fast attention, compilation, memory saving, Muon, weight averaging, and pretrained features. Export `flowworld/train/speed.py`, `flowworld/train/optimizers.py`, and `flowworld/train/feature_alignment.py` (FR-043)
- [ ] T094 [US2] Write the remaining parts of `chapters/ch08_faster/`. Planned bug: low precision used where it breaks training. Teach that some techniques do not help on some devices
- [ ] T095 [US2] Measure every technique one at a time with `chapters/ch08_faster/configs/laptop.toml`. Save `results/ledger-*.json`, compare the total with SC-008, and set the chapter to `ready`
- [ ] T096 [P] [US2] Write failing tests in `chapters/ch09_data/tests/`: planted cuts, duplicates, and still clips are found, and each removal has a reason
- [ ] T097 [US2] Build `chapters/ch09_data/main.py` and `configs/`: sourcing, licenses, cuts, filters, duplicates, captions, and grouping by size and length, on the CoinRun sample and a messy Practice World set. Export `flowworld/data/clean.py`, `flowworld/data/captions.py`, and `flowworld/data/buckets.py` (FR-026, FR-038)
- [ ] T098 [US2] Write the remaining parts of `chapters/ch09_data/`. Planned bug: clips that cross a cut, so the model learns sudden jumps
- [ ] T099 [US2] Train on clean and on messy data with `chapters/ch09_data/configs/laptop.toml` and 3 seeds, save `results/ch09-laptop.json`, and set the chapter to `ready`
- [ ] T100 [P] [US2] Write failing tests in `chapters/ch10_control/tests/`: the first frame is kept, an empty prompt works, changing the prompt changes the output, and one batch can be memorized
- [ ] T101 [US2] Build `chapters/ch10_control/main.py` and `configs/`: a small word table, a starting picture, and the main ways to feed control in, with T5-small as the comparison. Export `flowworld/models/text.py` and `flowworld/models/conditioning.py` (FR-039)
- [ ] T102 [US2] Write the remaining parts of `chapters/ch10_control/`, milestone 2, with one CoinRun example (FR-026). Planned bug: the prompt is never dropped in training, so guidance fails
- [ ] T103 [US2] Run `chapters/ch10_control/configs/laptop.toml` with 3 seeds, up to 10 hours each. Save `results/ch10-laptop.json` and the model, and set the chapter to `ready`
- [ ] T104 [P] [US2] Write appendix E, hardware and cost, in `appendices/appE_hardware_cost/README.md`, using measured results only
- [ ] T105 [P] [US2] Write appendix H, the license guide, in `appendices/appH_licenses/README.md`, with a short "may I use this?" path by region and purpose
- [ ] T106 [P] [US2] Write `docs/decisions.md` with the guides for compressed or direct video, and for feeding in control. Add the patterns learned so far to `docs/patterns.md` (FR-048, FR-050)
- [ ] T107 [US2] OWNER: publish the slice 2 models, then release slice 2 after quickstart.md checks 8 and 9 pass. Update each `chapters/*/chapter.toml`, `artifacts/manifest.toml`, `CHANGELOG.md`, and `README.md`

**Checkpoint**: the learner has a measured before-and-after table and a model that follows prompts.

---

## Phase 5: User Story 3 - Turn video into a playable world (P2)

**Goal**: chapters 11 to 13. The learner steers a generated world and sees why it drifts. This is the first half of release slice 3.

**Independent test**: starting from a provided model, quickstart.md checks 10 and 11 pass, and the `action` and `memory` scores are reported.

- [ ] T108 [US3] OWNER: review the slice 2 feedback in `docs/feedback_log.md`, and fix earlier chapters first (FR-057)
- [ ] T109 [P] [US3] Write failing tests in `tests/world/test_level3.py` and `tests/world/test_level4.py`: true hidden fractions, and exact response to each action
- [ ] T110 [US3] Add levels 3 and 4 to `flowworld/world/clip.py`, and the `action`, `memory`, and `drift` scores to `flowworld/world/scores.py`, each tested on real and broken clips (FR-023, FR-025)
- [ ] T111 [US3] Run the full pass of trial T4 in `trials/t04_actions/`
- [ ] T112 [US3] Run the full pass of trial T5 in `trials/t05_few_steps/`, and choose the default few-step method
- [ ] T113 [US3] OWNER: review T4 and T5, and correct `specs/001-video-world-curriculum/spec.md` openly if a target was missed. Record the default method in `research.md` D7 (FR-060)
- [ ] T114 [P] [US3] Write failing tests in `chapters/ch11_causal/tests/`: changing a later frame never changes an earlier one, cached and uncached outputs agree, and one batch can be memorized
- [ ] T115 [US3] Build `chapters/ch11_causal/main.py` and `configs/`: masking the time layers, step-by-step generation, and a cache of past work. Export `flowworld/models/causal_dit.py` and `flowworld/flow/rollout.py` (FR-040)
- [ ] T116 [US3] Write the remaining parts of `chapters/ch11_causal/`. Planned bug: a mask shifted by one frame, which gives a great loss and a broken world
- [ ] T117 [US3] Run `chapters/ch11_causal/configs/laptop.toml` with 3 seeds, save `results/ch11-laptop.json` and the model, and set the chapter to `ready`
- [ ] T118 [P] [US3] Write failing tests in `chapters/ch12_actions/tests/`: no future leak from actions or noise levels, each frame can have its own noise level, and one batch can be memorized
- [ ] T119 [US3] Build `chapters/ch12_actions/main.py` and `configs/`: action inputs and a separate noise level per frame. Export `flowworld/models/actions.py` and `flowworld/train/diffusion_forcing.py` (FR-039, FR-040)
- [ ] T120 [US3] Write the remaining parts of `chapters/ch12_actions/`, milestone 3. Planned bug: actions shifted by one frame
- [ ] T121 [US3] Run `chapters/ch12_actions/configs/laptop.toml` with 3 seeds, up to 10 hours each. Save `results/ch12-laptop.json` and the model, and set the chapter to `ready`
- [ ] T122 [P] [US3] Write failing tests in `chapters/ch13_long_worlds/tests/`: no future leak during self-rollout, the memory window has a fixed size, and one batch can be memorized
- [ ] T123 [US3] Build `chapters/ch13_long_worlds/main.py` and `configs/`: why errors build up, training on the model's own outputs, and memory for hidden objects. Export `flowworld/train/self_rollout.py` and `flowworld/models/memory.py` (FR-040)
- [ ] T124 [US3] Write the remaining parts of `chapters/ch13_long_worlds/`, with a chart of quality over time for each method. Planned bug: training only on true past frames
- [ ] T125 [US3] Run `chapters/ch13_long_worlds/configs/laptop.toml` with 3 seeds, save `results/ch13-laptop.json` and the model, and set the chapter to `ready`
- [ ] T126 [P] [US3] Add the whole-clip or step-by-step guide to `docs/decisions.md`, and "prove that nothing leaks from the future" to `docs/patterns.md` (FR-048, FR-050)

**Checkpoint**: a learner can steer a world and explain why it drifts.

---

## Phase 6: User Story 4 - Make it run in real time (P2)

**Goal**: chapter 14 and the live demo. This completes release slice 3.

**Independent test**: starting from the provided slow world model, quickstart.md check 12 passes on the reference laptop.

- [ ] T127 [P] [US4] Write failing tests in `tests/play/test_protocol.py`: message formats, the binary header, and an action id returned with its frame ([live-demo.md](./contracts/live-demo.md))
- [ ] T128 [US4] Add `aiohttp`, then implement the server in `flowworld/play/server.py` and the page in `flowworld/play/page.html` until T127 passes. Show frame rate, response delay, the current action, and a text description of the scene (FR-046, FR-065)
- [ ] T129 [US4] Implement `flowworld/cli/play.py`: open the browser, warn when the model is slower than the target, and support `--host`
- [ ] T130 [P] [US4] Write failing tests in `chapters/ch14_few_steps/tests/`: a perfect teacher gives zero correction, a shortcut model with tiny steps matches flow matching, and one batch can be memorized
- [ ] T131 [US4] Build `chapters/ch14_few_steps/main.py` and `configs/`: learning from a teacher, learning on own outputs, and a shortcut model with no teacher. Export `flowworld/train/distill.py`, `flowworld/train/shortcut.py`, and `flowworld/flow/few_step.py` (FR-041)
- [ ] T132 [US4] Write the remaining parts of `chapters/ch14_few_steps/`, milestone 4, with a table of speed, quality, variety, and training cost. Planned bug: the fast model loses variety and nearly stops moving
- [ ] T133 [US4] Run `chapters/ch14_few_steps/configs/laptop.toml` with 3 seeds, up to 10 hours each. Measure live play for 60 seconds, compare with SC-006 and SC-009, save `results/ch14-laptop.json`, and set the chapter to `ready`
- [ ] T134 [P] [US4] Add the few-step guide to `docs/decisions.md`, with measured numbers only (FR-050)
- [ ] T135 [US4] OWNER: publish the slice 3 models, then release slice 3 after quickstart.md checks 10 to 12 pass. Update each `chapters/*/chapter.toml`, `artifacts/manifest.toml`, `CHANGELOG.md`, and `README.md`

**Checkpoint**: the world reacts to key presses in real time.

---

## Phase 7: User Story 5 - Add sound that matches the picture (P2)

**Goal**: chapters 15 and 16. This is the first half of release slice 4. For learners, it needs only Stories 1 and 2.

**Independent test**: starting from provided models, quickstart.md check 13 passes.

- [ ] T136 [US5] OWNER: review the slice 3 feedback in `docs/feedback_log.md`, and fix earlier chapters first (FR-057)
- [ ] T137 [P] [US5] Write failing tests in `tests/world/test_level5.py`: sound starts at the exact impact time, pitch depends on the object, and loudness depends on speed
- [ ] T138 [US5] Add level 5 in `flowworld/world/sound.py` and the `sync_ms` score in `flowworld/world/scores.py`. Use fitted paths, and test with late-sound clips (FR-023, FR-025)
- [ ] T139 [US5] Run the full pass of trial T6 in `trials/t06_sound/`
- [ ] T140 [US5] OWNER: review T6, correct `specs/001-video-world-curriculum/spec.md` openly if a target was missed, and record the sound design in `research.md` D8 (FR-060)
- [ ] T141 [P] [US5] Write failing tests in `chapters/ch15_sound/tests/`: shapes and sample rate, loss terms match hand-worked values, and one sound can be memorized
- [ ] T142 [US5] Build `chapters/ch15_sound/main.py` and `configs/`: sound as numbers, a small sound autoencoder, a small sound model, and Descript Audio Codec as a comparison. Export `flowworld/models/sound_autoencoder.py` and `flowworld/models/sound_dit.py` (FR-042)
- [ ] T143 [US5] Write the remaining parts of `chapters/ch15_sound/`, with a waveform for every sound. Planned bug: the wrong sample rate, which changes the pitch
- [ ] T144 [US5] Run `chapters/ch15_sound/configs/laptop.toml` with 3 seeds, save `results/ch15-laptop.json` and the model, and set the chapter to `ready`
- [ ] T145 [P] [US5] Write failing tests in `chapters/ch16_sound_and_picture/tests/`: picture and sound positions share one clock, no future leak in either stream, and one clip can be memorized
- [ ] T146 [US5] Build `chapters/ch16_sound_and_picture/main.py` and `configs/`: two linked streams, one shared stream, time alignment, and timing measurement. Export `flowworld/models/joint_dit.py` and `flowworld/models/joint_single.py` (FR-042)
- [ ] T147 [US5] Write the remaining parts of `chapters/ch16_sound_and_picture/`, milestone 5, with a table of size, speed, and timing for both designs. Planned bug: sound positions counted in steps, not seconds
- [ ] T148 [US5] Run `chapters/ch16_sound_and_picture/configs/laptop.toml` with 3 seeds, up to 10 hours each. Compare with SC-007, save `results/ch16-laptop.json` and the model, and set the chapter to `ready`
- [ ] T149 [US5] Add sound and a visual mark at each impact to `flowworld/play/server.py` and `flowworld/play/page.html`, with tests in `tests/play/test_sound.py` (FR-065)
- [ ] T150 [P] [US5] Add the sound design guide to `docs/decisions.md` (FR-050)

**Checkpoint**: clips have sound, and the timing error is measured in milliseconds.

---

## Phase 8: User Story 6 - Capstone, one command builds the whole world (P2)

**Goal**: `flowworld capstone` for the smoke, laptop, and baseline tiers, and chapter 21. This completes release slice 4.

**Independent test**: quickstart.md checks 14 to 16 pass.

- [ ] T151 [P] [US6] Write failing tests in `tests/capstone/test_stages.py`: stages run in order, a finished stage is skipped on resume, a changed autoencoder makes saved clips out of date, and `--tier pro` prints "coming" and stops
- [ ] T152 [P] [US6] Write failing tests in `tests/capstone/test_report_card.py` with accepted and rejected cards for every tier, against `contracts/report-card.schema.json`
- [ ] T153 [US6] Implement the stages data, compress, base, world, sound, fast, and score in `flowworld/capstone/stages.py` and `flowworld/cli/capstone.py` until T151 passes (FR-051)
- [ ] T154 [US6] Write `flowworld/capstone/tiers/smoke.toml`, `flowworld/capstone/tiers/laptop.toml`, and `flowworld/capstone/tiers/baseline.toml`. The laptop default uses no pretrained parts (FR-052, FR-053)
- [ ] T155 [US6] Copy the schema to `flowworld/capstone/report-card.schema.json` and implement the report in `flowworld/capstone/report.py` until T152 passes. Record play speed as the median over 60 seconds (FR-054)
- [ ] T156 [US6] Measure the smoke tier on three systems through `.github/workflows/checks.yml`, with a limit of 30 minutes
- [ ] T157 [US6] Write the bar and run trial T7 in `trials/t07_laptop_capstone/`: the laptop tier within 12 hours and under 16 GB of total memory use
- [ ] T158 [US6] OWNER: review T7, and correct `specs/001-video-world-curriculum/spec.md` openly if a target was missed (FR-060)
- [ ] T159 [US6] Run the laptop tier with 3 seeds, up to 12 hours each, and save `results/capstone-laptop.json`. Compare with SC-005, SC-006, and SC-007
- [ ] T160 [US6] Write the bar for trial T9 in `trials/t09_baseline_capstone/trial.toml`, and prepare a short run that predicts the full time and cost
- [ ] T161 [US6] OWNER: approve the rental for the short run and the predicted total. All T9 runs together stay within about US$150. Record the approval in `trials/t09_baseline_capstone/trial.toml`
- [ ] T162 [US6] Run T9 on one 24 GB GPU: the short run, then three full runs only if the prediction fits. Save `results/capstone-baseline.json`, and shut the machine down afterwards
- [ ] T163 [US6] Build and write `chapters/ch21_capstone/` with its tests: how the stages join, how to read the report card, and how to go further. Planned bug: old compressed clips used after the autoencoder changed
- [ ] T164 [P] [US6] Create `leaderboard/README.md` and a check of shared cards in `tools/check_leaderboard.py`, compared only within each tier (FR-054)
- [ ] T165 [US6] OWNER: publish the slice 4 models, then release slice 4 after quickstart.md checks 13 to 16 pass. Update each `chapters/*/chapter.toml`, `artifacts/manifest.toml`, `CHANGELOG.md`, and `README.md`

**Checkpoint**: one command builds a playable world with sound and a report card.

---

## Phase 9: User Story 7 - Think and work like a pro (P3)

**Goal**: chapters 17 to 20. This is the first half of release slice 5.

**Independent test**: quickstart.md check 17 passes, and a learner can defend a training plan with measured numbers.

- [ ] T166 [US7] OWNER: review the slice 4 feedback in `docs/feedback_log.md`, and fix earlier chapters first (FR-057)
- [ ] T167 [P] [US7] Write failing tests in `chapters/ch17_scale/tests/`: experts with one expert equal a normal layer, window attention with a full window equals full attention, and the cost formula matches hand-worked values
- [ ] T168 [US7] Build `chapters/ch17_scale/main.py` and `configs/`: budgets, small experiments that predict large ones, both kinds of Mixture-of-Experts, and cheaper attention. Export `flowworld/models/moe.py` and `flowworld/models/window_attention.py` (FR-044)
- [ ] T169 [US7] Write the remaining parts of `chapters/ch17_scale/`. Planned bug: no balancing, so one expert does all the work
- [ ] T170 [US7] Run the small experiments in `chapters/ch17_scale/configs/`, save `results/ch17-laptop.json`, and set the chapter to `ready`
- [ ] T171 [P] [US7] Write failing tests in `tests/cli/test_plan.py`: assumptions are shown, impossible budgets are refused, and predictions match saved results within a stated range
- [ ] T172 [US7] Implement `flowworld/core/budget.py` and `flowworld/cli/plan.py` until T171 passes
- [ ] T173 [P] [US7] Write failing tests in `chapters/ch18_many_gpus/tests/`: two CPU processes give the same update as one, and each process sees different data
- [ ] T174 [US7] Build `chapters/ch18_many_gpus/main.py` and `configs/`: splitting data and the model, measured scaling, and a recorded walkthrough. Export `flowworld/train/multi_gpu.py` (FR-044)
- [ ] T175 [US7] Write the remaining parts of `chapters/ch18_many_gpus/`. Planned bug: every GPU gets the same data
- [ ] T176 [US7] OWNER: approve a short two-GPU rental, which the US$150 capstone budget does not cover. Then measure scaling, record the walkthrough, save `results/ch18-two-gpus.json`, and set `chapters/ch18_many_gpus/chapter.toml` to `ready`
- [ ] T177 [P] [US7] Write failing tests in `chapters/ch19_finetune/tests/`: small add-on layers start as "do nothing", merged and separate versions agree, and the preference loss matches a hand-worked value
- [ ] T178 [US7] Build `chapters/ch19_finetune/main.py` and `configs/`: small add-on layers, learning from little data, and preference tuning with Practice World scores. Export `flowworld/train/lora.py` and `flowworld/train/preference.py`
- [ ] T179 [US7] Write the remaining parts of `chapters/ch19_finetune/`. Planned bug: too much preference tuning, which raises the score while clips stop moving
- [ ] T180 [US7] Run `chapters/ch19_finetune/configs/laptop.toml` with 3 seeds, save `results/ch19-laptop.json`, and set the chapter to `ready`
- [ ] T181 [P] [US7] Write failing tests in `chapters/ch20_ship/tests/`: smaller number formats stay within a stated tolerance, and reusing work between steps agrees with the full version when reuse is off
- [ ] T182 [US7] Build `chapters/ch20_ship/main.py` and `configs/`: smaller number formats, reuse between steps, and streaming output. Export `flowworld/models/quantize.py` and `flowworld/flow/step_cache.py` (FR-046)
- [ ] T183 [US7] Write the remaining parts of `chapters/ch20_ship/`. Planned bug: shrinking the sensitive layers too, which causes flicker
- [ ] T184 [US7] Run `chapters/ch20_ship/configs/laptop.toml` with 3 seeds, save the memory, speed, and quality change in `results/ch20-laptop.json`, and set the chapter to `ready`

**Checkpoint**: a learner can turn a budget into a plan and explain each choice.

---

## Phase 10: User Story 8 - Move from the course to real open models (P3)

**Goal**: appendices C and G. This completes release slice 5.

**Independent test**: quickstart.md check 19 passes for someone who only skimmed the core.

- [ ] T185 [US8] Check every "In real models" box in `chapters/*/main.py` against the open code it links to. Fix moved links, and confirm no unlicensed code was copied (FR-013, FR-061)
- [ ] T186 [US8] Write appendix C, the map of open production models, in `appendices/appC_model_map/README.md`. Mark unknown facts about closed models as unknown (FR-062)
- [ ] T187 [US8] Choose one open video model with a permissive license that fits a 24 GB GPU, and record it in `flowworld/components.toml` and `appendices/appG_practitioner/README.md`
- [ ] T188 [US8] Write the fine-tuning recipe and the steps to turn that model into a world model in `appendices/appG_practitioner/`, with a small test that needs no download (FR-050, build or fine-tune guide in `docs/decisions.md`)
- [ ] T189 [US8] OWNER: approve a rental for the recipe, which the US$150 capstone budget does not cover. Then run it on one 24 GB GPU, and save its time, cost, and result in `results/appG-finetune.json`
- [ ] T190 [US8] OWNER: release slice 5 after quickstart.md checks 17 and 19 pass. Update each `chapters/*/chapter.toml`, `CHANGELOG.md`, and `README.md`. The pro capstone tier stays "coming"

**Checkpoint**: the full course is released, except the pro capstone tier.

---

## Phase 11: User Story 9 - Contribute a chapter consistently (P3)

**Goal**: someone else can add or fix a chapter without help. This can start any time after slice 1.

**Independent test**: a filled copy of the template passes. Removing its quiz or a text description fails, and the message names the missing part.

- [ ] T191 [P] [US9] Write failing tests in `tests/tools/test_new_chapter.py`: a new chapter folder is created, it fails the checks at first, and the message lists every missing part
- [ ] T192 [US9] Adapt Omni's `tools/new_chapter.py` to copy `templates/chapter/` until T191 passes (FR-056)
- [ ] T193 [P] [US9] Write `CONTRIBUTING.md`: the spec-driven flow, chapter steps, licenses, the Definition of Done, optional bonus sections (FR-014), and how to share a measured result or report card
- [ ] T194 [P] [US9] Add `.github/pull_request_template.md` with the constitution checks

**Checkpoint**: a new contributor gets a clear pass or a list of missing parts.

---

## Phase 12: Polish and later work

- [ ] T195 Run every check in quickstart.md on a clean copy, and record any difference in `CHANGELOG.md`
- [ ] T196 [P] Compare feedback answers with SC-001 to SC-004 in `docs/feedback_log.md`. Show "not yet measured" until 10 learners, including 5 beginners, have answered
- [ ] T197 [P] Try the website and the demo with a screen reader and without color, and fix problems in `flowworld/play/page.html` and `zensical.toml` (FR-065)
- [ ] T198 [P] Check that `docs/patterns.md` covers all ten patterns in FR-048 and `docs/decisions.md` covers all six guides in FR-050
- [ ] T199 Write `flowworld/capstone/tiers/pro.toml` and the CoinRun action score in `flowworld/capstone/game_score.py`, both marked as not released (FR-052)
- [ ] T200 BLOCKED, no budget: run trial T8 in `trials/t08_recorded_game/` when someone funds or provides a complete measured run. OWNER: then release the pro tier and update `README.md` (FR-051)

---

## Dependencies and order

```text
Phase 1 ─▶ Phase 2 (trials) ─▶ US1 ─▶ US2 ─┬─▶ US3 ─▶ US4 ─┬─▶ US6 ─▶ US7 ─▶ US8
                                │          └─▶ US5 ────────┘
                                └─▶ US9 (any time after slice 1)
```

- **US5** needs only US1 and US2 for learners. To release slices in order, build it after US4.
- **US6** needs US4 and US5. It does not need US7.
- **Every slice after the first** starts with a feedback review, then any trials it needs. Every slice ends with an owner release.
- **Hard stops**: T025 (trial review) blocks every chapter. T040 (pilot approval) blocks every chapter except 02.
- **Chapter 00** waits for the chapter 05 model (T057).
- **Inside a chapter**: tests → build → remaining parts → measure.
- **Shared files**: `flowworld/world/clip.py`, `flowworld/world/scores.py`, `docs/glossary.md`, `docs/patterns.md`, and `docs/decisions.md` are edited in several phases. Never edit one of them in two tasks at once.

## What can run in parallel

The reference laptop can run **one** training job at a time. Two at once would spoil the timing and memory results. Writing and testing can continue on another machine.

| Story | Example of tasks that can run together |
|---|---|
| Foundation | T009, T010, T011 (library), T015 (colors), T030 (text rules) |
| US1 | T033, T034, T035. After the pilot: T042, T046, T050, T054, T058. Before release: T066, T067, T068, T070 |
| US2 | T082, T083, T084. Then T086, T090, T092, T096, T100 |
| US3 | T114, T118, T122 |
| US4 | T127 and T130. The demo and the chapter can be built side by side |
| US5 | T141 and T145 |
| US6 | T151 and T152 |
| US7 | T167, T171, T173, T177, T181 |
| US8 | None. Its tasks build on each other |
| US9 | T191, T193, T194 |

## Long runs and spending

| Work | Expected limit |
|---|---|
| Trial T1 (T021) | Up to 20 hours: two models, 10 hours each |
| Each milestone chapter: 05, 10, 12, 14, 16 | Up to 30 hours: 3 seeds, 10 hours each |
| Each other laptop training chapter | Up to 9 hours: 3 seeds, 3 hours each |
| Laptop capstone (T159) | Up to 36 hours: 3 seeds, 12 hours each |
| Baseline capstone (T162) | About US$150 in total |
| Two-GPU measurement (T176) and appendix G (T189) | **No budget agreed yet.** Both need the owner's approval |

These are limits from the spec, not measurements.

## Implementation strategy

**MVP first.** Finish Phases 1 to 3, release, and collect feedback. Inside the MVP, stop at two points: after the trials (T025) and after the pilot (T040).

**Then one slice at a time.** Each slice is useful on its own, so work can stop after any release and learners still have a complete course up to that point.

**If a trial fails,** follow the "If it fails" column in plan.md, correct the spec, and only then write chapters.

## Notes

- Commit after each task or small group of tasks.
- Do not start a chapter from a later slice early, even if it looks easy (Principle X). Build a tool only when a chapter in the current slice needs it (FR-059).
- Numbers shown to learners come only from `results/`.
