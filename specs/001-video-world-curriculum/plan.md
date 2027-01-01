# Implementation Plan: Flow-Video-World-from-Scratch Learning Curriculum

**Branch**: `main` (feature `001-video-world-curriculum`) | **Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from [spec.md](./spec.md)

## Summary

Build a 22-chapter course and one small PyTorch library that grow together. A learner starts with flow matching on 2D points and ends with a playable world that makes its own sound.

The technical approach, with evidence in [research.md](./research.md):

- **One source per chapter.** `main.py` generates the notebook, page, script, and library code.
- **One Practice World** with known answers, so every model is scored, not judged by eye.
- **One model that grows**: a video transformer with split attention, then made causal, steerable, fast, and joined with sound. Chapter 21 combines all four.
- **Trials before chapters.** Small experiments test the risky parts before anything is written about them.

## Technical Context

**Language/Version**: Python 3.12

**Primary Dependencies**: PyTorch 2.16, NumPy, Pillow, safetensors, matplotlib. Added only when a slice needs them: aiohttp (slice 3), PyAV (slice 2, for real video files). An optional `compare` group (slice 2) holds transformers and diffusers, only to load pretrained parts for comparison sections and appendix G. Contributor tools: Jupytext, pytest, Ruff, jsonschema, Zensical.

**Storage**: plain files (TOML, JSON, Markdown, safetensors). No database.

**Testing**: pytest for correctness, tiny-batch, no-future-leak, and smoke tests. Own checker for chapter parts and readability.

**Target Platform**: Linux, macOS, and Windows. Runs on CPU, CUDA, and Apple graphics.

**Project Type**: course content, a small Python library with a command-line tool, and a static website.

**Performance Goals** (targets, not yet measured): 10 or more frames per second on the reference laptop and 20 or more on a 24 GB GPU (SC-006); at least 90% of actions followed and sound within 100 ms (SC-007); Part II makes training at least 3 times faster (SC-008); few-step model at least 5 times faster than its teacher (SC-009).

**Constraints**: smoke runs under 10 minutes on a CPU. Laptop runs up to 3 hours, or 10 hours for milestone chapters. Capstone limits as in SC-005. Core path works offline after setup. No pretrained parts required on the laptop tier.

**Scale/Scope**: 22 chapters, 8 appendices, 5 milestones, 5 release slices, 4 capstone tiers.

There are no unresolved `NEEDS CLARIFICATION` items. Open performance questions are handled by [trials](#trials).

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1. Updated after the clarifications of the same day, and after the consistency check of 2026-12-25. Constitution v2.0.0.*

| Principle | Before design | After design: how it is met |
|---|---|---|
| I. Learner-First Clarity | Pass | Section order and limits are fixed in [chapter-anatomy.md](./contracts/chapter-anatomy.md) and checked by a tool, together with the accessibility rules (FR-065). Flow time is fixed in [config.md](./contracts/config.md) |
| II. See It Early | Pass | The first clip works offline from a bundled model. Samples are saved during every run. Every chapter has a "Break it on purpose" bug |
| III. Honest From-Scratch | Pass | Core packages contain no training framework. Comparison packages are optional, and every chapter runs without them. Reused parts are listed with a license and a self-built option |
| IV. Runs Small, Scales Clearly | Pass | Each chapter has a smoke run, training chapters 02–16 also have a laptop run, and capstone tiers differ only in settings |
| V. Prove It Correct | Pass | Required test files per chapter. Scorers are tested on real clips and on broken clips. Chapters 11 to 14, 17, and 21 test that causal models never see the future |
| VI. Measure, Then Optimize | Pass | Ledger entries are result files, per device, and include techniques that did not help |
| VII. No Unmeasured Numbers | Pass | Chapters can show a course number only through a result file. Trial numbers stay in research.md |
| VIII. Reproducible by Default | Pass | Lockfile, recorded seeds, unknown settings are errors, runs resume |
| IX. Simple, Single-Source | Pass, with additions justified in [Complexity Tracking](#complexity-tracking) | Each library file has one owner. Later chapters add files and never edit earlier ones |
| X. Ship Finished Slices | Pass, with nine exceptions in [Complexity Tracking](#complexity-tracking) | Slice order below. Every slice has trials before its chapters. The owner checks each slice against the constitution before release, approves the pilot, and public feedback is reviewed between slices. Tools are scheduled with the slice that first needs them |

**Result**: nine recorded exceptions to Principle X, for chapters 01 to 21 (see [Complexity Tracking](#complexity-tracking)). Principles V and VII have no exceptions.

The owner approved the tone and depth of the pilot, chapter 02, on 2026-12-25 (T040). The trial review (T025) is still open. Until it is done, chapters 01 to 21 stay drafts. The exceptions below say why they were written anyway.

## Trials

FR-060 requires evidence before chapters are written. Trials are throwaway code in `trials/`. The bars below are set before the runs. T1, and small early versions of T4 to T6, come first because they could change the shared model. Trial numbers are labels, not an order.

| # | Question | Pass bar | If it fails | Blocks |
|---|---|---|---|---|
| T1 | Can the laptop train the base video model? Split or full attention? | Within 10 hours: `shape`, `steady`, and `motion` at least 0.9, `speed_ratio` 0.8 to 1.2 | Fewer frames or a larger patch, then correct the spec | Slice 1 |
| T2 | Is the self-built 64×64 autoencoder good enough, and can Part II make training 3 times faster? | `shape` and `motion` on rebuilt clips at least 0.95, at least 4 times fewer tokens. Time to reach the same scores on 64×64 clips at least 3 times shorter than on pixels without speed-ups | Less compression, or report the true speed-up and correct SC-008 | Slice 2 |
| T3 | Do short prompts work? | `prompt` at least 0.9 within 3 hours | Smaller word list | Slice 2 |
| T4 | Does the causal model follow actions, stay stable, and remember hidden objects? | `action` at least 0.9, `shape` at least 0.8 after 10 seconds, and `memory` at least 0.8 | Shorter worlds, more self-rollout training, or a longer memory window | Slice 3 |
| T5 | Which few-step method works at this size? | 4 steps or fewer, at least 5 times faster, at most a 10% drop | Use the most stable method as the default and report the others | Slice 3 |
| T6 | Can sound joined to whole clips stay in time? | `sync_ms` under 100 | More sound tokens, or a higher frame rate for sound chapters | Slice 4 |
| T7 | Can one model be steerable, fast, and have sound, and does the whole laptop capstone fit? | 12 hours, 10 frames per second, total memory use under 16 GB, `action` at least 0.9, `sync_ms` under 100, all in one model on the reference laptop | Smaller world, or add sound with a separate small model that reads the finished frames, then correct the spec | Slice 4 |
| T8 | Does the CoinRun world fit the pro budget? | 50 hours or US$300, and playable | Use less data or a smaller model | Pro tier only, not a slice |
| T9 | Does the baseline tier fit one 24 GB GPU? | Three runs, each within 24 hours or US$50, 20 frames per second | Reduce size or clip length | Slice 4 |
| T10 | Do the pro techniques show a clear effect at laptop size? | Each check within 3 hours. No expert gets more than twice its fair share of work. A new object is learned from 200 clips or fewer with `shape` at least 0.8. Preference tuning raises `motion` while `speed_ratio` stays at least 0.8. Smaller number formats halve model memory with at most a 5% score drop | Teach the technique with its true result, including "did not help here" | Slice 5 |

**State today**: T1 was started on a busy computer and stopped early, so it has no answer yet. Speed measurements favor split attention.

**Two passes.** The early pass comes before any chapter that depends on it. The full pass uses the bar above.

| Trials | Early pass | Full pass |
|---|---|---|
| T4, T5, T6 | In slice 1. Small, and only asks whether the idea works at all. T6 also tries sound on a tiny causal model | Before the chapters of their own slice |
| T7 | Before chapter 15. A tiny version of every stage, including the combined model. It predicts time, memory, and frame rate | After the capstone code exists |
| T9 | Before chapter 15. A short rented run that predicts time and cost | After T7's full pass |

**Rented hardware.** The capstone testing budget is about US$150 in total, and it covers only the baseline tier (T9). That is three runs at the US$50 limit, with nothing left for a failed one. T9 therefore starts with a short, cheap run that predicts the full time and cost, and the full runs must come in a little under US$50 each to pay for it. The first full run stops early if the final code turns out slower than predicted. **The owner approves the cost before each rental.**

T8 has no budget. The pro tier stays "coming" until someone provides a complete measured run (FR-051). Two-GPU scaling in chapter 18 and the recipe in appendix G also have no budget. Neither blocks slice 5 (see the spec's Release slices).

**NVIDIA checks without a budget.** The main machine is an Apple laptop. Before slices 1, 2, 3, and 5 are released, the owner runs `notebooks/cloud_start.ipynb` on a free cloud NVIDIA GPU. It runs the slice's tests and smoke runs. The same notebook can run the trials T1 and T4 to T6. A cloud run answers their scores. The time and memory limits of T1 are for the laptop, so they still need a laptop run. In slice 4, the T9 machine does this. If no free GPU is available, the release notes say so.

## How one model grows

Each row adds a module. Earlier modules are not edited.

| Chapter | What is added | Test or score that protects it |
|---|---|---|
| 02–03 | Flow matching on points, then pictures | Matches a hand-worked step |
| 04–05 | Transformer, then space and time layers | Matches PyTorch, memorizes one batch |
| 07 | Per-frame autoencoder | Rebuilt clips keep their scores |
| 10 | Text and first-frame inputs | `prompt` |
| 11 | Time layers see only the past, with a cache | No future leak. Cached and uncached outputs agree |
| 12–13 | Actions, separate noise per frame, training on own outputs | `action`, `memory`, `drift` |
| 14 | Four steps or fewer | Speed and quality against the slow teacher |
| 15–16 | Sound autoencoder, then a sound stream linked to the whole-clip model of chapter 10 | `sync_ms` |
| 21 | The sound stream joined to the causal, steerable model, then four steps or fewer | No future leak in picture or sound. `action` and `sync_ms` together |

## Order of work

| Slice | Build first | Then write |
|---|---|---|
| 1 | T1 and the early T4–T6. Minimal tools, Practice World level 1, tested scorers | **Chapter 02 (pilot) → owner's approval** → 01, 03–06, then finish 00 with the chapter 05 model. Appendices A, B, D, F |
| 2 | T2, T3. Level 2, checkpoint download, ledger command, real video files, comparison packages | Chapters 07–10, appendices E, H |
| 3 | T4, T5. Levels 3 and 4, live demo | Chapters 11–14 |
| 4 | Level 5. T6, then the early T7 and T9 | Chapters 15–16, capstone chapter 21 with its runner and report cards, then the full T7 and T9 (laptop and baseline) |
| 5 | T10. Budget planner | Chapters 17–20, appendices C, G |

Chapter 00 is written early but released with chapter 05, because it needs that chapter's trained model.

The project owner reviews and approves the pilot before any other chapter is written. The chapter template is taken from the approved pilot. Every released chapter links to a public feedback form, and the owner reviews the answers before the next slice starts (FR-057).

## Main risks

| Risk | First sign | Response |
|---|---|---|
| Laptop training is too slow or too weak | T1 misses its bar | Smaller clips, or a corrected limit |
| Few-step training fails at small size | Early T5 | Try all three methods, then a smaller model with more steps |
| Joint sound fails at small size | Early T6 | Give the model a timing signal, or use the shared-stream design |
| The 3 times speed-up is not reached | Ledger in slice 2 | Report the true figure and correct SC-008 |
| The pilot confuses beginners, and nobody notices before release | Low "clear" ratings after release | Fix the pilot and the template before slice 2 starts |
| A baseline run fails after the budget is spent | T9's short first run predicts more than US$50 | Make the tier smaller before any full run |
| The combined model fails, although each part works alone | Early T6 and early T7 | Add sound with a separate small model that reads the finished frames |
| CoinRun recordings disappear | Failed download check | Use the listed alternative |

## Project Structure

### Documentation (this feature)

```text
specs/001-video-world-curriculum/
├── spec.md
├── plan.md                  # this file
├── research.md              # decisions, measurements, licenses
├── data-model.md            # the records and their rules
├── quickstart.md            # how to check that each slice works
├── contracts/
│   ├── chapter-anatomy.md
│   ├── practice-world.md
│   ├── cli.md
│   ├── config.md
│   ├── live-demo.md
│   ├── results-and-checkpoints.md
│   └── report-card.schema.json
├── checklists/requirements.md
└── tasks.md                 # created later by /speckit-tasks
```

### Source Code (repository root)

Folders appear when a slice first needs them.

```text
README.md                    # roadmap and start page
CONTRIBUTING.md  CHANGELOG.md
LICENSE  LICENSE-text  NOTICE   # code, text and images, credits
pyproject.toml  uv.lock  zensical.toml
chapters/chNN_slug/          # one folder per chapter (contracts/chapter-anatomy.md)
appendices/
flowworld/                   # the shared library
├── core/                    # hand-written: settings, runs, checkpoints, devices
├── world/                   # hand-written: Practice World and scorers
├── cli/                     # hand-written: the flowworld command
├── flow/                    # from chapters: paths, samplers, guidance, few-step
├── models/                  # from chapters: transformer, autoencoders, joint model
├── train/                   # from chapters: loops, optimizers, self-rollout
├── data/                    # from chapters: cleaning, captions, grouping
├── play/                    # live demo server and page (slice 3)
├── capstone/                # stage runner and tier settings (slice 4)
├── assets/                  # the bundled chapter 00 model
└── components.toml          # reused pretrained parts and licenses
notebooks/cloud_start.ipynb  # run the course on a free cloud GPU
tools/                       # build_chapters, check_chapters, build_reference, record checks, new_chapter
templates/chapter/           # taken from the finished pilot
trials/tNN_name/             # throwaway experiments
results/                     # one JSON file per measured result
artifacts/manifest.toml      # downloadable checkpoints
data/cards/                  # one card per outside dataset
leaderboard/<tier>/          # shared report cards (slice 4)
docs/                        # resources, conventions, glossary, patterns, decisions, responsible use,
                             # hardware notes, feedback form and log, generated tables
tests/                       # library, world, tools, and contract tests
.github/workflows/
```

**Structure Decision**: a single Python project. The library sits at the root, not under `src/`, so a learner can open a file they have just written without extra folders. Chapters own most library files. Only `core/`, `world/`, `cli/`, `play/`, and `capstone/` are written by hand, because they support learning but are not the subject.

## Complexity Tracking

Nine exceptions to Principle X (FR-060):

| Exception | Why needed | Simpler option rejected because |
|---|---|---|
| Chapter 02 is written before the trials T1 and T4–T6 are finished and reviewed (T025) | The project owner asked for the pilot on 2026-12-25. It uses 2D points only, so no trial can change its content: the trials are about video, actions, few steps, and sound. This exception covers chapter 02 only | Waiting for the trials delays the review of tone and depth, which every later chapter depends on |
| Chapters 00, 01, and 03 to 06 are written before the trial review (T025) | The project owner asked for them on 2026-12-25. Chapters 01, 03, and 04 use no video. Chapters 05 and 06 depend on T1. If T1 fails, the settings and texts of 05 and 06 must change. All five stay `draft`, so no learner is sent to them. The owner asked for chapter 00 on 2027-01-01. Its bundled model comes from a short run of chapter 05, with a tenth of the planned steps, and the page says so. The full run (T057) replaces it. Chapter 00 stays `draft`, too | Waiting for the trials keeps the owner from seeing the text and code. The trials need many hours of computer time |
| Chapters 07 to 10 are written before trials T2 and T3 are run and reviewed (T080, T083–T085) | The project owner asked for phase 4 on 2026-12-25. The trials now use the code of the chapters, so they test exactly what learners get. If T2 or T3 fails, the settings and texts of chapters 07, 08, and 10 must change, and SC-008 must be corrected openly. All four stay `draft` until they are measured | Waiting for the trials keeps the owner from seeing the text and code. The trials need many hours on the reference laptop, plugged in and with other programs closed |
| Chapters 11 to 13 are written before the slice 2 feedback is reviewed (T115), and before the full passes of T4 and T5 are run and reviewed (T118–T120) | The project owner asked for phase 5 on 2026-12-25. No learner feedback exists yet, because no slice is released. If T4 misses its bar, the settings and texts of chapters 12 and 13 must change, and the spec must be corrected openly. T5 is about few steps, so it matters for chapter 14 (next row). All three stay `draft` until they are measured | Waiting for the trials keeps the owner from seeing the text and code. The trials need many hours on the reference laptop, plugged in and with other programs closed |
| Chapter 14 is written before the full pass of T5 is run and reviewed (T119, T120) | The project owner asked for phase 6 on 2026-12-26. So the default few-step method is still open in `research.md` D7, and the chapter teaches all three methods without a recommendation. If T5 shows that one of them fails at this size, the chapter must say so. It stays `draft` until it is measured | Waiting for T5 keeps the owner from seeing the text, the code, and the live demo. The demo does not depend on T5 |
| Chapters 15 and 16 are written before the slice 3 feedback is reviewed (T144), and before the full pass of T6, the early pass of T7, and the short T9 run are done and reviewed (T147, T148, T151, T152) | The project owner asked for phase 7 on 2026-12-26. Chapter 15 depends on no trial: it makes single tones. Chapter 16 depends on T6. If T6 misses its bar, the settings and texts of chapter 16 must change, and SC-007 must be corrected openly. T7 and T9 are about the capstone (next row). Both chapters stay `draft` until they are measured | Waiting for the trials keeps the owner from seeing the text and code. T6 and T7 need the reference laptop, plugged in and with other programs closed. T9 needs a rental that only the owner can approve |
| Chapter 21 and the capstone command are written before T144, T147, T148, T151, and T152 are done, and before slices 1 to 3 are released | The project owner asked for phase 8 on 2026-12-26. The code of the capstone is needed for the full passes of T7 and T9 anyway: they run this command. If the early pass of T7 misses its bar, the design of chapter 21 must change to its fallback, a separate small model for the sound. Nothing is rented, and no number is shown, before T150 and T174 are approved. The chapter stays `draft` until it is measured | Waiting for the trials keeps the owner from seeing the text, the code, and the command. T7 needs the reference laptop, plugged in and with other programs closed |
| Chapters 17 to 20, and the appendices C and G, are written before the slice 4 feedback is reviewed (T179), and before T10 is run and reviewed (T180, T181) | The project owner asked for phase 9 on 2026-12-26, and for phase 10 on 2026-12-27. The appendices depend on no trial. Appendix G is marked as coming until someone has done a complete run (T205). No learner feedback exists yet, because no slice is released. T10 uses the library code of these chapters, so it tests exactly what learners get. If a technique misses its bar, its chapter must show the true result, including "did not help here". No two-GPU number is shown before T192 is decided. All six stay `draft` until they are measured and reviewed | Waiting for the trial keeps the owner from seeing the text and code. T10 needs up to 3 hours for each check on the reference laptop, plugged in and with other programs closed |
| The contribution guide, its tool, and the pull request form (phase 11), and the plan and button score of the pro tier (phase 12), are written before slice 1 is released | The project owner asked for both phases on 2026-12-31. The guide depends on no trial and shows no number. The pro tier stays closed: its command only says that it is coming, and T8 can still change its plan. They describe steps that chapters 01 to 21 have already used | Waiting for the release would leave helpers without a guide while the drafts are open to everyone |

There are no other violations. Principle IX asks for new dependencies and tools to be justified here.

| Addition | Why needed | Simpler option rejected because |
|---|---|---|
| Own build tool and Jupytext | One source must produce four outputs (FR-010) | Hand-copied notebooks and scripts drift apart |
| Own chapter checker | Missing parts and long sentences must be reported automatically (FR-021, FR-056) | Reviewer-only checks miss things across 22 chapters |
| Zensical | The course needs a website view (FR-010) | GitHub pages alone cannot play sound or search well |
| aiohttp | Keyboard, pictures, and sound must flow both ways live (FR-046) | Python's built-in server has no WebSocket |
| PyAV | Read real video files and save clips with sound | Calling `ffmpeg` needs a separate install on three systems |
| transformers, diffusers, and accelerate, in an optional `compare` group | Load T5-small, DINOv2, Descript Audio Codec, and the Wan2.2 autoencoder for comparisons (FR-037, FR-043), and the open model in appendix G. Diffusers refuses to load that model with 16 bits when accelerate is missing | Hand-written loaders for four outside models would be long code that teaches nothing here. One package each would mean four additions. Loading appendix G's model with 32 bits needs twice the memory |
| jsonschema | Shared report cards must be valid (FR-054) | Hand-written checks would duplicate the schema |
| matplotlib | Charts and 2D point plots in most chapters | Drawing charts by hand adds code that teaches nothing here |
| Hand-written `core/`, `world/`, `cli/`, `play/`, `capstone/` | Needed by chapters but outside their subject | Teaching them would break the 60-minute and 5-idea limits |
