# Implementation Plan: Flow-Video-World-from-Scratch Learning Curriculum

**Branch**: `main` (feature `001-video-world-curriculum`) | **Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from [spec.md](./spec.md)

## Summary

Build a 22-chapter course and one small PyTorch library that grow together. A learner starts with flow matching on 2D points and ends with a playable world that makes its own sound.

The technical approach, with evidence in [research.md](./research.md):

- **One source per chapter.** `main.py` generates the notebook, page, script, and library code.
- **One Practice World** with known answers, so every model is scored, not judged by eye.
- **One model that grows**: a video transformer with split attention, then made causal, steerable, fast, and joined with sound.
- **Trials before chapters.** Small experiments test the risky parts before anything is written about them.

## Technical Context

**Language/Version**: Python 3.12

**Primary Dependencies**: PyTorch 2.16, NumPy, Pillow, safetensors, matplotlib. Added only when a slice needs them: aiohttp (slice 3), PyAV (slice 2, for real video files). Contributor tools: Jupytext, pytest, Ruff, jsonschema, Zensical.

**Storage**: plain files (TOML, JSON, Markdown, safetensors). No database.

**Testing**: pytest for correctness, tiny-batch, no-future-leak, and smoke tests. Own checker for chapter parts and readability.

**Target Platform**: Linux, macOS, and Windows. Runs on CPU, CUDA, and Apple graphics.

**Project Type**: course content, a small Python library with a command-line tool, and a static website.

**Performance Goals** (targets, not yet measured): 10 or more frames per second on the reference laptop and 20 or more on a 24 GB GPU (SC-006); at least 90% of actions followed and sound within 100 ms (SC-007); Part II makes training at least 3 times faster (SC-008); few-step model at least 5 times faster than its teacher (SC-009).

**Constraints**: smoke runs under 10 minutes on a CPU. Laptop runs up to 3 hours, or 10 hours for milestone chapters. Capstone limits as in SC-005. Core path works offline after setup. No pretrained parts required on the laptop tier.

**Scale/Scope**: 22 chapters, 8 appendices, 5 milestones, 5 release slices, 4 capstone tiers.

There are no unresolved `NEEDS CLARIFICATION` items. Open performance questions are handled by [trials](#trials).

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1. Updated after the clarifications of the same day. Constitution v2.0.0.*

| Principle | Before design | After design: how it is met |
|---|---|---|
| I. Learner-First Clarity | Pass | Section order and limits are fixed in [chapter-anatomy.md](./contracts/chapter-anatomy.md) and checked by a tool, together with the accessibility rules (FR-065). Flow time is fixed in [config.md](./contracts/config.md) |
| II. See It Early | Pass | The first clip works offline from a bundled model. Samples are saved during every run. Every chapter has a "Break it on purpose" bug |
| III. Honest From-Scratch | Pass | Core packages contain no training framework. Reused parts are listed with a license and a self-built option |
| IV. Runs Small, Scales Clearly | Pass | Each chapter has a smoke run, training chapters 02–16 also have a laptop run, and capstone tiers differ only in settings |
| V. Prove It Correct | Pass | Required test files per chapter. Scorers are tested on real clips and on broken clips |
| VI. Measure, Then Optimize | Pass | Ledger entries are result files, per device, and include techniques that did not help |
| VII. No Unmeasured Numbers | Pass | Chapters can show a course number only through a result file. Trial numbers stay in research.md |
| VIII. Reproducible by Default | Pass | Lockfile, recorded seeds, unknown settings are errors, runs resume |
| IX. Simple, Single-Source | Pass, with additions justified in [Complexity Tracking](#complexity-tracking) | Each library file has one owner. Later chapters add files and never edit earlier ones |
| X. Ship Finished Slices | Pass | Slice order below. The owner approves the pilot, and public feedback is reviewed between slices. Tools are scheduled with the slice that first needs them |

**Result**: no violations. Principles V and VII have no exceptions.

One item needs the owner before other chapters are written: approve the pilot, chapter 02.

## Trials

FR-060 requires evidence before chapters are written. Trials are throwaway code in `trials/`. The bars below are set before the runs. T1, and small early versions of T4 to T6, come first because they could change the shared model.

| # | Question | Pass bar | If it fails | Blocks |
|---|---|---|---|---|
| T1 | Can the laptop train the base video model? Split or full attention? | Within 10 hours: `shape`, `steady`, and `motion` at least 0.9, `speed_ratio` 0.8 to 1.2 | Fewer frames or a larger patch, then correct the spec | Slice 1 |
| T2 | Is the self-built 64×64 autoencoder good enough? | `shape` and `motion` on rebuilt clips at least 0.95, at least 4 times fewer tokens | Less compression | Slice 2 |
| T3 | Do short prompts work? | `prompt` at least 0.9 within 3 hours | Smaller word list | Slice 2 |
| T4 | Does the causal model follow actions and stay stable? | `action` at least 0.9, and `shape` at least 0.8 after 10 seconds | Shorter worlds, more self-rollout training | Slice 3 |
| T5 | Which few-step method works at this size? | 4 steps or fewer, at least 5 times faster, at most a 10% drop | Use the most stable method as the default and report the others | Slice 3 |
| T6 | Can joint sound stay in time? | `sync_ms` under 100 | More sound tokens, or a higher frame rate for sound chapters | Slice 4 |
| T7 | Does the whole laptop capstone fit? | 12 hours, 10 frames per second, on the reference laptop with total memory use under 16 GB | Smaller world, then correct the spec | Slice 4 |
| T8 | Does the CoinRun world fit the pro budget? | 50 hours or US$300, and playable | Use less data or a smaller model | Pro tier only, not a slice |
| T9 | Does the baseline tier fit one 24 GB GPU? | Three runs, each within 24 hours or US$50, 20 frames per second | Reduce size or clip length | Slice 4 |

**State today**: T1 was started on a busy computer and stopped early, so it has no answer yet. Speed measurements favor split attention.

T4 to T6 have two passes. The early pass is small and only asks whether the idea works at all. The full pass uses the bar above.

**Rented hardware.** The capstone testing budget is about US$150 in total, and it covers only the baseline tier (T9). That is three runs at the US$50 limit, with nothing left for a failed one. T9 therefore starts with a short, cheap run that predicts the full time and cost, and the full runs must come in a little under US$50 each to pay for it. **The owner approves the cost before each rental.**

T8 has no budget. The pro tier stays "coming" until someone provides a complete measured run (FR-051).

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
| 15–16 | Sound autoencoder, then a linked sound stream | `sync_ms` |

## Order of work

| Slice | Build first | Then write |
|---|---|---|
| 1 | T1 and the early T4–T6. Minimal tools, Practice World level 1, tested scorers | **Chapter 02 (pilot) → owner's approval** → 01, 03–06, then finish 00 with the chapter 05 model. Appendices A, B, D, F |
| 2 | T2, T3. Level 2, checkpoint download, ledger command | Chapters 07–10, appendices E, H |
| 3 | T4, T5. Levels 3 and 4, live demo | Chapters 11–14 |
| 4 | T6, T7, T9. Level 5, capstone runner, report cards | Chapters 15–16, capstone chapter 21 (laptop and baseline) |
| 5 | Budget planner | Chapters 17–20, appendices C, G |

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
pyproject.toml  uv.lock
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
tools/                       # build_chapters, check_chapters, build_reference
templates/chapter/           # taken from the finished pilot
trials/tNN_name/             # throwaway experiments
results/                     # one JSON file per measured result
artifacts/manifest.toml      # downloadable checkpoints
data/cards/                  # one card per outside dataset
leaderboard/<tier>/          # shared report cards (slice 4)
docs/                        # resources, conventions, glossary, patterns, generated tables
tests/                       # library, world, tools, and contract tests
.github/workflows/
```

**Structure Decision**: a single Python project. The library sits at the root, not under `src/`, so a learner can open a file they have just written without extra folders. Chapters own most library files. Only `core/`, `world/`, `cli/`, `play/`, and `capstone/` are written by hand, because they support learning but are not the subject.

## Complexity Tracking

There are no violations. Principle IX asks for new dependencies and tools to be justified here.

| Addition | Why needed | Simpler option rejected because |
|---|---|---|
| Own build tool and Jupytext | One source must produce four outputs (FR-010) | Hand-copied notebooks and scripts drift apart |
| Own chapter checker | Missing parts and long sentences must be reported automatically (FR-021, FR-056) | Reviewer-only checks miss things across 22 chapters |
| Zensical | The course needs a website view (FR-010) | GitHub pages alone cannot play sound or search well |
| aiohttp | Keyboard, pictures, and sound must flow both ways live (FR-046) | Python's built-in server has no WebSocket |
| PyAV | Read real video files and save clips with sound | Calling `ffmpeg` needs a separate install on three systems |
| jsonschema | Shared report cards must be valid (FR-054) | Hand-written checks would duplicate the schema |
| matplotlib | Charts and 2D point plots in most chapters | Drawing charts by hand adds code that teaches nothing here |
| Hand-written `core/`, `world/`, `cli/`, `play/`, `capstone/` | Needed by chapters but outside their subject | Teaching them would break the 60-minute and 5-idea limits |
