# Phase 1 Data Model: Flow-Video-World-from-Scratch

**Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md) | **Research**: [research.md](./research.md)

Everything is stored in plain files (TOML, JSON, Markdown). There is no database.

## 1. Chapter: `chapters/chNN_slug/chapter.toml`

| Field | Type | Rules |
|---|---|---|
| `id`, `slug`, `title` | text | `id` is `chNN` or `appX` and matches the folder |
| `part` | `0`, `I`–`V`, `appendix` | matches the Chapter Map |
| `slice` | 1–5 | release slice |
| `status` | see below | only `released` chapters may be linked |
| `goals` | list, 3–5 | each starts with a verb |
| `ideas` | list, at most 5 | new core ideas, each a glossary term (FR-005) |
| `needs` | list of chapter ids | direct dependencies, no cycles |
| `tracks` | four values | `required`, `optional`, or `skip` for `laptop`, `single_gpu`, `scale_up`, `practitioner` |
| `milestone` | 1–5, optional | chapters 05, 10, 12, 14, 16 |
| `runs` | list | per settings file: hardware, result id. Time, memory, and cost come from the result |
| `exports` | list of library files | each library file has exactly one owner |
| `starts_from` | list of checkpoint ids | must be in the manifest (FR-007) |
| `real_model_links` | list, at least 1 | exempt: chapters 00 and 01 (FR-013) |
| `references` | list, at least 3 | existing headings in `docs/resources.md` |
| `last_checked` | date | at most 6 months old when released (SC-014) |

**Appendices** use the same record in `appendices/appX_slug/chapter.toml`, with only `id`, `slug`, `title`, `part`, `slice`, `status`, `references`, and `last_checked`.

**Status:** `planned → draft → ready → released`. A released chapter becomes `stale` after 6 months or when a check fails, and returns to `released` once fixed.

- `draft`: may be merged if its tests pass. Never linked from learner pages.
- `ready`: every item of the constitution's Definition of Done holds.
- `released`: the project owner has released its slice.

Study time and reading time are measured by the build tool and the public feedback form, not typed in by hand.

## 2. Trial: `trials/tNN_name/`

A short experiment that answers one question before chapters are written (FR-060).

| Field | Rules |
|---|---|
| `question` | one sentence |
| `pass_bar` | numbers (`min`, `max`) chosen **before** the run. May have an `early` and a `full` part |
| `fallback` | what changes if it fails |
| `blocks` | slices or chapters that wait for it |
| `outcome` | `open`, `passed`, `failed`, or `changed` (target corrected in the spec) |
| `result` | id in `results/`, empty while the trial is open |

Trial code is throwaway. It never moves into chapters unchanged.

## 3. Result: `results/<id>.json`

Defined in [contracts/results-and-checkpoints.md](./contracts/results-and-checkpoints.md). A Target in the spec's sense is a result id plus its accepted range, listed in the generated `docs/targets.md`.

## 4. Checkpoint: `artifacts/manifest.toml`

Defined in the same contract. Belongs to one result and may start many chapters.

## 5. Practice World clip

Defined in [contracts/practice-world.md](./contracts/practice-world.md). Clips are generated when needed and not stored, except small previews. The capstone is the one exception: its stage `data` saves all training clips in the run folder, because several stages read them again.

## 6. Library module: `flowworld/**.py`

| Rule | Detail |
|---|---|
| Owner | One chapter writes each module through export cells. `core/`, `world/`, `cli/`, `play/`, and `capstone/` are written by hand |
| Order | A module may import only from chapters it depends on |
| Change | Later chapters add new modules and never edit earlier ones. The `compare=` tag shows learners the difference |

## 7. Failure example: `failures.toml` in a chapter

| Field | Rules |
|---|---|
| `id`, `title` | unique |
| `bug` | the one-line change that causes it |
| `looks_like` | plain words (`text`) plus a preview file (`preview`) |
| `loss_looks` | `normal`, `high`, `explodes`, or `too good` |
| `caught_by` | the test or score that detects it |
| `fix` | one or two sentences |

The gallery page is generated from these files (FR-012).

## 8. Ledger entry

A result with `kind = "ledger"` plus: `technique`, `chapter`, `baseline_id`, `speed_ratio`, `memory_ratio`, `quality_change`, and `helped` (`yes`, `no`, or `depends`). Entries that did not help stay in the table (Principle VI). Results are listed per device, because gains differ between devices.

## 9. Pattern: a section in `docs/patterns.md`

Fixed fields: problem, pattern, where it is used, measured benefit (a result id or "not measured"), when not to use it (FR-047).

## 10. Reused part: `flowworld/components.toml`

| Field | Rules |
|---|---|
| `id`, `source`, `revision` | exact version |
| `purpose` | `video_compression`, `sound_compression`, or `text_understanding` (FR-053). `training_features` is allowed in chapter 08 only. `evaluation` may only score results, in the pro tier. `practitioner` is allowed in appendix G only. The default capstone never trains or generates with these last three |
| `license`, `limits` | regional or commercial limits in plain words |
| `taught_in` | chapter that explains it |
| `scratch_option` | the learner-built replacement |

## 11. Dataset card: `data/cards/<id>.md`

Source, revision, size, license, limits, how it was collected, an alternative, and which chapters use it.

## 12. Report card

Defined by [contracts/report-card.schema.json](./contracts/report-card.schema.json). Shared cards live in `leaderboard/<tier>/<name>.json`.

## How the records connect

```text
Trial ──produces──▶ Result ◀──quoted by── Chapter ──owns──▶ Library module
                      ▲                     │  │
                      │                     │  └─has─▶ Failure example ─▶ gallery
             Checkpoint (made by a run)◀──starts from
Result(kind=ledger) ─▶ efficiency ledger      Capstone run ─▶ Report card ─▶ leaderboard
```
