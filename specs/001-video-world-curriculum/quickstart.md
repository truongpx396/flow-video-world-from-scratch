# Quickstart and Validation Guide

These checks prove that each release slice works. They follow [contracts/cli.md](./contracts/cli.md). They describe the finished slices, so some of them cannot pass yet. The [changelog](../../CHANGELOG.md) says which ones, under "Quickstart check".

## Before you start

- Python 3.12, `uv`, `git`, and about 5 GB of free disk space for slice 1
- Slices 1 to 4: the reference laptop named in the spec, or a similar one with at least 16 GB. Others may be slower
- Baseline and pro checks: one 24 GB GPU, or one data-center GPU

```bash
git clone https://github.com/truongpx396/flow-video-world-from-scratch.git
cd flow-video-world-from-scratch
uv sync
```

## Slice 1: a first video model

| # | Do this | Expect | Covers |
|---|---|---|---|
| 1 | `uv run flowworld doctor` | Hardware, a suggested track, and anything that will not run | US1 |
| 2 | Disconnect from the network, then `uv run flowworld clip` | A clip opens. From clone to clip takes under 30 minutes | SC-001 |
| 3 | `uv run pytest tests/world` | Real clips score at least 0.99, and every deliberately broken clip fails its score | FR-022 to FR-025 |
| 4 | Run chapter 02's `summary.py` with `smoke.toml` | Finishes in under 10 minutes on a CPU. The hand-worked step matches | FR-027 |
| 5 | Run chapter 05's `summary.py` with `laptop.toml` | Finishes within 10 hours. Scores fall inside the range in `docs/targets.md` | FR-028 |
| 6 | Stop that run halfway, then add `--resume` | It continues from the last save | FR-029 |
| 7 | Run chapter 06's broken examples | Each one matches its picture in the failure gallery | FR-012 |

## Slice 2: efficient and controllable

| # | Do this | Expect | Covers |
|---|---|---|---|
| 8 | `uv run flowworld ledger` | A table of speed, memory, and quality for this machine, including techniques that did not help | FR-049, SC-008 |
| 9 | Run chapter 10 with the prompt "a red ball and a blue square, fast" | A matching clip and a `prompt` score in range | US2 |

## Slice 3: a playable world

| # | Do this | Expect | Covers |
|---|---|---|---|
| 10 | `uv run pytest -k no_future_leak` | Changing a later frame never changes an earlier one | US3 |
| 11 | Run chapter 13's comparison | A chart of quality over time for each training method | US3 |
| 12 | `uv run flowworld play` | The world reacts to keys. The page shows at least 10 frames per second on the reference laptop | US4, SC-006 |

## Slice 4: sound and the capstone

| # | Do this | Expect | Covers |
|---|---|---|---|
| 13 | Run chapter 16 | Whole clips with sound, and `sync_ms` below 100 | US5, SC-007 |
| 14 | `uv run flowworld capstone --tier smoke` | Every stage runs, in under 30 minutes | SC-005 |
| 15 | `uv run flowworld capstone --tier laptop` | Finishes within 12 hours, under 16 GB of total memory use, with a demo and a valid report card. The same model follows actions and makes sound | US6, SC-007 |
| 16 | The same with `--tier baseline` on a 24 GB GPU | Within 24 hours or US$50 | SC-005 |

## Slice 5: pro

| # | Do this | Expect | Covers |
|---|---|---|---|
| 17 | `uv run flowworld plan --hours 24 --gpu rtx4090` | Model size, data size, time, and cost, with assumptions shown | US7 |
| 18 | `uv run flowworld capstone --tier pro` on one data-center GPU | Before the tier is released: a clear "coming" message. After: within 50 hours or US$300, with a playable recorded-game world | FR-051, SC-005 |
| 19 | Follow appendix G on a 24 GB GPU | Before appendix G is released: a clear "coming" note. After: a fine-tuned open video model within the measured time | US8 |

## Every change

```bash
uv run ruff check .
uv run python tools/build_chapters.py --check     # generated files match their sources
uv run python tools/build_reference.py --check    # targets, gallery, and ledger match results
uv run python tools/check_chapters.py             # parts, readability, links, licenses
uv run pytest -m "not gpu and not network"
```

All must pass on Linux, macOS, and Windows. Before each release, the same tests and the smoke runs also run on one NVIDIA GPU through `notebooks/cloud_start.ipynb`. To test the checker itself, remove a chapter's quiz, then a picture's text description: each time the check must fail and name the missing part (US9, FR-065).
