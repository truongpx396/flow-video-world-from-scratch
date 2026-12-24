# Trials

Small experiments that answer one question each before chapters are written. The code is throwaway: it never moves into chapters unchanged, and its numbers are never shown to learners.

Each folder has a `trial.toml` with the question and the pass bar. The bar is written **before** the run. The full list is in [plan.md](../specs/001-video-world-curriculum/plan.md#trials).

```bash
uv run python trials/t01_base_video/run.py --attention split --minutes 600
uv run python trials/t01_base_video/run.py --attention full --minutes 600
uv run python trials/t04_actions/run.py --minutes 15
uv run python trials/t05_few_steps/run.py --minutes 15
uv run python trials/t06_sound/run.py --minutes 15
```

Run them one at a time, plugged in, with other programs closed. Each one stops early when it meets its bar, and stops when the battery falls below 50%. `--minutes 0.3` is a quick test that everything works.

## Status

All outcomes are still **open**. No bar has been met yet.

- **T1, split attention**: one try, on battery and with other programs open. It ended after 52 minutes at `shape` 0.15, `steady` 0.26, `motion` 0.05. The first 8 minutes gave 2,804 steps, but the next 44 only 950, so the run was disturbed. It says nothing about the 10-hour question. It must be repeated under the conditions above.
- **T1, full attention, T4, T5, T6**: only quick tests that the code runs.
- T5 needs a finished T1 model and a finished T4 model as teachers, so run those first.
