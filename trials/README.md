# Trials

Small experiments that answer one question each before chapters are written. The code is throwaway: it never moves into chapters unchanged, and its numbers are never shown to learners. T2, T3, T7, and T10 were written after their chapters, so they use code of the chapters. [plan.md](../specs/001-video-world-curriculum/plan.md#complexity-tracking) explains why.

Each folder has a `trial.toml` with the question and the pass bar. The bar is written **before** the run. The full list is in [plan.md](../specs/001-video-world-curriculum/plan.md#trials).

```bash
uv run python trials/t01_base_video/run.py --attention split --minutes 600
uv run python trials/t01_base_video/run.py --attention full --minutes 600
uv run python trials/t02_frame_autoencoder/run.py --what autoencoder --minutes 30
uv run python trials/t02_frame_autoencoder/run.py --what simple --minutes 600
uv run python trials/t02_frame_autoencoder/run.py --what fast --minutes 600
uv run python trials/t02_frame_autoencoder/run.py --what compare
uv run python trials/t03_prompts/run.py --minutes 180
uv run python trials/t04_actions/run.py --minutes 15
uv run python trials/t05_few_steps/run.py --minutes 15
uv run python trials/t06_sound/run.py --minutes 15
uv run python trials/t07_laptop_capstone/run.py --minutes 60
uv run python trials/t07_laptop_capstone/run.py --what speed --size laptop
uv run python trials/t10_pro/run.py --what base --minutes 180
uv run python trials/t10_pro/run.py --what object --minutes 180
uv run python trials/t10_pro/run.py --what judge --minutes 180
uv run python trials/t10_pro/run.py --what bits
uv run python trials/t10_pro/run.py --what experts --minutes 180
```

Run them one at a time, plugged in, with other programs closed. Each one stops early when it meets its bar, and stops when the battery falls below 50%. `--minutes 0.3` is a quick test that everything works.

## Pause and continue

Add `--resume` to continue a run. The same command also starts it when nothing is saved yet:

```bash
uv run python trials/t01_base_video/run.py --attention split --minutes 600 --resume
```

- A run is saved about every 5 minutes. After a pause it continues as if it had never stopped.
- `--session-minutes 120` pauses after two hours. `--minutes` stays the total over all sessions.
- Without `--resume`, the earlier run is kept under another name, such as `t04-early-old-1`.
- `summary.json` in the run's folder holds the scores, steps, minutes, and the name of the chip.

## On a free cloud GPU

[cloud_start.ipynb](../notebooks/cloud_start.ipynb) runs the trials on Google Colab or Kaggle and saves the results:

- [Open it in Colab](https://colab.research.google.com/github/truongpx396/flow-video-world-from-scratch/blob/main/notebooks/cloud_start.ipynb)
- [Open it in Kaggle](https://www.kaggle.com/kernels/welcome?src=https://github.com/truongpx396/flow-video-world-from-scratch/blob/main/notebooks/cloud_start.ipynb)

**What a cloud run can answer:** the scores of T1 and of the early passes of T4, T5, and T6. **What it cannot answer:** whether T1 fits into 10 hours and 16 GB on the laptop. For the time, multiply the steps that the cloud run needed by the seconds per step on the laptop. Use the same batch size for both. The memory must be measured on the laptop.

## Status

All outcomes are still **open**. The early bars of T4 and T5 have been met, and half of the one of T6, but no full bar. T10 has met most parts of its bar.

- **T1, split attention**: one try, on battery and with other programs open. It ended after 52 minutes at `shape` 0.77, `steady` 0.49, `motion` 0.14. (Earlier, this page said 0.15, 0.26, and 0.05. Those scores were wrong: they counted a haze of 1 out of 255 on the black background, which nobody can see. The scores now ignore light below 12 out of 255. The saved clips were scored again. The pass bars did not change.) The first 8 minutes gave 2,804 steps, but the next 44 only 950, so the run was disturbed. It says nothing about the 10-hour question. It must be repeated under the conditions above.
- **The model of all trials now starts with small label and action numbers** (`std=0.02`, as in the original DiT code). Before, they were 50 times larger. The gates of the blocks then opened too fast, and the model learned almost nothing at first. In a small test on one clip, the loss after 200 steps was 0.70 instead of 1.04. The T1 try above used the old start, so start T1 again without `--resume`.
- **T4, early pass: met** on 1 January 2027, on a free T4 card, with one seed. After 6 minutes, `action` was 1.0. The bar is 0.6. The full pass has not been run.
- **T5, early pass: met by one method**, on the same day and card, with one seed. Self-rollout kept 0.97 of the teacher's score with 4 steps. The bar is 0.7. The other two methods need a finished T1 model, so they have not been run.
- **T6, early pass: met when time runs forward only, and missed with whole clips.** This was on 2 January 2027, on a free T4 card, with one seed and 3 hours for each version. The bar is 120 ms.

  | Version | Sound and picture are apart by | Clear impacts in 48 new clips | Steps |
  |---|---|---|---|
  | time runs forward only | 101 ms | 31 | 89,305 |
  | whole clips | 264 ms | 25 | 101,138 |
  | real clips with the sound of another clip (chance) | 329 ms | | |

  - The forward version met the bar in its last two tests, with 98 and 101 ms. In the 15 minutes before that, its scores jumped between 102 and 135 ms. So the result is close to the bar, and one seed is not much.
  - **Nobody knows yet why whole clips are so much worse.** They were still improving slowly when the time was over. The full bar, 100 ms with whole clips, is far away.
  - The first try, with 30 minutes for each version, was too short: it had only 7 and 14 clear impacts.
- **T1 with full attention, T2, and T3**: only quick tests that the code runs.
- **T7**: only quick tests that the code runs. It has not learned anything yet. One speed test, on battery and with other programs open, predicted 7 hours and 51 frames per second for the laptop tier. The whole computer used 18.1 GB, which is above the limit of 16 GB, but other programs were part of it. The test counts for nothing until it is repeated under the conditions above.
- **T9**: planned, but not approved and not run. Its [trial.toml](t09_baseline_capstone/trial.toml) has the command and the limits. Nobody rents a machine before the owner approves the cost.
- **T10: four of five checks have run** on 2 January 2027, on a free T4 card, with one seed. The bars are in its [trial.toml](t10_pro/trial.toml).

  | Check | Result | Bar | Met? |
  |---|---|---|---|
  | The first model | `motion` 0.797 after 50,342 steps and 140 minutes | at most 3 hours | yes |
  | A new object from 200 clips | `shape` of the triangles 0.938, after 20 minutes | at least 0.8 | yes |
  | Tuning with a judge | `motion` rose by 0.113 | at least 0.02 | yes |
  | The same tuning | `speed_ratio` fell from 0.861 to 0.559 | at least 0.8 | **no** |
  | 8 bits per weight | 29% of the memory, and scores at most 0.2% lower | 50%, and 5% | yes |
  | 4 bits per weight, with care | 18% of the memory, and scores up to 6.3% lower | 50%, and 5% | **no** |
  | Experts | not run yet | | |

  - **Training longer helps a lot.** `motion` was 0.143 after 7,247 steps, 0.31 after 14,458, and 0.677 after 32,422. So chapters 19 and 20 now train for 32,000 steps instead of 8,000.
  - **The model forgot the old objects completely.** Their `shape` fell from 0.96 to 0. Chapter 19 now has an experiment that mixes old clips in.
  - **Fair pairs slow the harm down, but do not stop it.** After 5 rounds, `speed_ratio` was 0.749 with fair pairs and 0.672 with random ones. After 10 rounds with fair pairs, it was 0.559. So stopping early matters, too.
- T5 needs a finished T1 model and a finished T4 model as teachers, so run those first.
