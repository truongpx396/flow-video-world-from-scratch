# Hardware notes

What happened when we ran the course on other hardware than our own laptop: what worked, what differed, and how long the trainings take.

## NVIDIA T4, on Kaggle

**Tested on 1 January 2027**, with two Tesla T4 cards (15 GB each), 4 processor cores, Linux, Python 3.12, and PyTorch 2.16. A new Kaggle notebook is free, and gives you the same machine with *Accelerator > GPU T4 x2*.

| What we ran | Result |
|---|---|
| Quick run of every chapter, 00 to 21 | all work on the card |
| Every code cell of every chapter page | all print what the page promises |
| The long runs of 10 chapters, with 3 seeds each | all 30 finished without an error. The times and scores are below |
| The short trials T4, T5, and T6 | T4 and T5 met their early bars, and T6 missed it. See [trials](../trials/README.md#status) |
| The long run of chapter 05, for 10 minutes | we stopped it after 7 minutes and deleted its folder. It went on from its copy, at step 1672 |
| The job `quick check` | **failed at first**, see below. After the fix, it finishes in 3.5 minutes |
| The tests of the library | 653 passed. 2 were skipped, because they wait for results of the capstone |

**What was wrong:** trial T1 stopped with an error at its first score. The graphics card was not the reason. The scores had learned about walls for chapter 13, and the trial did not know that. So T1 was broken on every computer. It is fixed, and a test now checks it.

**What differs from a laptop:** nothing in the results that the pages promise. No test is marked `gpu` yet, so there was nothing extra to run.

### How long do the long runs take?

**Measured**, from start to end, with 3 seeds each. The table shows the slowest seed. Two trainings ran on the machine at the same time, one on each card. Only chapter 18 had both cards for itself.

| Chapter | Minutes for one seed | Memory of the card | All scores |
|---|---|---|---|
| 02 | 1.1 | less than 0.1 GB | [ch02-t4](../results/ch02-t4.json) |
| 03 | 6.1 | 0.7 GB | [ch03-t4](../results/ch03-t4.json) |
| 04 | 24 | 0.7 GB | [ch04-t4](../results/ch04-t4.json) |
| 06 | 3.4 | 0.1 GB | [ch06-t4](../results/ch06-t4.json) |
| 07 | 144.7 | 3.1 GB | [ch07-t4](../results/ch07-t4.json) |
| 15 | 35.3 | 0.4 GB | [ch15-t4](../results/ch15-t4.json) |
| 17 | 54 | 1.4 GB | [ch17-t4](../results/ch17-t4.json) |
| 18 | 1.9 | 4.3 GB | [ch18-two-gpus](../results/ch18-two-gpus.json) |
| 19 | 52 | 3.7 GB | [ch19-t4](../results/ch19-t4.json) |
| 20 | 27.3 | 1.9 GB | [ch20-t4](../results/ch20-t4.json) |

**Estimated** for the other chapters. Each run measured a few of its own steps and calculated the rest. Saving, scoring, and making samples come on top. Chapter 07 took 2 hours 25 minutes instead of the estimated 1 hour 42 minutes, so plan some more time.

| Chapter | Training on one T4 | Memory of the card |
|---|---|---|
| 05 | 5 hours 30 minutes to 6 hours | 1.8 GB |
| 08 | 20 minutes for the first of its 10 models. The others differ a lot, so the total is not known | not shown |
| 09 | 15 minutes to prepare, then 2 times 73 minutes | not shown |
| 10 | 7 hours 50 minutes | 2.2 GB |
| 11 | 2 hours 10 minutes | 3.3 GB |
| 12 | 2 hours 20 minutes | 1.9 GB |
| 13 | 1 hour 50 minutes | 3.3 GB |
| 14 | 1 hour 40 minutes. One seed has finished, after 1 hour 45 minutes | 3.4 GB |
| 16 | 7 hours 30 minutes | 2.8 GB |
| 21 | 9 hours 45 minutes | 2.6 GB |

- **Chapters 07, 08, and 09 first work without showing a time.** They prepare clips, mostly on the processor, and that is slow on a free machine.
- **Chapters 10, 16, and 21 may need two sessions.** A cloud job pauses after 8 hours. Run the same job again to continue.
- **Only chapter 18 uses both cards.** In all other runs, the second T4 is idle. The command `python tools/measure_cloud.py` gives each card its own training.

### What do the scores say?

These are the lowest and highest values of 3 seeds. The page [Expected results](targets.md) lists all scores. **The chapter pages still say "not yet measured"**, because they promise numbers of a laptop. Only chapter 18 shows a number from here: the one for two graphics cards.

| Chapter | Result |
|---|---|
| 02 | 0.971 to 0.981 of the points land on the shape with the normal number of steps, 0.428 to 0.44 with 4 steps, and almost none with 1 |
| 03, 04 | The right object in 1 of the pictures with the U-Net, and in 0.992 to 0.996 with the transformer |
| 07 | `shape` 0.964 to 0.973, `steady` 0.947 to 0.958, `motion` 0.522 to 0.662. On pixels, a training step takes 3.947 to 4.039 times as long |
| 15 | The right pitch in every sound, and `clean` 0.985 to 0.989 |
| 17 | The error predicted from two short runs was at most 7% away from the real one |
| 18 | Two cards reach 0.811 to 0.866 of a perfect speed-up |
| 19 | LoRA learns the triangle with a `shape` of 0.589 to 0.723, and forgets the old objects: 0.026 to 0.087 |
| 20 | With 8 bits, the model file shrinks from 16.411 to 4.77 MB, and the scores stay the same |

**What did not work as hoped.** We have not changed the chapters yet:

- **Chapters 19 and 20 start from a weak model.** Its `motion` is only 0.155 to 0.19 in chapter 19, and 0.182 to 0.195 in chapter 20. A longer training may be needed before these comparisons mean much.
- **The fair pairs of chapter 19 did not beat the random ones.** `motion` rose to 0.24 to 0.324 with fair pairs, and to 0.253 to 0.318 with random pairs. The slow balls from the chapter's experiment did not show up in this run.
- **The step cache of chapter 20 never skipped a step with its limit of 5%.** It saved no time.
- **The window of chapter 17 is slower than full attention here**: 0.094 to 0.098 seconds per step instead of 0.085 to 0.087. The chapter warns that this happens with short videos.
- **The fast attention of chapter 04 is hardly faster here.** The simple version takes 0.997 to 1.144 times as long.

## Not tried yet

- The long runs of chapters 05, 08 to 14, 16, and 21 from start to end with 3 seeds.
- Cards with 24 GB or more, and cards from other companies than NVIDIA.
