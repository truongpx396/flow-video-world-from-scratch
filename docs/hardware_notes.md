# Hardware notes

What happened when we ran the course on other hardware than our own laptop: what worked, what differed, and how long the trainings take.

## NVIDIA T4, on Kaggle

**Tested on 1 January 2027**, with two Tesla T4 cards (15 GB each), 4 processor cores, Linux, Python 3.12, and PyTorch 2.16. A new Kaggle notebook is free, and gives you the same machine with *Accelerator > GPU T4 x2*.

| What we ran | Result |
|---|---|
| Quick run of every chapter, 00 to 21 | all work on the card |
| Every code cell of every chapter page | all print what the page promises |
| The long run of chapter 18, on two cards | finished in 2 minutes. Two cards reached 82% of a perfect speed-up (one run) |
| The long run of chapter 05, for 10 minutes | we stopped it after 7 minutes and deleted its folder. It went on from its copy, at step 1672 |
| The job `quick check` | **failed at first**, see below. After the fix, it finishes in 3.5 minutes |
| The tests of the library | 653 passed. 2 were skipped, because they wait for results of the capstone |

**What was wrong:** trial T1 stopped with an error at its first score. The graphics card was not the reason. The scores had learned about walls for chapter 13, and the trial did not know that. So T1 was broken on every computer. It is fixed, and a test now checks it.

**What differs from a laptop:** nothing in the results that the pages promise. No test is marked `gpu` yet, so there was nothing extra to run.

### How long do the long runs take?

These are **estimates**. Each run measured a few of its own steps and calculated the rest. Nobody has finished these trainings yet, except chapter 18. Saving, scoring, and making samples come on top. Two programs shared the machine during most of these measurements, so your run can be a little faster.

| Chapter | Training on one T4 | Memory of the card |
|---|---|---|
| 02 | 1 minute | less than 0.1 GB |
| 03 | 10 minutes | 0.7 GB |
| 04 | 30 minutes | 0.5 GB |
| 05 | 5 hours 30 minutes to 6 hours | 1.8 GB |
| 06 | 4 minutes | 0.1 GB |
| 07 | 7 minutes to prepare, then 1 hour 35 minutes | 2.0 GB |
| 08 | 20 minutes for the first of its 10 models. The others differ a lot, so the total is not known | not shown |
| 09 | 15 minutes to prepare, then 2 times 73 minutes | not shown |
| 10 | 7 hours 50 minutes | 2.2 GB |
| 11 | 2 hours 10 minutes | 3.3 GB |
| 12 | 2 hours 20 minutes | 1.9 GB |
| 13 | 1 hour 50 minutes | 3.3 GB |
| 14 | 1 hour 40 minutes | 3.4 GB |
| 15 | 30 minutes | 0.2 GB |
| 16 | 7 hours 30 minutes | 2.8 GB |
| 17 | 35 minutes, after the first of its experiments | not shown |
| 18 | 2 minutes on two cards, measured | not shown |
| 19 | 55 minutes | not shown |
| 20 | 25 minutes | not shown |
| 21 | 9 hours 45 minutes | 2.6 GB |

- **Chapters 07, 08, and 09 first work without showing a time.** They prepare clips, mostly on the processor, and that is slow on a free machine.
- **Chapters 10, 16, and 21 may need two sessions.** A cloud job pauses after 8 hours. Run the same job again to continue.
- **Only chapter 18 uses both cards.** In all other runs, the second T4 is idle.

## Not tried yet

- The long runs from start to end, except chapter 18.
- Cards with 24 GB or more, and cards from other companies than NVIDIA.
