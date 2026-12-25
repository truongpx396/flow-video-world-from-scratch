# Appendix E: Hardware and cost

How much computer do you need, and what will a training cost? This page shows how to answer that yourself, before you spend any money.

It contains no list of prices, because prices change every week. Our own measured times are in [Expected results](../../docs/targets.md) and in the [efficiency ledger](../../docs/ledger.md). Numbers that we have not measured yet say so.

## 1. What you need for this course

| You have | What works |
|---|---|
| A laptop without a graphics chip for AI | All pages, exercises, tests, and smoke runs. The laptop runs would take days |
| A Mac with an Apple chip and 16 GB of memory | Everything above, and it is the target for all laptop runs |
| A computer with an NVIDIA card | The same. We have not tested it yet, so please tell us what you find |
| No good computer | A free cloud notebook. [The trials page](../../trials/README.md#on-a-free-cloud-gpu) explains how to start one |

Nothing in chapters 01 to 10 costs money.

## 2. Three limits

Every training meets one of three limits first. Find out which one it is, because the cure is different for each.

- **Memory.** The run stops with "out of memory". Use a smaller batch first. Then try shorter clips, smaller frames, and gradient checkpointing (chapter 08).
- **Calculation.** The graphics chip is busy all the time. Use fewer tokens (chapter 07), fewer bits, or a better optimizer (chapter 08).
- **Data.** The graphics chip waits. Prepare the clips in advance and save them (chapters 07 and 09).

A graphics card has its own memory. An Apple chip shares one memory with all programs. So on a Mac, close the browser before a long run.

## 3. How long will it take?

**The formula:** time = seconds per step × number of steps.

**By hand.** Suppose that you time 10 steps, and one step takes 0.25 seconds. Your settings file asks for 40,000 steps.

- 0.25 × 40,000 = 10,000 seconds
- 10,000 / 3,600 = 2.8 hours

Do not count the first steps. They are slower, because the computer still prepares many things. Every training run in this course does this calculation for you and prints the result before it starts. The setting `run.max_hours` is a hard limit.

What happens if you change something? These rules are good first guesses:

| Change | Time per step |
|---|---|
| Twice the batch | about 2 times |
| Twice the blocks | about 2 times |
| Twice the width | 2 to 4 times |
| Twice as many frames, with split attention | a little more than 2 times |
| Twice the height and the width of the frames | 4 to 16 times, because there are 4 times as many tokens |

They are only guesses. Time a few steps before you believe them.

## 4. What will it cost?

**At home**, you pay for electricity: power in kilowatts × hours × price per kilowatt-hour.

**By hand.** Suppose that a laptop uses 60 watts, a run takes 10 hours, and electricity costs 0.30 per kilowatt-hour. Then 0.06 × 10 × 0.30 = 0.18. That is less than a cup of coffee.

**In the cloud**, you pay by the hour, for as long as the machine exists. You also pay while it does nothing.

cost = (hours to set up + hours of training + hours that you forget) × price per hour

**Before you rent a machine:**

1. Make the smoke run work on your own computer. Never look for bugs on a rented machine.
2. Time a few steps on the rented machine, and calculate the total. Stop if it is too much.
3. Save your progress to a place outside the machine, and test that `--resume` works.
4. Set a limit in hours and an alarm on your phone.
5. Delete the machine at the end. Stopping it is not always enough, because saved disks can cost money, too.

**Cheaper is not always cheaper.** A card that costs twice as much per hour, but is three times faster, saves money. So compare the price of the whole training, not of an hour.

## 5. What do large projects need?

The [resource list](../../docs/resources.md#14-what-training-costs) has a table with costs that other projects reported. They reach from some hours on a laptop to hundreds of thousands of hours on data center cards.

The lesson for you: a **narrow** model, for one small world, is possible on a laptop. A general model that shows everything is not. For that, start from an open model and adapt it.
