# Patterns Handbook

Good habits that save time, money, and frustration. Each one says when **not** to use it. The list grows as chapters need new ones.

## Memorize one small batch first

- **Problem**: a long training run fails, and you do not know if the idea, the data, or the code is wrong.
- **Pattern**: train on 4 to 16 fixed examples until the loss is nearly 0. If that fails, there is a bug. Fix it before you train longer.
- **Where it is used**: every chapter that trains a model has a test for it, called `test_tiny_batch.py`.
- **Measured benefit**: not measured.
- **When not to use it**: to judge quality. A model that knows 8 examples by heart has not learned anything general.

## Test against a trusted version

- **Problem**: bugs in these models rarely crash. They only make the result a little worse.
- **Pattern**: compare each new part with something you trust: a value worked out by hand, or PyTorch's own version. Give both the same input, and expect the same output.
- **Where it is used**: `test_correct.py` in every chapter with new code, and all tests of the Practice World.
- **Measured benefit**: not measured.
- **When not to use it**: when the two versions are meant to differ. Then test one property that must hold, such as "a guidance of 1 changes nothing".

## Change one thing at a time

- **Problem**: you change the learning rate, the model, and the data together. The result improves, and you cannot say why.
- **Pattern**: keep one simple version as the baseline. Change one setting, run both with the same seeds, and write down the difference. Keep the change only if it helps.
- **Where it is used**: every comparison in the course. Settings files make it easy, because each run saves all its settings.
- **Measured benefit**: not measured.
- **When not to use it**: when two settings belong together. A larger batch often needs another learning rate, so change them as a pair and say so.

## Look at samples, not only at the loss

- **Problem**: the loss falls nicely, but the clips are wrong. In flow matching, the loss stays above 0 even for a perfect model, so its value says little.
- **Pattern**: save a few samples at regular times during training. Always use the same seeds, so that you compare like with like. Then add scores with known answers.
- **Where it is used**: every training run saves into `samples/`. Chapter 06 explains the scores.
- **Measured benefit**: not measured.
- **When not to use it**: as your only evidence. Eight nice clips can be luck, so confirm with scores over many clips.

## Make it correct, then measure, then make it fast

- **Problem**: you make a model faster and break it at the same time. Or you spend a week on a part that takes 2% of the time.
- **Pattern**: write the simple version first, and test it. Then measure where the time goes. Change only the slowest part, and test that the answer stays the same.
- **Where it is used**: every fast version in the course has a test called `test_same_answer.py`. Chapter 08 starts with a stopwatch.
- **Measured benefit**: not measured. But the first efficiency ledger showed that our "fast attention" saved no memory. PyTorch had silently used its slow way, and no test had noticed.
- **When not to use it**: when the simple version is so slow that you cannot test it at all. Then test it on a tiny example.

## Save compressed clips once and reuse them

- **Problem**: the same clips go through the same encoder in every training run.
- **Pattern**: compress all clips once and save the result. Save a fingerprint of the encoder with it, so that old files are refused after any change.
- **Where it is used**: chapter 07, in `flowworld/data/latent_cache.py`.
- **Measured benefit**: not measured.
- **When not to use it**: when you change each clip at random in training, such as flips or crops. Or when the clips are made on the fly and the encoder is tiny.

## Estimate the cost before you train

- **Problem**: after a night of training, you find out that the run needs four more nights.
- **Pattern**: time a few steps, and multiply by the number of steps. Print the result before the run starts, and set a hard limit in hours.
- **Where it is used**: every training run prints its expected time, and `run.max_hours` stops it cleanly. Appendix E shows the calculation.
- **Measured benefit**: not measured.
- **When not to use it**: for runs of a minute. Just start them.

## Try ideas at small scale first

- **Problem**: a new idea fails, but you only learn it after an expensive run.
- **Pattern**: test the idea with a small model, small frames, and a clear goal that you write down **before** the run. Spend more only if it reaches the goal.
- **Where it is used**: the [trials](../trials/README.md) and the smoke settings of each chapter.
- **Measured benefit**: not measured.
- **When not to use it**: for effects that appear only in large models. A small test can then say "no" to a good idea. Look for reports from larger models first.

## Keep settings, data, and checkpoints together

- **Problem**: you find a good model from last month, and nobody knows how it was made.
- **Pattern**: save the settings, the seed, and the version of the data inside each checkpoint. Refuse to continue a run with other settings.
- **Where it is used**: `flowworld/core/checkpoint.py` and every run folder.
- **Measured benefit**: not measured.
- **When not to use it**: never skip it. It costs a few lines of text.

## Start from a good first guess

- **Problem**: the loss stands still for hundreds of steps, although the code is right.
- **Pattern**: ask what the best answer is if you know nothing about the example. Let the new model start with that answer. For dark videos this is "all black". For data in a normal range, it is 0.
- **Where it is used**: the decoder in chapter 07 and `first_guess` in chapter 10.
- **Measured benefit**: not measured in a full run. In a small test on four pictures, the loss was 0.26 after 40 steps instead of 1.05.
- **When not to use it**: when you do not know the average of your data. Measure it first, or bring the data to a normal range.

## Prove that nothing leaks from the future

- **Problem**: a model that makes frame after frame can see its own answer in the training, through a mistake in the mask. The loss looks great, and the videos are useless.
- **Pattern**: change one frame, one button, or the noise of one frame. Compare all answers before and after. No answer for an earlier frame may change, not even in the last digit. Do this without training, for each frame number, and for reading and drawing.
- **Where it is used**: `test_no_future_leak.py` in the chapters 11, 12, and 13.
- **Measured benefit**: not measured. But this test found a mistake in our own chapter 11 while we wrote it. The notes of the first frame were thrown away too early.
- **When not to use it**: for models that draw the whole clip at once. There, looking at later frames is allowed.

## Cut long work into stages that know their sources

- **Problem**: a run of many hours stops in the middle. Or worse: you change one early part, go on with old files, and nothing complains.
- **Pattern**: cut the work into stages that leave files. Each stage saves a fingerprint of everything that it was made from. Before a stage starts, compare. If all are equal, skip it. If not, run it again, and also all stages after it.
- **Where it is used**: `flowworld capstone` in chapter 21, and the saved latents of chapter 07.
- **Measured benefit**: not measured. But a test found a mistake in our own first version. After a new sound autoencoder, one stage was skipped, because it looked only at the stage directly before it. So always compare **all** sources.
- **When not to use it**: for work of a few minutes. Just start from the beginning.

## Watch a second score that the training does not see

- **Problem**: you train a model to please a judge. The score rises, but the videos get worse. The model has found a trick, such as objects that hardly move.
- **Pattern**: before you start, ask how a lazy model could get a high score. Measure exactly that, and never use it in the training. Stop when the second score falls below a limit that you have set before.
- **Where it is used**: chapter 19. The judge likes smooth motion, and the second score is the speed.
- **Measured benefit**: not measured.
- **When not to use it**: when the training sees the right answer directly, as in normal flow matching. There is no judge that can be fooled.

## Compare with the simplest way that costs the same

- **Problem**: a clever trick makes the model twice as fast, and the videos stay nearly as good. But maybe half the steps would do the same, without any trick.
- **Pattern**: for each trick, find the simplest way to save the same work: fewer steps, a smaller model, or a shorter training. Compare the quality at **equal cost**. Keep the trick only if it wins.
- **Where it is used**: the step cache in chapter 20, and the two specialists in chapter 17.
- **Measured benefit**: not measured. But in our small tests, neither of these two beat the simple way at first. A smarter cache, the last exercise of chapter 20, did.
- **When not to use it**: when the trick changes something that the simple way cannot change, such as the memory of one card.

## Translate a foreign model in one place

- **Problem**: an open model counts the time the other way round, or its arrow points to the noise. You fix this in the training, forget it in the sampling, and nothing crashes. The videos are just bad.
- **Pattern**: write the habits of the model into a small table: the order of the numbers, the direction of the time, and the direction of the arrow. Then put one small adapter around the model. Everything outside follows your own habits.
- **Where it is used**: appendix G, for the open model Wan 2.1.
- **Measured benefit**: not measured.
- **When not to use it**: when you only run the model with its own program. Then its habits do not touch your code.
