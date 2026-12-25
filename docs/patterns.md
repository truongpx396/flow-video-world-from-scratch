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
