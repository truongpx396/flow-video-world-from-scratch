# Appendix G: Fine-tune an open video model, and turn it into a world

You take a video model that others have trained on many graphics cards. You teach it something new on **one** graphics card. Then you change it so that it looks only back and listens to buttons.

> **Coming.** Nobody has done a complete run of this recipe yet. So we do not know its time, its cost, and how good the result is. All of its code is tested, but with tiny models. [Section 8](#8-what-we-have-tested) says exactly what we know. If you try it, please tell us what you find.

You need chapters 02, 05, 11, 12, and 19. This page does not explain their ideas again.

## 1. What you need

| Part | Size |
|---|---|
| A graphics card from NVIDIA with 24 GB of memory | not yet measured. This is the size that we plan for |
| Space on the disk for the model | about 30 GB. The largest part, 23 GB, is the network that reads the text |
| Your own clips | 20 to 200, each with a short text |
| Time and cost | not yet measured |

Install the optional packages first:

```bash
uv sync --group compare
```

## 2. Why this model?

We chose **Wan 2.1 with 1.3 billion weights**.

- **You may use it.** Its license is Apache-2.0, for the code and for the weights. The exact version is in `flowworld/components.toml`.
- **It is small.** Its authors say that it needs about 8 GB of graphics memory to make a clip. So there is room for training on a card with 24 GB.
- **Others have done it.** [Self Forcing](https://github.com/guandeh17/Self-Forcing) and [minWM](https://github.com/shengshu-ai/minWM) turned this same model into a world model. You can compare your work with theirs.

Larger models make better videos. The recipe stays the same, but the training needs more memory. [Appendix C](../appC_model_map/README.md) shows other choices.

## 3. The model has other habits

Each open model has its own habits. If you mix them up, nothing crashes. The training only makes the model worse. So write them down first:

| Question | This course | Wan 2.1 |
|---|---|---|
| Order of the numbers | clip, **time, channels**, height, width | clip, **channels, time**, height, width |
| Flow time | 0 is noise, and 1 is the finished video | 1000 is noise, and 0 is the finished video |
| The arrow points | to the data | to the noise |
| Flow times in the sampling | `t / (t + 3 × (1 - t))` | the same, called `shift` or `flow_shift` |

The class `OpenVideoModel` in [open_model.py](open_model.py) translates. These are its most important lines:

```python
noise = 1000 * (1 - t)
answer = self.wan(x_t.transpose(1, 2), noise, words, return_dict=False)[0]
return -answer.transpose(1, 2)
```

Behind this small wall, everything from the chapters works without a change: the losses, the add-on tables, and the test for the future.

**By hand.** Your flow time is 0.25, so a quarter of the way is done. Then Wan must hear 1000 × (1 - 0.25) = 750.

## 4. Prepare your clips

**No clips yet?** This command makes 40 clips of the Practice World, with texts and buttons. You need no license for them, and you know exactly what is right:

```bash
uv run --group compare python appendices/appG_practitioner/finetune.py practice clips/
```

**Your own clips:** put each video in one folder, with a text file of the same name:

```text
clips/robot-1.mp4
clips/robot-1.txt            a small toy robot walks over a table
clips/robot-1.buttons.txt    0 0 0 4 4 4 ...   (only for a world, see section 7)
```

Three rules matter more than any setting:

1. **Change everything except the new thing.** If your robot always stands on the same table, the model learns the table, too (chapter 19).
2. **Write the same words for the same thing.** Choose a name that the model does not know yet, such as "practice world".
3. **Use only clips that you may use.** Ask people before you film them. See [responsible use](../../docs/responsible_use.md).

Then compress everything once. The large text network and the autoencoder are not needed after this step:

```bash
uv run --group compare python appendices/appG_practitioner/finetune.py prepare clips/ clips.safetensors
```

The command also rebuilds your first clip as `clips.check.mp4`. **Look at it.** If something important is missing there, no training can bring it back. Then use larger frames, or a larger object.

The normal size is 480 × 480 pixels with 33 frames, about two seconds. For wide videos, add `--width 832`. The number of frames must be 1, 5, 9, and so on, because the autoencoder joins 4 frames and leaves the first one alone.

## 5. Train

```bash
uv run --group compare python appendices/appG_practitioner/finetune.py train clips.safetensors runs/my-model
```

The model stays frozen. Only small add-on tables learn, 10 in each block. The code is short, because the parts come from the chapters:

- `add_lora` from chapter 19 adds the tables.
- Gradient checkpointing from chapter 08 saves memory.
- `early_times` from chapter 12 practices more near the noise, where the large forms are decided.
- In one of ten steps, the model gets no text. The guidance needs this (chapter 03).

After a few steps, the command says how long the run will take. It saves the tables every ten minutes. With `--resume`, it goes on from the last saved tables. `--hours` is a hard limit, so a rented card cannot surprise you.

**If the memory is full**, try these in order: fewer frames (`--frames 17`), then smaller frames (`--height 320 --width 320`), then a smaller `--rank`. You must prepare the clips again after the first two.

## 6. Look at the result

```bash
uv run --group compare python appendices/appG_practitioner/finetune.py sample runs/my-model "practice world: a red ball, fast"
```

You get two videos from the same noise: `before.mp4` and `after.mp4`. Ask four questions:

1. **Did it learn the new thing?** Compare with your clips.
2. **Can it mix?** Ask for the new thing in a place that is in none of your clips.
3. **What did it forget?** Ask for something normal, such as "a cat on a sofa". It should look as good as before.
4. **Does it copy?** If the result is one of your clips, you trained too long, or you had too few clips.

| What you see | Probable reason | What to do |
|---|---|---|
| No change at all | too few steps | train longer, and then try a higher `--lr` |
| The new thing is everywhere, even without its name | the texts do not name it | write its name in each text |
| Flicker and wrong colors | learning rate too high | divide `--lr` by 3 |
| Only gray fog | the direction of time or the arrow is wrong | run the tests of this appendix |

## 7. Turn it into a world

The video model draws all frames at once, and it follows a text. A world draws one frame after the other, and it follows buttons. There are four steps:

| Step | What changes | Chapter | In this recipe |
|---|---|---|---|
| 1 | No frame may look at a later one | 11 | `LookBack` |
| 2 | Each frame gets its button | 12 | `TimeAndButtons` |
| 3 | Each frame has its own noise in the training | 12 | `noisy_past_loss` |
| 4 | A fast student learns on its own videos | 13 and 14 | **not included** |

Add `--world` for the steps 1 to 3:

```bash
uv run --group compare python appendices/appG_practitioner/finetune.py train clips.safetensors runs/my-world --world
uv run --group compare python appendices/appG_practitioner/finetune.py sample runs/my-world "practice world: a red ball and your white ball, fast" --pressed "4 4 4 4 4 4 4 4 1 1 1 1 1 1 1 1"
```

**The buttons.** The file `.buttons.txt` holds one number for each frame, at 16 frames per second. It is the button that was pressed just **before** the frame. In the Practice World, 0 means no button. Then come up (1), down (2), left (3), and right (4). A 5 means that nobody knows.

**Four frames share one latent frame.** So the model needs four buttons at a time, and it draws four frames at a time. At 16 frames per second, these are 4 / 16 = 0.25 seconds. After a button, a player can wait that long, however fast the model is.

**What is still missing.** This world is slow. It reads its whole past again in each of 20 steps. Real time needs two more things:

- **Notes about the past** (chapter 11), so that old frames are read only once.
- **A fast student** (chapter 14). For a large model, this is the expensive part. The authors of Self Forcing used 64 graphics cards for less than 2 hours. So start from their published student, or follow [minWM](https://github.com/shengshu-ai/minWM). It explains each stage, and you can start in the middle with its weights.

Small add-on tables may also be too weak for this large change. Self Forcing trains all weights of the model. We have not tested what is needed.

## 8. What we have tested

- **With tiny models and random weights:** every command of this page, from the clips to the finished videos. The adapter fits Wan's own code. A world never sees the future. New parts start as "do nothing". Only the new parts learn.
- **With the real weights, on a Mac, for about a minute each:** the autoencoder rebuilds our clips well. The adapter points in the right direction: with the wrong sign or the wrong time, the error is several times higher. The new parts can learn one tiny clip by heart, for the video model and for the world. For these checks, we replaced the text by zeros.
- **Not tested:** a complete training, the real text network, clips in the normal size, an NVIDIA card, the memory, the time, and the quality of the result.

Run the tests yourself. They download nothing:

```bash
uv run --group compare pytest appendices/appG_practitioner
```

## 9. Tools for real projects

Our recipe is short, so that you can read all of it. For daily work, these tools do more:

- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) has a ready script for this exact model, and for many others.
- [FastVideo](https://github.com/hao-ai-lab/FastVideo) also makes models fast.
- [peft](https://github.com/huggingface/peft) saves add-on tables in the format that most programs can open.

Before you publish your tables, read [appendix H](../appH_licenses/README.md). Your clips have licenses, too.

## 10. Exercise

Before you rent a card, use `flowworld plan` and a price that you find today. Write down the most money that you would spend on this recipe, and the smallest result that would be worth it. Then decide what you would test first, in the cheapest ten minutes.
