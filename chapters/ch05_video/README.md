<!-- Generated from main.py. Edit that file instead. -->

# Chapter 05: From pictures to video

**In one sentence:** We give our transformer a sense of time, and it makes short clips of objects that move and bounce.

**Everyday analogy:** A flip book is a stack of drawings. Each drawing alone is easy. The hard part is that the ball on page 7 must continue what it did on page 6.

## What you will make

![Animation: twelve small clips side by side. In each one, a colored ball, square, or triangle moves across a black square and bounces off its walls](media/preview.gif)

These clips come from a **short** run with only a tenth of the training steps of `configs/laptop.toml`. The shapes and colors are already right, but some objects still jump or fade for a moment. The full run trains ten times longer.

![Diagram: two boxes. The left one, marked space, shows one frame in which one patch looks at all patches of the same frame. The right one, marked time, shows a row of frames in which one patch looks at the same place in all other frames](media/split.png)

This is **milestone 1** of the course: your own video model, trained from nothing.

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | cut clips into tokens, turn arrows to mark positions, make attention cheaper, train a video model, and spot missing time |
| **You need** | tokens, attention, and the transformer block (chapter 04) |
| **You do not need** | a graphics card for this page. The laptop run needs a graphics chip and a night |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | your own video model | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch05_video/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we cut a clip into tokens (1). Then we mark positions in time, height, and width by turning arrows (2). Looking at all tokens is expensive, so we split the work (3). We build the video model (4) and test it on one clip (5). At the end, we train it for real (6).

## 1. A clip is a stack of pictures

A clip has one more dimension than a picture: the frames. Our clips have 16 frames, and play 10 frames per second. So they last 1.6 seconds.

We must be careful with one word. **Video time** counts the frames of a clip. **Flow time** goes from noise to data. In code, flow time is always `t`.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.dit import to_patches
from flowworld.world.batches import LABELS, clip_batch, grid, save_gif, to_frames
from flowworld.world.scores import score_asked
```

`film_strip` shows the frames of a clip side by side, like an old film.

```python
def film_strip(*clips):
    """Show clips [T, C, H, W] as rows of frames."""
    rows = np.concatenate([grid(to_frames(clip), columns=len(clip)) for clip in clips])
    plt.figure(figsize=(12, 12 * rows.shape[0] / rows.shape[1]))
    plt.imshow(rows)
    plt.axis("off")
    plt.tight_layout()


torch.manual_seed(5)
clips, label = clip_batch(2)
print("a batch of clips:", list(clips.shape))
print("they show:", LABELS[label[0]], "and", LABELS[label[1]])
film_strip(clips[0], clips[1])
plt.show()
```

**Expected output:**

```text
a batch of clips: [2, 16, 3, 32, 32]
they show: red ball and white square
```

![Two rows with 16 frames each. In each row, one object moves a little from frame to frame](media/data.png)

**Tokens for video.** We cut each frame into patches of 4 × 4 pixels, as in chapter 04. That gives 64 tokens per frame.

**By hand:** 16 frames × 64 patches = 1,024 tokens. One picture had only 64.

Many large models go one step further and join several frames into one block, for example 2 frames × 4 × 4 pixels. Such a block is called a **space-time patch**. With 2 frames per block, we would have only 512 tokens. We keep 1 frame per block, because our clips are short, and later we want to make videos one frame at a time.

```python
tokens = to_patches(clips.flatten(0, 1), patch=4)  # treat all frames as separate pictures
tokens = tokens.unflatten(0, clips.shape[:2])  # and sort them by clip and frame again
print("clips, frames, patches, numbers:", list(tokens.shape))
print("tokens per clip:", tokens.shape[1] * tokens.shape[2])
```

**Expected output:**

```text
clips, frames, patches, numbers: [2, 16, 64, 48]
tokens per clip: 1024
```

## 2. Positions that measure distance

**The idea.** In chapter 04, we added a fixed pattern to each token: "you are in row 2, column 5". That answers the question "where am I?". For motion, another question matters more: "**how far away** are you?" A ball that moves 2 pixels per frame does so at the start and at the end of the clip, on the left and on the right.

There is a beautiful trick for this. Think of the query and the key as arrows on a clock. Before they are compared, we **turn** each one by an angle that depends on its position. The fit of two arrows depends only on the angle *between* them. So if both move by the same amount, nothing changes.

**By hand.** Both arrows point to 12 o'clock, and we turn them by 1 hour per frame.

| Query in frame | Key in frame | Query points to | Key points to | Between them |
|---|---|---|---|---|
| 2 | 5 | 2 o'clock | 5 o'clock | 3 hours |
| 7 | 10 | 7 o'clock | 10 o'clock | 3 hours |

The positions differ, but the distance is 3 frames both times. So the fit is the same. This method is called **rotary position embedding**.

One clock hand is not enough, because after 12 hours it starts again. So we split the numbers of a query into many pairs. Each pair is one arrow, and each arrow turns at its own speed.

A video has **three positions**: frame, row, and column. We simply give one third of the arrows to each of them.

```python
import torch


def turn_angles(positions, width):
    """The angle of each arrow. `positions` is [N, axes]. Two numbers make one arrow."""
    arrows, axes = width // 2, positions.shape[1]
    shares = [arrows // axes] * axes  # the axes share the arrows
    shares[0] += arrows - sum(shares)
    parts = []
    for axis, count in enumerate(shares):
        speeds = 100 ** -(torch.arange(count) / count)  # from 1 down to nearly 1/100
        parts.append(positions[:, axis, None] * speeds)
    return torch.cat(parts, dim=1)


def turn(x, angles):
    """Turn each pair of numbers in `x` [.., N, width] by its angle [N, width / 2]."""
    across, up = x[..., ::2], x[..., 1::2]
    turned = across * angles.cos() - up * angles.sin(), across * angles.sin() + up * angles.cos()
    return torch.stack(turned, dim=-1).flatten(-2)
```

**The test.** First, one quarter turn moves an arrow from "right" to "up". Then we compare two pairs with the same distance in frames, rows, and columns. Last, we check that a turned arrow keeps its length.

```python
quarter = torch.tensor([[torch.pi / 2]])
print("a quarter turn:", [abs(round(v)) for v in turn(torch.tensor([[1.0, 0.0]]), quarter)[0].tolist()])

torch.manual_seed(0)
query, key = torch.randn(2, 32)
places = torch.tensor([[2.0, 1, 4], [5, 3, 4], [7, 4, 1], [10, 6, 1]])  # frame, row, column
angles = turn_angles(places, width=32)
first = turn(query, angles[0]) @ turn(key, angles[1])
second = turn(query, angles[2]) @ turn(key, angles[3])
print("same distance, same fit:", torch.allclose(first, second, atol=1e-4))
print("same length:", torch.allclose(turn(query, angles[0]).norm(), query.norm()))
```

**Expected output:**

```text
a quarter turn: [0, 1]
same distance, same fit: True
same length: True
```

**We need both kinds of position.** Turning tells a token how far away the others are, but never where it is itself. Our world has walls, so the place matters too. That is why our model also keeps the fixed patterns of chapter 04. While we wrote this chapter, we tried it without them. The model then learned a single clip less exactly in the same number of steps.

## 3. Split attention: first space, then time

**The idea.** In **full attention**, every token of the clip looks at every other one. That is the simplest way, and it is powerful. But it is expensive.

**By hand.** A clip has 1,024 tokens. How many pairs must be compared?

| Method | Each token looks at | Pairs for one clip |
|---|---|---|
| Full | all 1,024 tokens | 1,024 × 1,024 = 1,048,576 |
| Split | 64 tokens in its frame, then 16 tokens at its place | 1,024 × (64 + 16) = 81,920 |

That is about 13 times fewer. In **split attention**, one block looks only at space: all patches of the same frame. The next block looks only at time: the same place in all frames. After two blocks, information can travel from any token to any other one.

There is a price. If a ball moves to another patch, the token at the same place sees nothing of it in the next frame. It needs the space block to find it again. So split attention is cheaper, but it works through more steps.

**The code** needs no new kind of attention. We only decide which tokens sit in one row. `Attention` from chapter 04 lets all tokens in a row look at each other.

```python
from flowworld.models.attention import Attention

torch.manual_seed(0)
layer = Attention(width=32, heads=4)
x = torch.randn(1, 16, 64, 32)  # one clip, 16 frames, 64 patches, 32 numbers

space = layer(x)  # each row is one frame
time = layer(x.transpose(1, 2)).transpose(1, 2)  # each row is one place
full = layer(x.flatten(1, 2)).unflatten(1, (16, 64))  # one row with everything
print("all give the same shape:", space.shape == time.shape == full.shape)
```

**Expected output:** `all give the same shape: True`

**The test.** Is split attention really the same calculation, only with fewer pairs? We can check it. We take full attention and forbid all pairs with a mask, except those in the same frame. This must give the same answer as attention in space. Then we do the same for time.

```python
frame, place = torch.arange(16).repeat_interleave(64), torch.arange(64).repeat(16)
for name, kind, answer in (("space", frame, space), ("time", place, time)):
    allowed = kind[:, None] == kind[None, :]
    masked = layer(x.flatten(1, 2), mask=allowed).unflatten(1, (16, 64))
    print(f"{name}: same as masked full attention:", torch.allclose(masked, answer, atol=1e-5))
```

**Expected output:**

```text
space: same as masked full attention: True
time: same as masked full attention: True
```

How much time does this save in a real training step? The laptop run measures it: with full attention, one step takes not yet measured times as long. The saving is smaller than 13 times, because attention is only one part of the work.

## 4. The video model

Now we put the parts together. We take the block of chapter 04 without any change. Only three things are new:

- a pattern for each frame, next to the pattern for each place,
- the turned arrows, which go into attention through the input `turn`,
- the order of the tokens, which decides between space, time, and full.

First, a small helper. It gives a block its arrows.

```python
import torch
from torch import nn

from flowworld.models.conv_net import waves
from flowworld.models.dit import DiT, from_patches, to_patches
from flowworld.models.rope import turn, turn_angles


class Turner(nn.Module):
    """Turns queries and keys by the angles of their positions [N, axes]."""

    def __init__(self, positions, width):
        super().__init__()
        self.register_buffer("angles", turn_angles(positions, width), persistent=False)

    def forward(self, x):
        return turn(x, self.angles[: x.shape[-2]])  # shorter clips use only the first angles
```

Now the model. It is a `DiT` from chapter 04 with more abilities. `class VideoDiT(DiT)` means that it gets all parts of the `DiT`: the way in, the places, the blocks, and the way out. We add only what is new for time.

```python
class VideoDiT(DiT):
    """A diffusion transformer that predicts the velocity of clips [B, T, C, H, W]."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, labels=12,
                 attention="split", time_positions=True, channels=3):  # fmt: skip
        super().__init__(width, depth, heads, patch, size, labels, channels=channels)
        self.attention = attention
        side = torch.arange(size // patch)
        frame = torch.arange(frames) * time_positions  # all 0 without time positions
        moments = waves(frame / frames, width)[:, None]  # one pattern for each frame
        self.moments = nn.Parameter(moments, requires_grad=time_positions)
        self.turn_space = Turner(torch.cartesian_prod(side, side), width // heads)
        self.turn_time = Turner(frame[:, None], width // heads)
        self.turn_all = Turner(torch.cartesian_prod(frame, side, side), width // heads)

    def forward(self, x_t, t, label=None):
        clips, frames, _, height, width = x_t.shape
        t = t.view(clips, -1).expand(clips, frames)  # one flow time for all frames, or one each
        condition = self.describe(t, label)  # [B, T, D]
        tokens = to_patches(x_t.flatten(0, 1), self.patch).unflatten(0, (clips, frames))
        x = self.enter(tokens) + self.places + self.moments[:frames]  # [B, T, N, D]
        for number, block in enumerate(self.blocks):
            x = self.one_block(number, block, x, condition)
        pictures = self.leave(self.norm(x)).flatten(0, 1)
        return from_patches(pictures, self.patch, height, width).unflatten(0, (clips, frames))

    def describe(self, t, label=None):
        """One condition for each frame. `t` is [B, T], and `label` is [B]."""
        return super().describe(t, None if label is None else label[:, None])

    def one_block(self, number, block, x, condition):
        """Decide which tokens sit in one row, and let them look at each other."""
        frames, patches = x.shape[1:3]
        if self.attention == "full":
            everywhere = condition.repeat_interleave(patches, dim=1)
            return block(x.flatten(1, 2), everywhere, self.turn_all).unflatten(1, (frames, patches))
        if number % 2 == 0:  # space: each row is one frame
            return block(x, condition[:, :, None], self.turn_space)
        x = x.transpose(1, 2)  # time: each row is one place
        return block(x, condition[:, None], self.turn_time).transpose(1, 2)
```

**The test.** We check the shape. We also check that a change in the first frame reaches the last one. A new model answers 0 everywhere, so we first give all its weights small random values.

```python
t = torch.tensor([0.3, 0.6])
for attention in ("split", "full"):
    torch.manual_seed(0)
    model = VideoDiT(width=48, depth=2, heads=2, attention=attention)
    for weights in model.parameters():
        weights.data += 0.05 * torch.randn_like(weights)
    changed = clips.clone()
    changed[:, 0] += 1  # only the first frame
    with torch.no_grad():
        before, after = model(clips, t), model(changed, t)
    reaches = (before[:, -1] - after[:, -1]).abs().max().item() > 0
    print(f"{attention}: same shape {before.shape == clips.shape}, reaches the last frame {reaches}")
```

**Expected output:**

```text
split: same shape True, reaches the last frame True
full: same shape True, reaches the last frame True
```

## 5. Can it learn one clip by heart?

Before a run that takes a whole night, we do our small test. We take **one** clip with 8 frames and train only on it. This takes about half a minute.

```python
torch.manual_seed(3)
one_clip = clip_batch(1, WorldSettings(frames=8))[0]
noise = torch.randn(2, 8, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def learn_by_heart(model, steps=600):
    """Train on one clip only, and make two clips from noise."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 50, 5 * (1 - step / steps))
        loss = flow_loss(model, one_clip.expand(4, -1, -1, -1, -1), "logit-normal")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return generate(model, noise, steps=10)


def right_frames(made, limit=0.05):
    """Share of frames that look like the frame with the same number in the example."""
    difference = (made - one_clip).square().mean(dim=(2, 3, 4))
    return (difference < limit).float().mean().item()


torch.manual_seed(0)
made = learn_by_heart(VideoDiT(width=96, depth=2, heads=4, frames=8))
print(f"right frames: {right_frames(made):.1f}")
film_strip(one_clip[0], made[0])
plt.show()
```

**Expected output:** `right frames: 1.0`

![Two rows with 8 frames each. The upper row is the example: a white ball touches the upper wall, and then moves down. The lower row is made by the model and looks the same](media/by_heart.png)

The model has learned the clip, frame by frame. So all parts work together.

## 6. The real run

In the real run, the model never sees the same clip twice. It sees new clips all the time, with all shapes, colors, sizes, speeds, and directions.

How do we know if the clips are good? The Practice World knows the rules, so it can check them. There are four scores:

| Score | Question | Best value |
|---|---|---|
| `shape` | Is it the object that we asked for, in every frame? | 1 |
| `steady` | Does it keep its size? | 1 |
| `motion` | Does it move in a straight line, and bounce only at walls? | 1 |
| `speed_ratio` | Is it as fast as real objects on average? | 1 |

Chapter 06 explains them, and shows how a bad clip can fool each one.

```python
from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train on clips, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch05", device=device, resume=resume, data="practice-world-1")
    settings, world = config.model, config.world
    model = make_model(config).to(device)
    wishes = torch.arange(96, device=device) % len(LABELS)
    shape = (96, world.frames, 3, world.size, world.size)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        clips, label = clip_batch(config.train.batch, world, device)
        return label_loss(model, clips, label, config.flow.time_sampling)

    def draw(count=96, guidance=config.flow.guidance):
        follow = guided(model, wishes[:count], guidance)
        return to_frames(generate(follow, noise[:count], config.flow.steps))

    def show(step, loss):
        clips = draw(count=24)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], columns=4), world.fps)
        scores = score_asked(clips, wishes[:24].cpu())
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    train(run, model, make_loss, show)
    clips = draw()
    scores = score_asked(clips, wishes.cpu())
    scores["motion_without_guidance"] = score_asked(draw(guidance=1.0), wishes.cpu())["motion"]
    if settings.attention == "split":
        scores["full_attention_time"] = full_attention_time(config, device)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")
```

<details>
<summary>What changed</summary>

**What changed** compared with `run_chapter` in chapter 04:

```diff
 def run_chapter(argv):
-    """Train on pictures, save samples, and score the result."""
+    """Train on clips, save samples, and score the result."""
     config, device, resume = parse_command(argv)
-    run = Run(config, "ch04", device=device, resume=resume, data="practice-world-1")
-    settings = config.model
-    model = DiT(settings.width, settings.depth, settings.heads, settings.patch).to(device)
-    wishes = torch.arange(240, device=device) % len(LABELS)
-    noise = torch.randn(240, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device)
+    run = Run(config, "ch05", device=device, resume=resume, data="practice-world-1")
+    settings, world = config.model, config.world
+    model = make_model(config).to(device)
+    wishes = torch.arange(96, device=device) % len(LABELS)
+    shape = (96, world.frames, 3, world.size, world.size)
+    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)
 
     def make_loss():
-        pictures, label = picture_batch(config.train.batch, device=device)
-        return label_loss(model, pictures, label, config.flow.time_sampling)
+        clips, label = clip_batch(config.train.batch, world, device)
+        return label_loss(model, clips, label, config.flow.time_sampling)
 
-    def draw(steps=config.flow.steps, step=heun_step, guidance=1.0):
-        return to_frames(generate(guided(model, wishes, guidance), noise, steps, step))
+    def draw(count=96, guidance=config.flow.guidance):
+        follow = guided(model, wishes[:count], guidance)
+        return to_frames(generate(follow, noise[:count], config.flow.steps))
 
     def show(step, loss):
-        pictures = draw()
-        plt.imsave(run.samples / f"step_{step:06}.png", grid(pictures[:24], columns=12))
-        right = score_pictures(pictures, wishes.cpu())["right_object"]
-        print(f"step {step}: loss {loss:.3f}, right_object {right:.2f}")
+        clips = draw(count=24)
+        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], columns=4), world.fps)
+        scores = score_asked(clips, wishes[:24].cpu())
+        run.log(step, **scores)
+        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})
 
     train(run, model, make_loss, show)
-    scores = score_pictures(draw(), wishes.cpu())
-    for name, options in COMPARE.items():
-        scores[f"right_object_{name}"] = score_pictures(draw(**options), wishes.cpu())[
-            "right_object"
-        ]
-    scores["simple_attention_time"] = simple_attention_time(settings, device)
-    save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
+    clips = draw()
+    scores = score_asked(clips, wishes.cpu())
+    scores["motion_without_guidance"] = score_asked(draw(guidance=1.0), wishes.cpu())["motion"]
+    if settings.attention == "split":
+        scores["full_attention_time"] = full_attention_time(config, device)
+    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
     run.finish(scores)
```

</details>

Two helpers are missing. One builds the model from the settings file. The other compares the time of a training step with full and with split attention.

```python
from dataclasses import replace

from flowworld.core.estimate import seconds_per_step
from flowworld.models.video_dit import VideoDiT


def make_model(config):
    """The video model with all choices from the settings file."""
    model, world = config.model, config.world
    sizes = {"frames": world.frames, "size": world.size, "attention": model.attention}
    return VideoDiT(model.width, model.depth, model.heads, model.patch, **sizes)


def full_attention_time(config, device):
    """How many times longer a training step takes with full attention."""
    clips = clip_batch(4, config.world, device)[0]
    seconds = []
    for attention in ("full", "split"):
        model = make_model(replace(config, model=replace(config.model, attention=attention)))
        model = model.to(device)

        def one_step(model=model):
            loss = flow_loss(model, clips)
            loss.backward()
            loss.item()

        seconds.append(seconds_per_step(one_step))
    return seconds[0] / seconds[1]


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch05_video/summary.py --config chapters/ch05_video/configs/smoke.toml
```

The quick run trains for only a few steps. So its movie still shows colored noise. That is normal. This run only shows that everything works.

Then start the real run in the evening, with the charger plugged in:

```bash
uv run python chapters/ch05_video/summary.py --config chapters/ch05_video/configs/laptop.toml
```

It saves a sample every few minutes, so you can watch your model grow. If you must stop it, add `--resume` to the same command later. These are its measured scores, as the lowest and highest of 3 seeds:

| Score | Our model |
|---|---|
| `shape` | not yet measured |
| `steady` | not yet measured |
| `motion` | not yet measured |
| `speed_ratio` | not yet measured |

**Show it to someone!** The file `movie.gif` in the run folder is your first own video model at work.

## Break it on purpose

We lose the time. The model gets no pattern for the frames, and the arrows do not turn between frames. All shapes are still right, and nothing crashes.

**Predict first.** The model learns the same clip by heart, but it does not know which frame is which. What will the clip look like?

```python
torch.manual_seed(0)
timeless = learn_by_heart(VideoDiT(width=96, depth=2, heads=4, frames=8, time_positions=False))
print(f"right frames: {right_frames(timeless):.1f}")
film_strip(made[0], timeless[0], timeless[1])
plt.show()
```

**Expected output:** your number may differ a little.

```text
right frames: 0.1
```

![Three rows with 8 frames each. In the first row, the ball moves evenly. In the other two rows, made without time positions, the ball jumps back and forth between places](media/no_time.png)

**Look at the lower rows.** Nearly every frame shows a ball, and some balls have torn edges. But the order is lost, and the ball jumps. A model without time positions sees a clip as a bag of pictures, just like the bag of puzzle pieces in chapter 04.

**How to detect it:** a single frame cannot show this bug, and the loss is only a little higher. Watch the clip as a movie, or look at the `motion` score.

**How to fix it:** give the time blocks their positions. Then test it: shuffle the frames of a clip, and check that the answer changes.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| The object jumps between frames | The positions in time are missing | Check that shuffled frames give another answer |
| Good single frames, but the object changes its shape | The training was too short | Train longer. Motion is learned last |
| The object stands still | The model found an easy way out, or the data does not move | Look at the training clips first |
| Out of memory | Too many tokens at once | Use a smaller `train.batch`, then fewer frames |
| The run is slow | Full attention, or the processor does the work | Use `attention = "split"`, and look at the line that starts with `Device` |

## In real models

Wan 2.2 is a large open video model. In its file [model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py), look at the function `rope_apply`.

- **The same:** queries and keys are turned by angles from the frame, the row, and the column. The blocks get scale, shift, and gate from the flow time.
- **Different:** Wan uses full attention, because it runs on very large graphics cards. It works on compressed video, and a text tells it what to show. Its positions come only from turning, without our added patterns.

## Scale-up path

- **10 times larger:** longer clips and more pixels mean many more tokens. Before you make the model larger, compress the video. Chapter 07 shows how.
- **100 times larger:** the tokens no longer fit on one graphics card and must be shared between several. Chapter 18 explains this.

## Recap

- A clip is a stack of frames, and each frame becomes 64 tokens.
- Turning queries and keys makes attention feel distances in time, height, and width.
- Split attention looks at space and time in turn, and compares about 13 times fewer pairs.
- A model without time positions makes good frames in the wrong order, so always watch the movie.
- The loss, the steps, and guidance are still the same as for dots and pictures.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** What is the difference between flow time and video time?

- A. Flow time counts frames, and video time counts training steps
- B. Flow time goes from noise to data, and video time counts the frames of a clip
- C. They are two names for the same thing

<details>
<summary>Show the answer</summary>

**B.** A clip at flow time 0 is pure noise in all of its frames. Video time says which frame of the clip you look at.

</details>

**Question 2.** Two arrows are turned for the frames 1 and 4. Which pair has the same fit?

- A. Frames 4 and 9
- B. Frames 1 and 5
- C. Frames 10 and 13

<details>
<summary>Show the answer</summary>

**C.** Only the distance counts. From 1 to 4 it is 3 frames, and from 10 to 13 it is also 3 frames.

</details>

**Question 3.** Why is split attention cheaper than full attention?

- A. Each token looks only at its own frame, and then only at its own place
- B. It uses fewer tokens
- C. It leaves out every second frame

<details>
<summary>Show the answer</summary>

**A.** The number of tokens stays the same. But each one is compared with 64 + 16 others instead of 1,024.

</details>

**Question 4.** Each single frame of your clip looks good, but the object jumps around. What do you check first?

- A. The positions in time
- B. The colors
- C. The number of Euler steps

<details>
<summary>Show the answer</summary>

**A.** Without positions in time, a clip is a bag of frames. The frames are fine, but their order is lost.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Video](../../docs/resources.md#7-video-vaes-3d-tokens-and-full-models): how large models cut and compress clips.
- [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): the family of our model.
- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): what else makes training faster.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
