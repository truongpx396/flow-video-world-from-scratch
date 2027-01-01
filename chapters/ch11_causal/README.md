<!-- Generated from main.py. Edit that file instead. -->

# Chapter 11: One frame after the other

**In one sentence:** We change the video model so that it makes one frame after the other, because a world that you can play in cannot know the future.

**Everyday analogy:** A film is finished before you watch it. A game draws each picture while you play, and nobody knows what you will do next. In this chapter, our film maker becomes a game.

## What you will make

![Diagram: finished frames go into the past, which keeps notes. A new noisy frame asks the past, and becomes the next finished frame. Then it joins the past](media/overview.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | hide the future from a model, prove that it stays hidden, train on the true past, and make long videos without doing the same work twice |
| **You need** | the video model (chapter 05), the scores (chapter 06), and the tools for faster training (chapter 08) |
| **You do not need** | prompts. This model gets only a starting picture |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | your model that makes frame after frame | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch11_causal/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** We decide who may look at whom (1), and build this rule into the model (2). Then we train with the true past (3), and make frames step by step without repeating work (4). At the end comes the long run (5).

## 1. Who may look at whom?

**The idea.** The model of chapter 05 makes all 16 frames at once. While it draws frame 3, it also looks at frame 9. For a film, this is good. For a game, it is impossible: frame 9 depends on buttons that you have not pressed yet.

A model that continues a world step by step is called a **world model**. It needs one strict rule: a frame may look at itself and at **earlier** frames, never at later ones. A model that follows this rule is **causal**, because a cause always comes before its effect.

**By hand.** Here are 4 frames. A 1 means "may look", and a 0 means "may not":

| | frame 0 | frame 1 | frame 2 | frame 3 |
|---|---|---|---|---|
| **frame 0 looks at** | 1 | 0 | 0 | 0 |
| **frame 1 looks at** | 1 | 1 | 0 | 0 |
| **frame 2 looks at** | 1 | 1 | 1 | 0 |
| **frame 3 looks at** | 1 | 1 | 1 | 1 |

Such a table is a **causal mask**. You know masks from chapter 04. They set the share of attention to 0.

There is a second limit. A video can go on forever, but memory cannot. So each frame looks only at the last few frames. This number is the **window**.

```python
import torch
from torch import nn

from flowworld.models.attention import Attention, fast_attention
from flowworld.models.rope import turn, turn_angles
from flowworld.models.video_dit import VideoDiT


class Recent:
    """A rule: each frame may look at itself and at the frames just before it."""

    def __init__(self, window):
        self.window = window

    def __call__(self, now, then):
        """May frame number `now` look at frame number `then`?"""
        return (then <= now) & (now - then < self.window)
```

**The test.** Five frames with a window of 3. Check the last row: frame 4 sees the frames 2, 3, and 4.

```python
frames = torch.arange(5)
print(Recent(window=3)(frames[:, None], frames).long())
```

**Expected output:**

```text
tensor([[1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1]])
```

## 2. A model with a past

**The idea.** In our model, only the time layers look at other frames. So only they need the rule. The space layers look inside one frame, and stay as they are.

Now think about use. When we make frame 9, the frames 0 to 8 are finished. They will never change. So the keys and values of their tokens will never change either. We calculate them once, and keep them. These notes are called a **key-value cache**. Many people shorten this to Key-Value (KV) cache.

![Diagram: on the left, a noisy frame asks its own token and the notes of the finished frames 0, 1, and 2. On the right, the finished frame 3 is read once, and its keys and values are added to the notes](media/cache.png)

So the model has two ways to work:

| | What goes in | Who looks at whom | What happens to the notes |
|---|---|---|---|
| **Read** (`keep=True`) | finished frames, with the flow time 1 | each frame looks at itself and at earlier ones | their keys and values are added |
| **Draw** | new, noisy frames | each frame looks at itself and at the notes of **earlier** frames | nothing |

The class `Past` holds the notes. The function `use_notes` puts them in front of the new keys and values.

```python
class Past:
    """What the time layers remember about finished frames."""

    def __init__(self):
        self.frames = 0  # how many frames we have read
        self.keep = False  # are we reading right now?
        self.notes = {}  # for each time layer: keys, values, and their frame numbers


def use_notes(layer, past, key, value, numbers):
    """Join old and new keys and values, and say who may look at whom. Reading adds notes."""
    now, then = numbers[:, None], numbers
    look = layer.rule(now, then) if past.keep else now == then  # noisy frames stay alone
    if layer in past.notes:
        old_key, old_value, old = past.notes[layer]
        if past.keep:  # throw away what is too old for the new frame
            near = layer.rule(numbers[0], old)
            old_key, old_value, old = old_key[..., near, :], old_value[..., near, :], old[near]
        look = torch.cat([layer.earlier(now, old), look], dim=1)
        key, value = torch.cat([old_key, key], dim=-2), torch.cat([old_value, value], dim=-2)
        then = torch.cat([old, numbers])
    if past.keep:
        past.notes[layer] = key, value, then
    return key, value, then, look
```

Now the attention itself. Look for `then < now`. It is the most important sign of this chapter: a noisy frame sees only notes of frames **before** it, never the notes of its own finished version.

```python
class CausalAttention(Attention):
    """Attention over time [.., T, D] that never looks into the future."""

    def __init__(self, width, heads, rule):
        super().__init__(width, heads)
        self.rule = rule

    def earlier(self, now, then):
        """Which notes may a frame look at?"""
        return self.rule(now, then) & (then < now)

    def forward(self, x, numbers, past=None):
        """`numbers` says which frame of the video each of the T frames is."""
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)  # each [.., heads, T, D / heads]
        then, look = numbers, self.rule(numbers[:, None], numbers)
        if past is not None:
            key, value, then, look = use_notes(self, past, key, value, numbers)
        query, key = self.turn(query, numbers), self.turn(key, then)
        answer = fast_attention(query, key, value, look.to(x.device))
        return self.out(answer.transpose(-3, -2).flatten(-2))

    def turn(self, x, numbers):
        """Rotary positions (chapter 05). Only the distance between two frames matters."""
        return turn(x, turn_angles(numbers[:, None], x.shape[-1]).to(x.device))
```

When we read a new frame, notes that are too old for it are thrown away. So the notes never grow beyond the window, however long the video gets.

The model itself is the video model of chapter 05 with two changes. The time layers use our new attention. And we remove the pattern that says "I am frame 7 of 16", because a world has no last frame. The rotary positions stay. They only say "3 frames ago", and this is always true.

```python
class CausalDiT(VideoDiT):
    """The video model of chapter 05, but it makes one frame after the other."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, window=16, size=32, channels=3,
                 rule=None, first_guess=-1.0):  # fmt: skip
        super().__init__(width, depth, heads, patch, window, size, time_positions=False,
                         channels=channels)  # fmt: skip
        self.moments = nn.Parameter(torch.zeros(1, 1, width), requires_grad=False)
        for block in self.blocks[1::2]:  # the time layers
            block.ask = CausalAttention(width, heads, rule or Recent(window))
        nn.init.constant_(self.leave.bias, first_guess)  # black pixels, as in chapter 10

    def forward(self, x_t, t, past=None, first=None, keep=False, hints=None):
        """`first` is the number of the first frame in `x_t` [B, T, C, H, W]. `t` is [B, T].

        `keep` reads finished frames into the past. `hints` are extra facts for each frame.
        """
        if first is None:
            first = past.frames if past else 0
        self.numbers, self.past = first + torch.arange(x_t.shape[1]), past
        if past:
            past.keep = keep
        answer = super().forward(x_t, t, hints)
        if past and keep:
            past.frames = first + x_t.shape[1]
        return answer

    def one_block(self, number, block, x, condition):
        if number % 2 == 0:  # space: nothing new
            return super().one_block(number, block, x, condition)
        x = x.transpose(1, 2)  # time: the block hands the last two things on to its attention
        return block(x, condition[:, None], self.numbers, self.past).transpose(1, 2)
```

**The test.** This is the most useful test of all world models, and it needs no training. We change frame 5, and look which answers change. If an earlier answer changes, the model has seen the future.

As in chapter 10, we first fill the layers that start at 0 with small random numbers.

```python
def wake_up(model):
    """Fill the layers that start at 0, so that every part of a new model has an effect."""
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            nn.init.normal_(weights, std=0.02)
    return model


torch.manual_seed(0)
model = wake_up(CausalDiT(width=48, depth=4, heads=4, window=8, size=16))
clip, t = torch.randn(1, 8, 3, 16, 16), torch.rand(1, 8)
other = clip.clone()
other[:, 5] += 1  # another future
with torch.no_grad():
    change = (model(clip, t) - model(other, t)).abs().amax((0, 2, 3, 4))
print("frames that changed:", change.nonzero().flatten().tolist())
```

**Expected output:** `frames that changed: [5, 6, 7]`

The frames 0 to 4 did not change at all, not even by a tiny bit. Run this test after every change of your model. It takes less than a second, and it finds a bug that no loss will show you. You will meet this bug below.

## 3. Learn with the true past

**The idea.** In use, the model sees a finished past and has to draw the next frame. So we practice exactly this:

1. **Read** the whole real clip, and keep the notes.
2. **Draw** all frames again from noise. Each noisy frame may look at the notes of the real frames before it.

This is like practicing for an exam with the solutions of all **earlier** questions in front of you. Its name is **teacher forcing**: whatever the model draws, the teacher replaces the past with the right one.

**By hand.** A clip has 4 frames. In one training step, the model practices three tasks at once:

| Task | It sees finished | It draws |
|---|---|---|
| 1 | frame 0 | frame 1 |
| 2 | frames 0 and 1 | frame 2 |
| 3 | frames 0, 1, and 2 | frame 3 |

Frame 0 is the starting picture, so it does not count. Each frame gets its own flow time, because the noisy frames do not see each other.

```python
import torch

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.causal_dit import Past


def true_past_loss(model, clips, hints=None, times="logit-normal"):
    """The flow matching loss for the next frame, after the true frames before it."""
    past = Past()
    finished = torch.ones(clips.shape[:2], device=clips.device)  # flow time 1
    model(clips, finished, past, keep=True, hints=hints)
    return next_frame_loss(model, clips, past, hints, times)


def next_frame_loss(model, clips, past, hints=None, times="logit-normal"):
    """Draw all frames [B, T, C, H, W], each one after the notes that `past` has about it."""
    shape, frames = clips.shape[:2], clips.flatten(0, 1)  # treat each frame as one example
    t = pick_times(len(frames), times, clips.device)
    x_t, velocity = mix(frames, torch.randn_like(frames), t)
    answer = model(x_t.unflatten(0, shape), t.unflatten(0, shape), past, first=0, hints=hints)
    return (answer - velocity.unflatten(0, shape))[:, 1:].square().mean()
```

## 4. Make a video, frame by frame

**The idea.** Now we use the model. We read the starting picture. Then we repeat: draw the next frame from noise, read it, and go on. Making a video this way is called a **rollout**.

**By hand.** How many frames must the model look at to make 15 new frames after one start? Without notes, it reads the whole past again for every new frame: 1 + 2 + 3 + ... + 15 = 120 frames. With notes, it reads each finished frame once. That is 15 frames. The longer the video, the larger the difference.

```python
class World:
    """A video that goes on, one frame at a time."""

    def __init__(self, model, steps=4):
        self.model, self.steps, self.past = model, steps, Past()

    @torch.no_grad()
    def read(self, frames, hints=None):
        """Remember finished frames [B, T, C, H, W]."""
        finished = torch.ones(frames.shape[:2], device=frames.device)
        self.model(frames, finished, self.past, keep=True, hints=hints)

    @torch.no_grad()
    def draw(self, noise, hints=None):
        """Turn noise [B, C, H, W] into the next frame [B, 1, C, H, W]."""

        def velocity(x, t):
            return self.model(x[:, None], t[:, None], self.past, hints=hints)[:, 0]

        return generate(velocity, noise, self.steps)[:, None].clamp(-1, 1)
```

A rollout draws a frame, reads it, and repeats. `hints` are extra facts for each frame. We do not need them yet. Chapter 12 uses them for the buttons of a player.

```python
def roll_out(model, start, frames, steps=4, hints=None, noise=None, cached=True):
    """Continue `start` [B, P, C, H, W] one frame at a time, until there are `frames` frames.

    `cached=False` reads the whole past again for each frame. It is slow, and only for tests.
    """
    given, clip, world = start.shape[1], start, World(model, steps)
    if noise is None:
        noise = torch.randn(len(start), frames - given, *start.shape[2:], device=start.device)

    def part(first, last):
        return None if hints is None else hints[:, first:last]

    if cached:
        world.read(start, part(0, given))
    for number in range(given, frames):
        if not cached:
            world = World(model, steps)
            world.read(clip, part(0, number))
        new = world.draw(noise[:, number - given], part(number, number + 1))
        clip = torch.cat([clip, new], dim=1)
        if cached and number + 1 < frames:
            world.read(new, part(number, number + 1))
    return clip
```

**The test.** With and without notes, the video must be the same. The window is shorter than the video here, so this also tests that old notes are thrown away at the right moment. We also count how many frames the model reads.

```python
torch.manual_seed(0)
model = wake_up(CausalDiT(width=96, depth=4, heads=4, window=6, size=16))
start, noise = torch.randn(1, 1, 3, 16, 16), torch.randn(1, 15, 3, 16, 16)
clips, reads = [], []


def count(model, inputs, options):
    """Called before each answer of the model."""
    reads[-1] += inputs[0].shape[1] if options.get("keep") else 0


model.register_forward_pre_hook(count, with_kwargs=True)
for cached in (True, False):
    reads.append(0)
    clips.append(roll_out(model, start, frames=16, noise=noise, cached=cached))
print("same video:", torch.allclose(*clips, atol=1e-4))
print("frames read with notes:", reads[0], "- without notes:", reads[1])
```

**Expected output:**

```text
same video: True
frames read with notes: 15 - without notes: 120
```

These are our numbers from above. Drawing costs the same in both cases. So the notes save little in a short video, and a lot in a long one.

**Does it learn?** A small model learns two clips by heart. We give it the first frame of each one. It must continue the right clip, frame by frame.

```python
import matplotlib.pyplot as plt
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.batches import to_frames, to_model
from flowworld.world.clip import make_clip


def practice(model, steps, make_batch, loss_of=true_past_loss):
    """A short training. Returns the average loss of the last 20 steps."""
    optimizer, last = torch.optim.AdamW(model.parameters(), lr=3e-3), []
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        loss = loss_of(model, make_batch())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last = [*last[-19:], loss.item()]
    return sum(last) / len(last)


world = WorldSettings(size=16, frames=8)
two = to_model(np.stack([make_clip(seed, [], world).frames for seed in (3, 8)]))
torch.manual_seed(0)
model = CausalDiT(width=96, depth=4, heads=4, window=8, size=16)
practice(model, 300, lambda: two.repeat(4, 1, 1, 1, 1))
made = roll_out(model, two[:, :1], frames=8, noise=torch.randn(2, 7, 3, 16, 16))
miss = (made[:, None] - two[None]).square().mean((2, 3, 4, 5))  # each new clip with both
print("continues the right clip:", miss.argmin(1).tolist() == [0, 1] and bool(miss.min() < 0.05))
```

**Expected output:** `continues the right clip: True`

## 5. The real run

**One start, many futures.** A single picture does not show where the object is going. So there is more than one good answer, and we cannot compare with "the" right clip. We only ask: does it stay the same object, and does it move well? These are the scores from chapter 06.

The training loop is the one from chapter 10, with the new loss.

```python
import time

import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.rollout import roll_out, true_past_loss
from flowworld.models.causal_dit import CausalDiT
from flowworld.train.loop import announce
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import clip_batch, grid, label_of, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_asked


def train(run, model, make_loss, show):
    """Train, and return the average of the weights."""
    settings, average = run.config.train, WeightAverage(model)
    both = torch.nn.ModuleDict({"model": model, "average": average.model})  # saved together
    optimizer = MuonAdamW(model, lr=settings.lr)
    announce(run, make_loss)
    for step in run.steps(both, optimizer):
        average.count = step
        for group in optimizer.param_groups:
            group["lr"] = settings.lr * min(1, (step + 1) / 200, 5 * (1 - step / settings.steps))
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if step % 100 == 0:
            run.log(step, loss=loss.item())
        if run.sample_due():
            show(step, loss.item(), average.model)
    return average.model
```

The exam uses starting pictures that were not in the training. It also makes videos that are three times as long as the training clips. There we see for the first time what happens when a model lives on its own pictures.

```python
class Exam:
    """The same starting pictures and noise for every check."""

    def __init__(self, config, device, count=64):
        world = config.world
        real = [make_clip(seed, world.features, world) for seed in range(count)]  # not in training
        self.labels = [label_of(clip) for clip in real]
        self.start = to_model(np.stack([clip.frames[:1] for clip in real]), device)
        self.steps, shape = config.flow.steps, (count, 3 * world.frames, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def draw(self, model, frames, count=64):
        start, noise = self.start[:count], self.noise[:count, 1:frames]
        return to_frames(roll_out(model, start, frames, self.steps, noise=noise))


def grade(exam, model, frames):
    """Scores at the training length and for the last part of a long video. Also the speed."""
    begin = time.perf_counter()
    clips = exam.draw(model, 3 * frames)
    speed = 2 * len(clips) * frames / (time.perf_counter() - begin)
    scores = score_asked(clips[:, :frames], exam.labels)
    late = score_asked(clips[:, 2 * frames :], exam.labels)
    scores |= {f"{name}_late": late[name] for name in ("shape", "motion")}
    return {**scores, "frames_per_second": speed}, clips
```

`run_chapter` puts everything together.

```python
def run_chapter(argv):
    """Train a model that makes one frame after the other, and score its videos."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch11", device=device, resume=resume, data="practice-world-1")
    size, world = config.model, config.world
    model = CausalDiT(
        size.width, size.depth, size.heads, size.patch, world.frames, world.size
    ).to(device)  # fmt: skip
    exam = Exam(config, device)

    def make_loss():
        clips, _ = clip_batch(config.train.batch, world, device)
        return true_past_loss(model, clips, times=config.flow.time_sampling)

    def show(step, loss, model):
        clips = exam.draw(model, world.frames, count=12)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips, columns=4), world.fps)
        scores = score_asked(clips, exam.labels[:12])
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    model = train(run, model, make_loss, show)
    scores, clips = grade(exam, model, world.frames)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch11_causal/summary.py --config chapters/ch11_causal/configs/smoke.toml
```

The quick run trains for only a few steps. So its movie still shows colored noise. That is normal. This run only shows that everything works.

Then start the long run with `laptop.toml`.

On the reference laptop, the `shape` score was not yet measured for the first 16 frames. For the last 16 of 48 frames, it was not yet measured. The second number tells how well the model lives on its own pictures. Chapter 13 is all about this difference.

## Break it on purpose

We change one sign. In `earlier`, a noisy frame may look at notes with `then < now`. We write `then <= now`. The mask is now shifted by one frame, so each noisy frame sees the notes of its own finished version.

**Predict first.** What will the loss do? And what will the videos look like?

```python
from flowworld.world.batches import clip_batch


class Leaky(CausalAttention):
    """The bug: a noisy frame can look at the notes about itself."""

    def earlier(self, now, then):
        return self.rule(now, then) & (then <= now)


real = to_model(np.stack([make_clip(seed, [], world).frames for seed in range(6)]))
losses, misses, videos = [], [], []
for leaky in (False, True):
    torch.manual_seed(0)
    model = CausalDiT(width=96, depth=4, heads=4, window=8, size=16)
    for block in model.blocks[1::2]:
        block.ask.__class__ = Leaky if leaky else CausalAttention
    losses.append(practice(model, 200, lambda: clip_batch(16, world)[0]))
    noise = torch.randn(6, 6, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    videos.append(roll_out(model, real[:, :2], frames=8, noise=noise))
    misses.append((videos[-1] - real)[:, 2:].square().mean().item())
print("the leaky model has the lower loss:", losses[1] < 0.5 * losses[0])
print("the leaky model makes the worse videos:", misses[1] > 2 * misses[0])

figure, axes = plt.subplots(2, 1, figsize=(8, 2.6))
for axis, video, name in zip(axes, videos, ("correct", "leaky"), strict=True):
    axis.imshow(np.concatenate(list(to_frames(video[0])), axis=1))
    axis.set(xticks=[], yticks=[], ylabel=name)
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
the leaky model has the lower loss: True
the leaky model makes the worse videos: True
```

![Two rows with 8 frames. The first two frames of each row are given. In the upper row, a blurry object goes on, but changes its color. In the lower row, everything turns into colored noise after the second frame](media/leaky.png)

**This is the most dangerous bug of world models.** The loss looks wonderful. The model has simply learned to copy: the answer lies in its notes. In a rollout, the next frame is not finished yet, so there are no notes to copy from. The world falls apart at once.

The upper row is not good either. This model had only 200 short training steps, so its object gets blurry and changes its color. But the ground stays black, and something goes on moving. More training helps this model. It does not help the leaky one.

**How to detect it:** use the test from section 2, also for the notes. Change a real frame, and check that the noisy frame with the same number does not care. Be suspicious of every loss that is much better than expected.

**How to fix it:** `then < now`. A frame never sees its own answer.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Great loss, but the video turns into noise | The future leaks into the past | Run the test "change one frame" for reading and for drawing |
| The first new frames are good, later ones get worse | Small mistakes add up, because the model has only seen perfect pasts | Normal for this chapter. Chapter 13 works on it |
| The video jumps when it gets longer than the window | The model uses positions that count from the start of the clip | Use only distances between frames |
| Memory grows with every new frame | Old notes are never thrown away | Keep only notes that the next frame may look at |
| Different videos with and without notes | Notes were written from a noisy frame | Read a frame only when it is finished, with the flow time 1 |

## In real models

[Self Forcing](https://github.com/guandeh17/Self-Forcing) turns the open video model Wan 2.1 into a causal one. Look at its file [causal_model.py](https://github.com/guandeh17/Self-Forcing/blob/main/wan/modules/causal_model.py).

- **The same:** the frames look only backward, the notes are called `kv_cache`, and they have a fixed size.
- **Different:** its tokens for space and time share the same layers. So whole frames, with all their tokens, hide from each other. It also draws several latent frames at a time, not only one.

## Scale-up path

- **10 times larger:** draw small groups of 3 or 4 latent frames at once. This makes the motion smoother, but a player waits longer for an answer.
- **100 times larger:** teams rarely train such a model from nothing. They take a finished model that makes whole clips, and teach it to look only backward.

## Recap

- A world model makes one frame after the other, because it cannot know the future.
- A causal mask lets each frame look only at itself and at earlier frames.
- Teacher forcing trains each frame with the true frames before it.
- A key-value cache keeps notes about finished frames, so no work is done twice.
- Changing one frame and looking at the earlier answers proves that nothing leaks.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Why can the model of chapter 05 not run a game?

- A. It is too slow
- B. It draws all frames at once, but the later ones depend on buttons that nobody has pressed yet
- C. It cannot draw more than one object

<details>
<summary>Show the answer</summary>

**B.** Speed can be improved. But frames from the future cannot be used before they exist.

</details>

**Question 2.** The window is 3 frames. At which frames may frame 7 look?

- A. 5, 6, and 7
- B. 7, 8, and 9
- C. All frames from 0 to 7

<details>
<summary>Show the answer</summary>

**A.** Only at itself and at earlier frames, and not further back than the window.

</details>

**Question 3.** Your new world model has a loss that is ten times lower than usual. What do you do first?

- A. Celebrate, and train longer
- B. Make the learning rate smaller
- C. Change one real frame, and check that no answer about this frame or an earlier one changes

<details>
<summary>Show the answer</summary>

**C.** A loss that is too good often means that the model can see its own answer.

</details>

**Question 4.** Why do we never write notes about a noisy frame?

- A. Noisy frames need more memory
- B. The notes must describe the finished frame. Later frames will build on them
- C. Noise has no keys and values

<details>
<summary>Show the answer</summary>

**B.** Notes from a half-finished frame would tell all later frames something wrong.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Autoregressive video and world models](../../docs/resources.md#8-autoregressive-video-and-world-models): the ideas in the order in which they build on each other.
- [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): the model that we changed here.
- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): tools that make masks for whole frames fast.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
