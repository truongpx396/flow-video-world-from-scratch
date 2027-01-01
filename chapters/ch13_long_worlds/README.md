<!-- Generated from main.py. Edit that file instead. -->

# Chapter 13: Worlds that last

**In one sentence:** We find out why a world falls apart after a while, and train a model that repairs its own mistakes and remembers what is hidden.

**Everyday analogy:** Children whisper a sentence from ear to ear. Each child changes only a little, but the last one says something strange. It helps if the children have practiced with unclear whispers, and if they write down a few words along the way.

## What you will make

![Diagram: a real clip gets a little noise. The model finishes each frame, looking at its own earlier frames. The result is an imperfect copy. The model then reads this copy as the past, and learns to draw the real frames after it](media/overview.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | measure how fast a world falls apart, train on the model's own past, and remember hidden things with few notes |
| **You need** | the causal model (chapter 11) and buttons (chapter 12) |
| **You do not need** | a second, larger model as a teacher |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | compares three kinds of past in long videos | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch13_long_worlds/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** We watch a world fall apart (1). We repair it by training on the model's own past (2). Then we give it a memory that costs almost nothing (3). At the end, we compare three kinds of past in a long run (4).

## 1. Why small mistakes grow

**The idea.** In a rollout, each new frame builds on frames that the model made itself. So a small mistake goes into the past, and the next frame builds on it. It adds its own mistake, and so on. This slow loss of quality is called **drift**.

**By hand.** Say each new frame keeps 99% of the quality of the frame before. That sounds good. After 16 frames, 0.99 × 0.99 × ... (16 times) = 0.85 is left. After 160 frames, it is only 0.20. At 10 frames per second, your world is ruined after 16 seconds.

To see drift in seconds, we build a very simple world: a white dot runs in a circle. We know what every good picture of this world looks like. So we compare each new picture with 96 clean ones. If none of them fits, the picture is **lost**.

```python
import math

import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.causal_dit import CausalDiT


def pictures(angles, size=8):
    """Pictures [.., C, H, W] of a dot at these angles [..] of the circle."""
    middle, line = (size - 1) / 2, torch.arange(size)
    across = line - (middle + 0.28 * size * angles.cos())[..., None]
    down = line - (middle + 0.28 * size * angles.sin())[..., None]
    far = down[..., :, None] ** 2 + across[..., None, :] ** 2
    return (2 * torch.exp(-far) - 1).unsqueeze(-3).expand(*angles.shape, 3, size, size)


def dots(count, frames):
    """Clips [B, T, C, H, W] of dots that run left or right, each with its own speed."""
    speed = (0.25 + 0.25 * torch.rand(count, 1)) * (2 * torch.randint(2, (count, 1)) - 1)
    return pictures(2 * math.pi * torch.rand(count, 1) + speed * torch.arange(frames))


def lost(clips):
    """The share of lost pictures at each moment of the clips [B, T, C, H, W]."""
    clean = pictures(torch.arange(96) / 96 * 2 * math.pi)
    distance = (clips[:, :, None] - clean).square().mean((3, 4, 5)).amin(2)
    dot = (clean + 1).square().mean()  # how far an empty picture is from a dot
    return (distance > 0.3 * dot).float().mean(0)
```

We train a small model with the true past, as in chapter 11. A training clip has 8 frames. Then we continue 24 new clips for 128 frames, and count the lost pictures.

```python
from flowworld.flow.rollout import true_past_loss


def practice(model, steps, loss_of, lr=3e-3):
    """A short training on dots. Returns the average loss of the last 20 steps."""
    optimizer, last = torch.optim.AdamW(model.parameters(), lr=lr), []
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        loss = loss_of(model, dots(16, 8))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last = [*last[-19:], loss.item()]
    return sum(last) / len(last)


def long_test(model):
    """Continue 24 new clips for 128 frames, and count the lost pictures at each moment."""
    torch.manual_seed(99)
    return lost(roll_out(model, dots(24, 2), frames=130)[:, 2:])


torch.manual_seed(0)
base = CausalDiT(width=64, depth=4, heads=4, window=8, size=8)
practice(base, 300, true_past_loss)
shares = long_test(base)
print("the first 8 new frames are mostly fine:", (shares[:8].mean() < 0.3).item())
print("later, more pictures are lost:", (shares[-64:].mean() > shares[:8].mean() + 0.1).item())
```

**Expected output:**

```text
the first 8 new frames are mostly fine: True
later, more pictures are lost: True
```

## 2. Learn from your own past

**The idea.** The model has a problem because its practice was too easy. In the training, the past was always perfect. In a rollout, it never is. The model has never seen its own mistakes, so it never learned to repair them.

So we show them to it. We let the model make its own past, and ask for the **true** next frame. This is called **self-rollout** training.

There is one trap. If the model runs freely, its dot soon runs at another speed than the dot in the real clip. Then the true next frame is no longer the right answer. So we keep the model close to the real clip:

1. Take the next real frame, and add **a little** noise.
2. Let the model finish it in one step. It looks at its **own** earlier frames.
3. Read the result into the past, and go on with the next frame.

The result is an imperfect copy of the real clip. The dot is at the right place, but with the typical mistakes of this model.

**By hand.** One clip with 4 frames. The first one is given:

| Step | The model sees | It makes |
|---|---|---|
| copy frame 1 | real frame 0, and frame 1 with a little noise | its own frame 1 |
| copy frame 2 | real frame 0, own frame 1, and frame 2 with a little noise | its own frame 2 |
| copy frame 3 | real frame 0, own frames 1 and 2, and frame 3 with a little noise | its own frame 3 |
| **practice** | the past from this copy | the **real** frames 1, 2, and 3 |

Only the last row teaches the model something. The copy is made without gradients.

```python
import torch

from flowworld.flow.paths import mix
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import Past
from flowworld.train.diffusion_forcing import early_times


@torch.no_grad()
def redraw(model, clips, hints=None, given=2, strength=0.6):
    """An imperfect copy of `clips` [B, T, C, H, W]. Each frame is drawn after its own past."""
    world, copy = World(model), [clips[:, :given]]
    world.read(copy[0], None if hints is None else hints[:, :given])
    t = early_times(clips.shape[:2], strength, device=clips.device)  # below 1: only a little noise
    for number in range(given, clips.shape[1]):
        frame, now = clips[:, number], t[:, number]
        hint = None if hints is None else hints[:, number : number + 1]
        x_t, _ = mix(frame, torch.randn_like(frame), now)
        velocity = model(x_t[:, None], now[:, None], world.past, hints=hint)[:, 0]
        finished = x_t + (1 - now)[:, None, None, None] * velocity  # one step to the end
        copy.append(finished[:, None].clamp(-1, 1))
        world.read(copy[-1], hint)
    return torch.cat(copy, dim=1)


def loss_after(model, past_clips, clips, hints=None, given=2, strength=3.0, times="logit-normal"):
    """Read `past_clips` as the past, and learn to draw the frames of `clips` after it."""
    past, finished = Past(), torch.ones(clips.shape[:2], device=clips.device)
    model(past_clips, finished, past, keep=True, hints=hints)
    t, frames = early_times(clips.shape[:2], strength, times, clips.device), clips.flatten(0, 1)
    x_t, velocity = mix(frames, torch.randn_like(frames), t.flatten())
    answer = model(x_t.view_as(clips), t, past, first=0, hints=hints)
    return (answer - velocity.view_as(clips))[:, given:].square().mean()


def own_past_loss(model, clips, hints=None, given=2, **options):
    """Self-rollout training: the model repairs the mistakes in its own past."""
    return loss_after(model, redraw(model, clips, hints, given), clips, hints, given, **options)
```

Look at `loss_after`. It has two clips: one for the past, and one for the answer. If both are the real clip, this is teacher forcing. If the first one is our copy, it is self-rollout training. **This is the only difference.**

**Does it help?** The model from above learns for 200 more steps, now from its own past.

```python
import copy

import matplotlib.pyplot as plt
import numpy as np

from flowworld.world.batches import to_frames

ours = copy.deepcopy(base)
torch.manual_seed(1)
own_loss = practice(ours, 200, own_past_loss, lr=2e-3)
print("most pictures are clean, even at the end:", (long_test(ours)[-64:].mean() < 0.2).item())

torch.manual_seed(4)
start, noise = dots(8, 2), torch.randn(8, 128, 3, 8, 8)
clips = [roll_out(model, start, frames=130, noise=noise) for model in (base, ours)]
worst = lost(clips[0].transpose(0, 1)).argmax()  # the clip in which the base loses the most
figure, axes = plt.subplots(2, 1, figsize=(9, 2.2))
for axis, made, name in zip(axes, clips, ("before", "after"), strict=True):
    axis.imshow(np.concatenate(list(to_frames(made[worst, 1::9])), axis=1))
    axis.set(xticks=[], yticks=[], ylabel=name)
plt.tight_layout()
plt.show()
```

**Expected output:** `most pictures are clean, even at the end: True`

![Two rows with every ninth frame of a long video. In the upper row, before the training on its own past, the dot fades away after a few pictures. In the lower row, after this training, there is a dot in every picture](media/melting.png)

## 3. Remember what is hidden

**The idea.** From now on, our world has a wall in the middle. Objects disappear behind it, and must come back with the right shape and color. While an object is hidden, only the past knows what it looks like.

The model sees only the frames in its window. A longer window remembers more, but each new frame then has to look at more notes. And most of these notes are nearly the same: frame 7 looks almost like frame 8.

So we do what you do in a long lesson. You remember the last minutes well, and from the time before, you keep a few pages. The model keeps the last frames, and every eighth frame of the time before. These are its **key frames**.

**By hand.** We keep the last 3 frames, every 8th frame before them, and nothing that is 20 or more frames old. At frame 16:

| Rule | Looks at the frames | Notes | Oldest frame |
|---|---|---|---|
| the last 5 frames | 12, 13, 14, 15, 16 | 5 | 12 |
| key frames | 0, 8, 14, 15, 16 | 5 | 0 |

Both have the same number of notes, so both need the same time. But one of them looks back four times as far.

In chapter 11, our attention asks a **rule** who may look at whom. So a memory is only a new rule.

```python
class KeyFrames:
    """A rule: look at the `recent` frames, and at every `every`-th one of the last `reach`."""

    def __init__(self, recent=8, every=4, reach=32):
        self.recent, self.every, self.reach = recent, every, reach

    def __call__(self, now, then):
        """May frame number `now` look at frame number `then`?"""
        ago = now - then
        return (ago >= 0) & ((ago < self.recent) | ((then % self.every == 0) & (ago < self.reach)))
```

**The test.** We ask the rule about frame 16.

```python
numbers = torch.arange(20)
print(numbers[KeyFrames(recent=3, every=8, reach=20)(torch.tensor(16), numbers)].tolist())
```

**Expected output:** `[0, 8, 14, 15, 16]`

**Does it remember?** We build a box with a lid. At the start, it is open, and one of four lamps is on. Then the lid closes, and everything is black. When we press "up", the lid opens for one frame. The same lamp must still be on.

In the training, the lid opens at random moments. In the test, it stays closed for 15 frames. Both models have 5 notes. If a model has forgotten the lamp, it can only guess, and is right in one of four cases.

```python
from torch import nn

from flowworld.models.actions import ActionDiT
from flowworld.models.causal_dit import Recent


def box(count, opens, frames=17):
    """Clips of a box, the buttons that made each frame, and the number of the lamp."""
    lamp, button = torch.randint(4, (count,)), (torch.rand(count, frames) < opens).long()
    button[:, 0] = button[:, -1] = 1  # open at the start and at the end
    light = (2 * nn.functional.one_hot(lamp, 4).float() - 1).repeat_interleave(2, dim=-1)
    rows = torch.where(button[..., None] == 1, light[:, None], -1.0)
    return rows[:, :, None, None].expand(-1, -1, 3, 8, -1), button, lamp


for name, rule in (("last frames", Recent(5)), ("key frames", KeyFrames(3, 8, 20))):
    torch.manual_seed(0)
    model = ActionDiT(width=64, depth=2, heads=4, size=8, rule=rule)
    practice(model, 200, lambda model, _: true_past_loss(model, *box(16, opens=0.15)[:2]))
    clips, button, lamp = box(64, opens=0)  # closed, until the last frame
    made = roll_out(model, clips[:, :1], frames=17, hints=button)[:, -1]
    seen = made.mean((1, 2)).unflatten(-1, (4, 2)).mean(-1).argmax(-1)
    print(f"{name}: remembers the lamp: {(seen == lamp).float().mean().item() > 0.9}")
```

**Expected output:**

```text
last frames: remembers the lamp: False
key frames: remembers the lamp: True
```

A model with several time layers can hand facts on from frame to frame, so it remembers a little longer than its window. But everything that is handed on many times also drifts.

## 4. The real run

**Three kinds of past.** You now know three ways to train:

| Method | The past in the training | Chapter |
|---|---|---|
| true past | real frames | 11 |
| noisy past | real frames, each with its own noise | 12 |
| own past | the model's imperfect copy | 13 |

For a fair comparison, all three continue from the same model. First, we train this base with the noisy past. Then we make three copies, and each one learns for the same number of steps with its own method. The world has a wall, and a white ball that you control. All models use key frames.

Here are the imports, the three methods, and the plan for the steps.

```python
import copy
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, led_by
from flowworld.models.memory import KeyFrames
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.train.self_rollout import loss_after, own_past_loss
from flowworld.world.batches import action_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import beginning, make_clip
from flowworld.world.scores import drift, score_many, score_over_time

METHODS = {
    "true": lambda model, clips, hints, **options: loss_after(model, clips, clips, hints, **options),
    "noisy": noisy_past_loss,
    "own": own_past_loss,
}


def plan(step, steps):
    """Which model learns at this step, how many steps it had already, and how many it gets."""
    part, first = steps // 8, steps - 3 * (steps // 8)  # five parts for the base, one per method
    if step < first:
        return "base", step, first
    return list(METHODS)[(step - first) // part], (step - first) % part, part
```

The training loop walks through this plan. When a new method begins, it starts again from the base. All models are saved together, so you can stop and resume at any time.

```python
def train(run, model, make_loss):
    """Train the base, and then one copy of it with each method. Returns the finished models."""
    settings, average, name = run.config.train, WeightAverage(model), "own"
    models = {name: copy.deepcopy(average.model) for name in ("base", *METHODS)}
    everything = torch.nn.ModuleDict({"model": model, "average": average.model, **models})
    optimizer = MuonAdamW(model, lr=settings.lr)
    announce(run, lambda name: make_loss(model, name))
    for step in run.steps(everything, optimizer):
        name, count, length = plan(step, settings.steps)
        if name != "base" and count == 0:  # a new method begins
            for new in (model, average.model):
                new.load_state_dict(models["base"].state_dict())
            optimizer.state.clear()
        average.count, size = count, settings.lr * (1 if name == "base" else 0.3)
        for group in optimizer.param_groups:
            group["lr"] = size * min(1, (count + 1) / 200, 5 * (1 - count / length))
        loss = make_loss(model, name)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if count + 1 == length:
            models[name].load_state_dict(average.model.state_dict())
        if step % 100 == 0 or count == 0:
            run.log(step, loss=loss.item(), base=float(name == "base"))
            print(f"step {step}, {name}: loss {loss.item():.3f}", flush=True)
    models[name].load_state_dict(average.model.state_dict())  # also after an early stop
    return {done: models[done] for done in list(models)[: list(models).index(name) + 1]}


def announce(run, make_loss):
    """Say what the run will take. The methods need different times, so we time each one."""
    seconds = []
    for name in ("base", *METHODS):
        seconds.append(seconds_per_step(lambda name=name: make_loss(name).backward()))
        run.meter.look()
    average = (5 * seconds[0] + sum(seconds[1:])) / 8  # as in the plan
    train, hours = run.config.train, run.config.run.max_hours
    print(f"Device: {run.device.type} | seed: {run.config.run.seed} | folder: {run.folder}")
    print(estimate_training(average, train.steps, hours, memory_gb=run.meter.peak_gb), flush=True)
```

In the exam, every model gets the same 4 real frames, the same buttons, and the same noise. It continues them until the video has 128 frames. This is more than 12 seconds, and 4 times as long as a training clip.

We score each part of 16 frames for itself. So we see how the quality changes. The slope of this curve is the `drift`: the change of the scores per 10 seconds. The `memory` score looks at objects that come back from behind the wall. Do they have the right look, and are they at the right place?

```python
class Exam:
    """Long videos from the same starts, with the same buttons and noise for every model."""

    def __init__(self, config, device, count=32, given=4):
        self.steps, self.frames = config.flow.steps, 4 * config.world.frames
        world = replace(config.world, frames=self.frames)
        self.part = min(16, config.world.frames)
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        frames = np.stack([clip.frames[:given] for clip in self.real])
        self.start, self.world = to_model(frames, device), world
        actions = np.stack([clip.actions for clip in self.real])
        self.hints = led_by(torch.as_tensor(actions, device=device))
        shape = (count, self.frames - given, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def grade(self, model):
        """Returns the videos, their scores, and the curve of each score over time."""
        clips = roll_out(model, self.start, self.frames, self.steps, self.hints, self.noise)
        clips, half = to_frames(clips), self.frames // 2
        curves = score_over_time(clips, self.real, self.part)
        early = score_many(clips[:, :half], [beginning(clip, half) for clip in self.real])
        scores = {f"{name}_at_the_end": curves[name][-1] for name in ("shape", "motion", "action")}
        scores["drift"] = drift(curves, self.part, self.world.fps)["drift"]
        if "memory" in early:
            scores["memory"] = early["memory"]
        return clips, scores, curves


def draw_chart(path, curves, part, fps):
    """The quality over time, one line for each method."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for axis, score in zip(axes, ("shape", "motion", "action"), strict=True):
        for (name, curve), style in zip(curves.items(), ("o:", "s--", "^-."), strict=False):
            seconds = (np.arange(len(curve[score])) + 0.5) * part / fps
            axis.plot(seconds, curve[score], style, label=f"{name} past")
        axis.set(xlabel="seconds of video", title=score, ylim=(0, 1.05))
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
```

`run_chapter` puts everything together. It saves one movie for each method, and a chart of the quality over time.

```python
def run_chapter(argv):
    """Compare three kinds of past in long videos."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch13", device=device, resume=resume, data="practice-world-1")
    size, world = config.model, config.world
    model = ActionDiT(size.width, size.depth, size.heads, size.patch, world.frames, world.size,
                      rule=KeyFrames(reach=world.frames)).to(device)  # fmt: skip
    exam = Exam(config, device)

    def make_loss(model, name):
        clips, actions = action_batch(config.train.batch, world, device)
        method = METHODS["noisy" if name == "base" else name]
        return method(model, clips, led_by(actions), times=config.flow.time_sampling)

    models = train(run, model, make_loss)
    models.pop("base")
    metrics, curves = {}, {}
    for name, model in models.items():
        clips, scores, curves[name] = exam.grade(model)
        metrics |= {f"{name}_{key}": value for key, value in scores.items()}
        save_gif(run.samples / f"{name}.gif", grid(clips[:12], columns=4), world.fps)
        print(f"{name} past:", {key: round(value, 2) for key, value in scores.items()})
    draw_chart(run.samples / "quality.png", curves, exam.part, world.fps)
    run.finish(metrics)
    print(f"Look at the chart: {run.samples / 'quality.png'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch13_long_worlds/summary.py --config chapters/ch13_long_worlds/configs/smoke.toml
```

The quick run trains for only a few steps. So its movies still show colored noise. That is normal. This run only shows that everything works.

Then start the long run with `laptop.toml`. When it is done, open `quality.png`, and watch the movies side by side.

Do not expect the large difference of the dot world. In our short test of this run, the three curves were much closer together. Single scores even changed places. So compare several seeds before you call a winner.

On the reference laptop, these were the results at the end of the long videos:

| Method | `shape` at the end | `drift` per 10 seconds | `memory` |
|---|---|---|---|
| true past | not yet measured | not yet measured | not yet measured |
| noisy past | not yet measured | not yet measured | not yet measured |
| own past | not yet measured | not yet measured | not yet measured |

## Break it on purpose

We forget to call `redraw`. So the model practices only with true past frames. Everything else is the same as in section 2: the same base, the same number of steps, and the same learning rate.

**Predict first.** Which model will have the lower loss? And which one makes the better long videos?

```python
def forgetful_loss(model, clips):
    """The bug: the past is the real clip, not the model's own copy."""
    return loss_after(model, clips, clips)


forgetful = copy.deepcopy(base)
torch.manual_seed(1)
its_loss = practice(forgetful, 200, forgetful_loss, lr=2e-3)
curves = {"true past": long_test(forgetful), "own past": long_test(ours)}
print("the bug makes the loss smaller:", its_loss < 0.5 * own_loss)
ends = {name: curve[-64:].mean().item() for name, curve in curves.items()}
print("the bug loses more pictures:", ends["true past"] > ends["own past"] + 0.05)

figure, axis = plt.subplots(figsize=(7, 2.8))
for (name, curve), style in zip(curves.items(), ("o:", "^-"), strict=True):
    axis.plot(range(5, 128, 10), curve[:120].view(12, 10).mean(1).tolist() + [curve[120:].mean()],
              style, label=name)  # fmt: skip
axis.set(xlabel="new frame", ylabel="share of lost pictures", ylim=(0, 1))
axis.legend()
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
the bug makes the loss smaller: True
the bug loses more pictures: True
```

![A chart of the share of lost pictures over 128 new frames. The line for the true past rises quickly and stays high. The line for the own past stays much lower](media/drift.png)

**The loss looks better, and the world is worse.** The loss only asks: "How good is the next frame after a perfect past?" Your player asks something else: "How good is frame 100 after 99 of your own frames?" With the true past, the task is easier, so the loss is smaller. But it is the wrong task.

**How to detect it:** never judge a world model by its loss alone. Make long videos in every check, and plot the quality over time.

**How to fix it:** train on pasts that look like the ones in real use. Then the model learns to repair them.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Good at first, then the world melts | The model has only seen perfect pasts | Train for a while on its own past |
| Self-rollout training makes everything blurry | The copy is too far from the real clip | Use less noise in `redraw`, and train the base longer first |
| An object comes back with another color | The frames that showed it are no longer in the notes | Use key frames, or a longer reach |
| The model gets slower with every frame | Old notes are never thrown away | Check that the number of notes stays the same after a while |
| Training is much slower than before | The copy is made frame by frame | Normal. So use it only for the last part of the training |

## In real models

Our `redraw` is a small version of [self-resampling](https://arxiv.org/abs/2512.15702), from a paper of the year 2025. We did not find its code.

- **The same:** real frames get a little noise, and the model finishes them in one step after its own past. No gradients flow through the copy. A phase with the true past comes first.
- **Different:** its model chooses for itself which old frames it looks at. Our rule is fixed.

[Self Forcing](https://github.com/guandeh17/Self-Forcing) goes another way. Look at its file [self_forcing_training.py](https://github.com/guandeh17/Self-Forcing/blob/main/pipeline/self_forcing_training.py). There, the model makes whole videos from pure noise. No real clip fits them, so a second, larger model judges how real they look.

## Scale-up path

- **10 times larger:** let the model make several frames at once, so the copy needs fewer steps. Start with short clips, and make them longer during the training.
- **100 times larger:** key frames of one place are not enough for a large world. Then teams save where each frame was seen, and look up the frames that show the same place.

## Recap

- Drift means that small mistakes grow, because each frame builds on the frames before.
- A model can only repair mistakes that it has seen in the training.
- Self-rollout training uses the model's own imperfect past, but asks for the true next frame.
- Key frames look far back with a small and fixed number of notes.
- A lower loss does not mean a better world. Measure the quality over time.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Why does a world get worse with time, although each single frame is good?

- A. The computer gets warm and makes mistakes
- B. Each new frame builds on earlier frames, so small mistakes add up
- C. The noise gets stronger from frame to frame

<details>
<summary>Show the answer</summary>

**B.** This is drift. A mistake goes into the past, and all later frames build on it.

</details>

**Question 2.** Two models start from the same base. Model A trains on the true past and has the loss 0.003. Model B trains on its own past and has the loss 0.02. Which one makes the better long videos?

- A. Probably B. Its task was harder, but it is the task that counts in a rollout
- B. A, because its loss is lower
- C. Both are equal, because they have the same base

<details>
<summary>Show the answer</summary>

**A.** The two losses measure different tasks, so you cannot compare them. Make long videos and look.

</details>

**Question 3.** In self-rollout training, why does the model redraw a real frame with a little noise, and not start from pure noise?

- A. Pure noise needs more memory
- B. The model cannot start from pure noise
- C. The copy must stay close to the real clip. Otherwise, the true next frame would no longer fit

<details>
<summary>Show the answer</summary>

**C.** If the ball in the copy flies somewhere else, the real next frame is the wrong answer.

</details>

**Question 4.** What is the advantage of key frames?

- A. They look far back with a small, fixed number of notes
- B. They make every frame sharper
- C. They remove the need for a causal mask

<details>
<summary>Show the answer</summary>

**A.** Neighboring frames are nearly the same. A few old frames are enough to remember what was there.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Autoregressive video and world models](../../docs/resources.md#8-autoregressive-video-and-world-models): from teacher forcing to self forcing, and the projects for long videos and memory.
- [Evaluation](../../docs/resources.md#13-evaluation): how others measure long videos.
- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): how to make each frame faster. This is the topic of real-time worlds.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
