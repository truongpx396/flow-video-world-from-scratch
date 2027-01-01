<!-- Generated from main.py. Edit that file instead. -->

# Chapter 14: Few steps, fast worlds

**In one sentence:** We teach a model to draw each frame in one or two steps, so that your world answers your keys in real time.

**Everyday analogy:** A new cook follows a recipe step by step. A good teacher tastes the finished dish and says what to change. After a while, the cook goes straight to the finished dish.

## What you will make

![Diagram: the fast student turns noise into a picture in two steps. A little noise is added to this picture. The slow teacher and the critic both guess the clean picture. The difference of their guesses shows the student what to change](media/overview.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | explain why few steps are hard, train a fast student in three ways, and measure if it still has new ideas |
| **You need** | samplers (chapter 03), and a world with buttons (chapter 12). Chapter 13 helps |
| **You do not need** | a larger model as a teacher. Your own slow model is the teacher |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | trains a slow world, and three fast ones | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch14_few_steps/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First, we see what goes wrong with few steps (1). Then a slow teacher helps a fast student (2). A second way needs no teacher at all (3). After that, we bring both ways into our world (4). At the end, you play in it (5).

## 1. Why few steps are hard

**The idea.** Our world draws each frame with 5 Heun steps. That is 9 questions to the model, and one more to remember the frame. Can we simply take fewer steps? Sometimes yes, and sometimes not at all. It depends on one thing: **is there more than one good answer?**

At the start, the model sees only noise. So its first arrow points to the **average** of all good answers. With many steps, this is fine, because the next arrows decide for one of them. With one step, we get the average itself.

**By hand.** You see a single picture of a ball. In the next frame, it can be 2 pixels further left, or 2 pixels further right. Both are equally likely.

| | Place of the ball |
|---|---|
| many steps | −2 or +2, a new choice each time |
| one step | (−2 + 2) / 2 = 0. It stands still, and looks like a ghost of both |

But if you have seen **two** pictures, you know where the ball goes. Then there is only one good answer, and the average of one answer is right. So one step is enough.

To see this quickly, we go back to dots in the plane, as in chapter 02. The data are six spots on a ring.

```python
import math

import torch

from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.point_mlp import PointMLP

angles = torch.arange(6) / 6 * 2 * math.pi
SPOTS = 1.5 * torch.stack([angles.cos(), angles.sin()], dim=1)


def dots(count):
    """Dots [B, 2]. Each one is near one of the six spots."""
    return SPOTS[torch.randint(6, (count,))] + 0.08 * torch.randn(count, 2)


def check(dots):
    """The share of dots near a spot, and how many spots get at least 3% of all dots."""
    far, spot = torch.cdist(dots, SPOTS).min(dim=1)
    shares = torch.bincount(spot[far < 0.35], minlength=6) / len(dots)
    return shares.sum().item(), (shares > 0.03).sum().item()
```

We train a slow model, and compare 20 steps with one step.

```python
def practice(weights, steps, loss_of, lr=3e-3, **options):
    """A short training. `weights` is a list of everything that learns."""
    optimizer = torch.optim.AdamW(weights, lr=lr, **options)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 4 * (1 - step / steps))
        optimizer.zero_grad()
        loss_of().backward()
        optimizer.step()


torch.manual_seed(0)
slow = PointMLP()
practice(slow.parameters(), 1200, lambda: flow_loss(slow, dots(256)))
slow.requires_grad_(False)
noise = torch.randn(2000, 2)
many, one = generate(slow, noise, steps=20), generate(slow, noise, steps=1)
print("20 steps: nearly all dots are good:", check(many)[0] > 0.9)
print("1 step: nearly no dot is good:", check(one)[0] < 0.1)
```

**Expected output:**

```text
20 steps: nearly all dots are good: True
1 step: nearly no dot is good: True
```

With one step, all dots land in the middle of the ring. This is the average of the six spots, and there is no data at all.

## 2. Learn from a teacher

**The idea.** We make a copy of the slow model, and call it the **student**. It must learn to jump from noise to a good dot in one step. The slow model is its teacher. To pass the skill of a slow model on to a fast one is called **distillation**.

Which dot should the student make from which noise? We do not care. We only want its dots **as a whole** to look like the dots of the teacher. So we need to know two things about each place:

- Where are the good dots? The **teacher** knows.
- Where are the student's dots at the moment? A second copy learns this, all the time. It is called the **critic**.

Now we take a dot of the student, add some noise, and ask both: "Where was this dot before the noise?" Then we move the student's dot by the difference of the two answers.

**By hand.** There are two spots, at −1 and at +1. The teacher uses both equally often. But the student has become lazy, and makes 80% of its dots at −1. A noisy dot lies exactly in the middle:

| Who | Best guess for the clean dot |
|---|---|
| teacher | 0.5 × (−1) + 0.5 × (+1) = 0 |
| critic | 0.8 × (−1) + 0.2 × (+1) = −0.6 |
| **push** = teacher − critic | 0 − (−0.6) = **+0.6** |

The push goes to the right, to the spot that the student has forgotten. When the student makes both spots equally often, the critic agrees with the teacher. Then the push is zero, and the student is done.

This method is called **distribution matching distillation (DMD)**. First, we need a way to draw with few steps. The student guesses the clean result at once. If there are more steps, we add new noise, but less, and it guesses again.

```python
import torch

from flowworld.flow.paths import mix
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import Past


def guess(model, x_t, t):
    """Go to the end in one step: the best guess for the clean data."""
    left = 1 - t.view(-1, *[1] * (x_t.dim() - 1))
    return x_t + left * model(x_t, t)


def quick_draw(model, noise, steps=2, stop=None):
    """Guess the clean data, add new noise, and guess again. `stop` ends after this many steps.

    In the training, only the last step gets gradients.
    """
    x, stop = noise, stop or steps
    for i in range(stop):
        t = torch.full((len(x),), i / steps, device=x.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and i + 1 == stop):
            clean = guess(model, x, t)
        if i + 1 < stop:
            x, _ = mix(clean, torch.randn_like(x), t + 1 / steps)
    return clean
```

Next, the push and the two losses. The critic learns with the usual flow matching loss from chapter 02. Only its data are special: it learns from the dots of the student.

The loss of the student looks strange, so read it slowly. We want to move the results in the direction of the push. The gradient of `-(fake * direction)` is exactly `-direction`. So a step downhill moves `fake` by the push.

```python
import torch

from flowworld.flow.few_step import guess, quick_draw
from flowworld.flow.paths import flow_loss, mix


@torch.no_grad()
def push(fake, teacher, critic):
    """Where should these results of the student move? The teacher's guess minus the critic's."""
    t = 0.02 + 0.96 * torch.rand(len(fake), device=fake.device)  # neither only noise nor clean
    x_t, _ = mix(fake, torch.randn_like(fake), t)
    return guess(teacher, x_t, t) - guess(critic, x_t, t)


def distill_loss(student, teacher, critic, noise, steps=2):
    """One lesson for the student, and one for the critic. Both learn from the same results."""
    stop = int(torch.randint(1, steps + 1, ()))  # each step of the student gets its turn
    fake = quick_draw(student, noise, steps, stop)
    direction = push(fake, teacher, critic)
    return -(fake * direction).flatten(1).sum(1).mean() + flow_loss(critic, fake.detach())
```

Now the student learns to do it in **one** step. One detail is important: `betas=(0.0, 0.99)` turns off the momentum of the optimizer. Usually, momentum helps, because it remembers the last directions. But here, the critic changes all the time, so old directions are soon wrong.

```python
import copy

import matplotlib.pyplot as plt

from flowworld.flow.few_step import quick_draw
from flowworld.train.distill import distill_loss


def distill(loss_of, steps=800):
    """Train a student and its critic. Both start as copies of the slow model."""
    student, critic = (copy.deepcopy(slow).requires_grad_(True) for _ in range(2))
    weights = [*student.parameters(), *critic.parameters()]
    practice(weights, steps, lambda: loss_of(student, critic), lr=1e-3, betas=(0.0, 0.99))
    return student.requires_grad_(False)


torch.manual_seed(1)
student = distill(lambda new, critic: distill_loss(new, slow, critic, torch.randn(256, 2), steps=1))
fast = quick_draw(student, noise, steps=1)
print("more than half of the dots are good:", check(fast)[0] > 0.5)
print("the student still knows all six spots:", check(fast)[1] == 6)

figure, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharex=True, sharey=True)
names = ("slow model, 20 steps", "slow model, 1 step", "student, 1 step")
for axis, result, name in zip(axes, (many, one, fast), names, strict=True):
    axis.scatter(*result[:800].T, s=4)
    axis.set(title=name, xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), aspect="equal")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
more than half of the dots are good: True
the student still knows all six spots: True
```

![Three charts with dots. The slow model with 20 steps makes six clear spots on a ring. With 1 step, all of its dots lie in the middle. The student with 1 step makes the six spots again, with some dots between them](media/student.png)

Quite a few dots lie between the spots. The student cannot avoid this completely. Two noise dots that lie close together must land close together, too. But somewhere, the way must change from one spot to the next. With more steps, there are fewer such dots.

## 3. Learn to jump without a teacher

**The idea.** Maybe you do not want to train a slow model first, and then two more. A **shortcut model** learns from real data and from itself, in a single training. We tell it not only the flow time, but also **how far it will jump**. So it knows if it should answer for a tiny step, or for the whole way.

How does it learn a large jump? One large jump must end where **two half jumps** end. So the model makes two half jumps itself, and this is the answer for the large one. The tiny jumps learn from real data, with the usual loss.

**By hand.** The model makes two half jumps of the size ½. The first arrow says "4 per unit of time", and the second one says "2".

| | Way |
|---|---|
| two half jumps | ½ × 4 + ½ × 2 = 3 |
| one whole jump of the size 1 | 1 × ? = 3, so the right arrow is **3** |

The answer is always the average of the two arrows.

A quarter of the examples practices jumps. All jumps start on a fixed grid. A jump of the size ½, for example, starts at the flow time 0 or ½.

```python
import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.models.actions import ActionDiT

SIZES = 4  # 1/8 or less, 1/4, 1/2, and 1


def number_of(jump):
    """0 for a tiny step of 1/8 or less, 1 for 1/4, 2 for 1/2, and 3 for the whole way."""
    return (8 * jump).clamp(min=1).log2().round().long()


def shortcut_loss(model, steady, data, share=0.25, times="uniform"):
    """Tiny steps learn from the data, and jumps from two half jumps of `steady`.

    `steady` is the slow average of the model (chapter 08). Its answers do not shake so much.
    """
    count, device, noise = len(data), data.device, torch.randn_like(data)
    half = 0.5 ** torch.randint(1, 4, (count,), device=device)  # 1/2, 1/4, or 1/8
    start = (torch.rand(count, device=device) / (2 * half)).floor() * 2 * half  # on the grid
    jumps = torch.arange(count, device=device) < share * count
    t = torch.where(jumps, start, pick_times(count, times, device))
    x_t, velocity = mix(data, noise, t)
    wide = (-1, *[1] * (data.dim() - 1))
    with torch.no_grad():
        first = steady(x_t, t, jump=half)
        second = steady(x_t + half.view(wide) * first, t + half, jump=half)
    goal = torch.where(jumps.view(wide), (first + second) / 2, velocity)
    answer = model(x_t, t, jump=torch.where(jumps, 2 * half, 0.0))
    return (answer - goal).square().mean()
```

To draw, we follow a few large jumps. The world model needs to know their size, too. So it gets one more embedding, next to the flow time and the button.

```python
def jump_draw(model, noise, steps=2):
    """Draw with a few large jumps. The model knows their size."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        x = x + model(x, t, jump=torch.full_like(t, 1 / steps)) / steps
    return x


class ShortcutDiT(ActionDiT):
    """The world model of chapter 12. It also knows how far it will jump."""

    def __init__(self, width=192, *size, **options):
        super().__init__(width, *size, **options)
        self.length, self.jump = nn.Embedding(SIZES, width), None
        nn.init.zeros_(self.length.weight)  # at first, all jumps are the same

    def forward(self, x_t, t, *past, jump=None, **options):
        self.jump = jump
        return super().forward(x_t, t, *past, **options)

    def describe(self, t, hints=None):
        """One list of numbers per frame: flow time, button, and the size of the jump."""
        jump = torch.zeros_like(t) if self.jump is None else self.jump
        return super().describe(t, hints) + self.length(number_of(jump))
```

We test the loss with the dots. The small model gets the size of the jump as one more input. It starts from zero, and never sees the slow model.

```python
from flowworld.train.optimizers import WeightAverage
from flowworld.train.shortcut import SIZES, jump_draw, number_of, shortcut_loss


class JumpMLP(PointMLP):
    """The model for dots of chapter 02. It also knows how far it will jump."""

    def __init__(self, width=128):
        super().__init__(width)
        self.length = torch.nn.Embedding(SIZES, width)

    def forward(self, x_t, t, jump):
        inputs = torch.cat([x_t, t[:, None]], dim=1)
        waves = [wave(speed * inputs) for speed in self.speeds for wave in (torch.sin, torch.cos)]
        first, *others = self.layers
        x = first(torch.cat([inputs, *waves], dim=1)) + self.length(number_of(jump))
        return torch.nn.Sequential(*others)(x)


torch.manual_seed(0)
model = JumpMLP()
steady = WeightAverage(model, keep=0.99)


def lesson():
    steady.update(model)
    return shortcut_loss(model, steady.model, dots(512))


practice(model.parameters(), 2000, lesson)
good, spots = check(jump_draw(steady.model, noise, steps=1).detach())
print("one jump: more than half of the dots are good:", good > 0.5)
print("all six spots:", spots == 6)
```

**Expected output:**

```text
one jump: more than half of the dots are good: True
all six spots: True
```

## 4. Into the world

**The idea.** In a world, each frame has its own set of good answers, because each frame has another past. So teacher, critic, and student must all look at the **same past**. Then they talk about the same frame.

This gives us a choice, and you know it from chapter 13. Which past do we use in the training?

| Method | The past in the training | Needs a teacher |
|---|---|---|
| learn from a teacher | real frames | yes |
| learn on own outputs | frames that the student has made **itself** | yes |
| shortcut model | real frames | no |

The second row was difficult in chapter 13. A free video of the student goes its own way, so no real frame fits it. That is why we stayed close to the real clip. But now we do not need a real frame. The teacher can say for **any** past which next frames are good. So the student may run freely, exactly as in real use. This is called **self forcing**.

In code, the two methods differ in one line. The function `after` reads a past, and returns a model that draws all frames after it at once.

```python
def after(model, past_clip, hints=None):
    """Read a clip as the past. Returns a model that draws its frames 1, 2, ... all at once.

    Each frame sees only the past before it. For this model, each frame is one example.
    """
    past, shape = Past(), (len(past_clip), past_clip.shape[1] - 1)
    finished = torch.ones(past_clip.shape[:2], device=past_clip.device)  # flow time 1
    model(past_clip, finished, past, keep=True, hints=hints)
    later = None if hints is None else hints[:, 1:]

    def velocity(x_t, t, **more):
        x_t, t = x_t.unflatten(0, shape), t.unflatten(0, shape)
        more = {name: value.unflatten(0, shape) for name, value in more.items()}
        return model(x_t, t, past, first=1, hints=later, **more).flatten(0, 1)

    return velocity
```

To play, we need a world that draws one frame after the other. `FastWorld` is the `World` of chapter 11 with another way to draw. And `go_on` continues a video in it.

```python
class FastWorld(World):
    """The world of chapter 11, but it draws each frame with another method."""

    def __init__(self, model, steps=2, method=quick_draw):
        super().__init__(model, steps)
        self.method = method

    @torch.no_grad()
    def draw(self, noise, hints=None):
        """Turn noise [B, C, H, W] into the next frame [B, 1, C, H, W]."""

        def velocity(x, t, **more):
            more = {name: value[:, None] for name, value in more.items()}
            return self.model(x[:, None], t[:, None], self.past, hints=hints, **more)[:, 0]

        return self.method(velocity, noise, self.steps)[:, None].clamp(-1, 1)


def go_on(world, start, frames, hints=None):
    """Continue `start` [B, P, C, H, W] in a new world, until there are `frames` frames."""
    clip, given = start, start.shape[1]

    def part(first, last):
        return None if hints is None else hints[:, first:last]

    world.read(start, part(0, given))
    for number in range(given, frames):
        now = part(number, number + 1)
        new = world.draw(torch.randn_like(start[:, 0]), now)
        clip = torch.cat([clip, new], dim=1)
        if number + 1 < frames:
            world.read(new, now)
    return clip
```

**The test.** A fast world must give the same frames as the training. So we draw one frame in both ways, with the same noise.

```python
from flowworld.flow.few_step import FastWorld, after
from flowworld.train.shortcut import ShortcutDiT

torch.manual_seed(0)
model = ShortcutDiT(width=48, depth=2, heads=2, window=4, size=8)
torch.nn.init.normal_(model.leave.weight, std=0.02)  # a new model answers only zeros
clip, buttons = torch.rand(1, 4, 3, 8, 8), torch.randint(5, (1, 4))
start = torch.randn(3, 3, 8, 8)
with torch.no_grad():
    at_once = quick_draw(after(model, clip, buttons), start, steps=1)
world = FastWorld(model, steps=1)
world.read(clip[:, :3], buttons[:, :3])
alone = world.draw(start[2:], buttons[:, 3:])[0]
print("the same frame:", torch.allclose(alone, at_once[2:].clamp(-1, 1), atol=1e-5))
```

**Expected output:** `the same frame: True`

**How we measure.** The scores of chapter 12 look at one video at a time. They cannot see if all videos are the same. So we need a new one. We draw 8 videos from the **same** first picture, and look where the free object goes.

- `variety`: how different are the ways? 1 means as different as in the real world, and 0 means always the same way.
- `travel`: how far does the object go? 1 means as far as a real one.

The run trains a slow world first. Then each of the three methods starts from a copy of it. Here are the imports, and the plan.

```python
import copy
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from flowworld.core.checkpoint import save_checkpoint
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.few_step import FastWorld, after, go_on, quick_draw
from flowworld.flow.rollout import World
from flowworld.models.actions import led_by
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.distill import distill_loss
from flowworld.train.optimizers import WeightAverage
from flowworld.train.shortcut import ShortcutDiT, jump_draw, shortcut_loss
from flowworld.world.batches import action_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_many, variety

METHODS = ("teacher", "own", "shortcut")
FEW = 2  # steps of the fast models


def plan(step, steps):
    """Which model learns at this step, how many steps it had already, and how many it gets."""
    part, first = steps // 8, steps - 3 * (steps // 8)  # five parts for the slow one
    if step < first:
        return "slow", step, first
    return METHODS[(step - first) // part], (step - first) % part, part
```

The next function is the heart of the run. It gives the loss of each method. Look for the one line that makes the difference between "teacher" and "own".

```python
def lesson(name, models, config, device):
    """The loss for one step of a method."""
    clips, actions = action_batch(config.train.batch, config.world, device)
    hints, times, model = led_by(actions), config.flow.time_sampling, models["model"]
    frames = clips[:, 1:].flatten(0, 1)  # each frame is one example
    if name == "slow":
        return noisy_past_loss(model, clips, hints, times=times)
    if name == "shortcut":
        views = [after(one, clips, hints) for one in (model, models["average"])]
        return shortcut_loss(*views, frames, times=times)
    if name == "own":  # the only difference: the student makes its own past
        clips = go_on(FastWorld(model, FEW), clips[:, :1], clips.shape[1], hints)
    views = [after(models[one], clips, hints) for one in ("model", "slow", "critic")]
    return distill_loss(*views, torch.randn_like(frames), FEW)
```

The training loop follows this plan, as in chapter 13. When a method begins, it gets a copy of the slow model, and its optimizer loses its momentum.

```python
def train(run, model):
    """Train the slow world, and then the three fast ones. Returns all finished models."""
    settings, average = run.config.train, WeightAverage(model, keep=0.998)
    parts = {name: copy.deepcopy(average.model) for name in ("slow", *METHODS)}
    critic = copy.deepcopy(model)
    models = torch.nn.ModuleDict({"model": model, "average": average.model, "critic": critic} | parts)
    learners = [x for one in (model, critic) for x in one.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(learners, lr=settings.lr)
    minutes = announce(run, lambda name: lesson(name, models, run.config, run.device))
    for step in run.steps(models, optimizer):
        name, count, length = plan(step, settings.steps)
        if name != "slow" and count == 0:  # a new method begins
            for new in (model, critic, average.model):
                new.load_state_dict(parts["slow"].state_dict())
            optimizer.state.clear()
        average.count, group = count, optimizer.param_groups[0]
        group["betas"] = (0.9, 0.99) if name in ("slow", "shortcut") else (0.0, 0.99)
        size = settings.lr * (1 if name == "slow" else 0.3 if name == "shortcut" else 0.1)
        group["lr"] = size * min(1, (count + 1) / 200, 5 * (1 - count / length))
        loss = lesson(name, models, run.config, run.device)
        optimizer.zero_grad()
        loss.backward()
        for one in (model, critic):
            torch.nn.utils.clip_grad_norm_(one.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if count + 1 == length:
            parts[name].load_state_dict(average.model.state_dict())
        if step % 100 == 0 or count == 0:
            run.log(step, loss=loss.item(), slow=float(name == "slow"))
            print(f"step {step}, {name}: loss {loss.item():.3f}", flush=True)
    parts[name].load_state_dict(average.model.state_dict())  # also after an early stop
    done = list(parts)[: list(parts).index(name) + 1]
    return {name: parts[name] for name in done}, minutes
```

The methods need different times for one step. So we measure each of them before the training begins.

```python
def announce(run, lesson):
    """Say what the run will take, and return the minutes that each part needs."""
    steps, seconds = run.config.train.steps, {}
    for name in ("slow", *METHODS):
        seconds[name] = seconds_per_step(lambda name=name: lesson(name).backward())
        run.meter.look()
    minutes = {name: x * steps * (5 if name == "slow" else 1) / 8 / 60 for name, x in seconds.items()}
    average, hours = 60 * sum(minutes.values()) / steps, run.config.run.max_hours
    print(f"Device: {run.device.type} | seed: {run.config.run.seed} | folder: {run.folder}")
    print(estimate_training(average, steps, hours, memory_gb=run.meter.peak_gb), flush=True)
    return minutes
```

The exam compares five worlds: the slow one, the slow one that simply takes fewer steps, and the three fast ones. For each world, we measure the speed, the quality, and the variety.

```python
class Exam:
    """The same starts and buttons for every world."""

    def __init__(self, config, device, count=64, starts=16, copies=8):
        world, still = config.world, np.zeros(6, np.int64)
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        actions = np.stack([clip.actions for clip in self.real])
        self.start = to_model(np.stack([clip.frames[:1] for clip in self.real]), device)
        self.hints = led_by(torch.as_tensor(actions, device=device))
        short = replace(world, frames=len(still))
        self.same = [make_clip(seed, world.features, short, still) for seed in range(starts)]
        first = np.repeat(np.stack([clip.frames[:1] for clip in self.same]), copies, axis=0)
        self.again, self.shape = to_model(first, device), (starts, copies)
        self.wait = led_by(torch.zeros(len(first), len(still), dtype=torch.long, device=device))

    def grade(self, make_world):
        """Returns the videos and the scores of a world."""
        torch.manual_seed(0)
        clips = to_frames(go_on(make_world(), self.start, len(self.real[0].frames), self.hints))
        videos = to_frames(go_on(make_world(), self.again, self.wait.shape[1], self.wait))
        scores = score_many(clips, self.real)
        scores = {name: scores[name] for name in ("shape", "motion", "action") if name in scores}
        scores |= variety(videos.reshape(*self.shape, *videos.shape[1:]), self.same)
        return clips, scores | {"frames_per_second": self.speed(make_world())}

    def speed(self, world, frames=20):
        """How many frames per second can one player get?"""
        start, hint = self.start[:1], self.hints[:1, 1:2]
        world.read(start, self.hints[:1, :1])
        for number in range(frames):
            if number == 5:  # the first frames are slower
                begin = time.perf_counter()
            new = world.draw(torch.randn_like(start[:, 0]), hint)
            world.read(new, hint)
            new.sum().item()  # wait for the result
        return (frames - 5) / (time.perf_counter() - begin)
```

`run_chapter` puts everything together. It also saves the slow world, and the one that has learned on its own outputs. So you can play in both.

```python
def run_chapter(argv):
    """Train a slow world and three fast ones, and compare them."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch14", device=device, resume=resume, data="practice-world-1")
    size, world, slow_steps = config.model, config.world, config.flow.steps
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    models, minutes = train(run, ShortcutDiT(*shape).to(device))
    worlds = {
        "slow": lambda: World(models["slow"], slow_steps),
        "hasty": lambda: FastWorld(models["slow"], FEW),  # simply fewer steps
        "teacher": lambda: FastWorld(models["teacher"], FEW),
        "own": lambda: FastWorld(models["own"], FEW),
        "shortcut": lambda: FastWorld(models["shortcut"], FEW, jump_draw),
    }
    exam, metrics = Exam(config, device), {}
    for name, make_world in worlds.items():
        if name not in models and name != "hasty":
            continue  # the time was over before this method began
        clips, scores = exam.grade(make_world)
        scores |= {"training_minutes": minutes[name]} if name in minutes else {}
        metrics |= {f"{name}_{key}": value for key, value in scores.items()}
        save_gif(run.samples / f"{name}.gif", grid(clips[:12], columns=4), world.fps)
        print(f"{name}:", {key: round(value, 2) for key, value in scores.items()}, flush=True)
    for name, draw in (("slow", "heun"), ("own", "quick")):
        if name in models:
            settings = asdict(config) | {"draw": draw}
            settings["flow"]["steps"] = slow_steps if draw == "heun" else FEW
            file = run.folder / f"{'slow' if name == 'slow' else 'fast'}.safetensors"
            save_checkpoint(file, models[name].state_dict(), settings, run.data)
            print(f"Play: uv run flowworld play {file}")
    run.finish(metrics)


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch14_few_steps/summary.py --config chapters/ch14_few_steps/configs/smoke.toml
```

The quick run trains for only a few steps. So its movies still show colored noise. That is normal. This run only shows that everything works.

Then start the long run with `laptop.toml`. When it is done, look at the movies in `runs/ch14/samples/`. These were the results on the reference laptop:

| World | Frames per second | `shape` | `action` | `variety` | `travel` | Training, in minutes |
|---|---|---|---|---|---|---|
| slow, 5 Heun steps | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| slow, but only 2 steps | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | no extra time |
| learned from a teacher | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| learned on own outputs | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |
| shortcut model | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured | not yet measured |

The three fast worlds also need the slow one first, so add its minutes. A shortcut model could start from zero instead. We start all three from the same model, because this is a fair comparison.

## 5. Milestone 4: play in real time

Your world is ready. This command opens it in your browser:

```bash
uv run flowworld play runs/ch14/fast.safetensors
```

Steer the white ball with the arrow keys. Next to the picture, you see two numbers:

- **Frames per second.** If the model is slower than the target, the world runs in slow motion, and the page says so.
- **Response delay.** This is the time from your key to the first picture that knows about it.

Now play in the slow world, with `runs/ch14/slow.safetensors`. Compare the time of the model for each frame. You have no trained model yet? Then `uv run flowworld play` opens the real Practice World.

## Break it on purpose

We forget the critic. The push is now "the guess of the teacher, minus the dot itself". This sounds reasonable: go where the teacher wants you to be.

**Predict first.** The teacher is perfect, and it alone decides. Where will the dots land?

```python
from flowworld.flow.few_step import guess
from flowworld.flow.paths import mix


def lazy_loss(student, critic):
    """The bug: nobody asks the critic."""
    fake = quick_draw(student, torch.randn(256, 2), steps=1)
    t = 0.02 + 0.96 * torch.rand(len(fake))
    with torch.no_grad():
        x_t, _ = mix(fake, torch.randn_like(fake), t)
        direction = guess(slow, x_t, t) - fake
    return -(fake * direction).sum(1).mean()


torch.manual_seed(1)
lazy = quick_draw(distill(lazy_loss), noise, steps=1)
print("good dots:", round(100 * check(lazy)[0]), "%")
print("all dots are close together:", (lazy.std(dim=0) < 0.2).all().item())

figure, axes = plt.subplots(1, 2, figsize=(6.2, 3.1), sharex=True, sharey=True)
for axis, result, name in zip(axes, (fast, lazy), ("with a critic", "without a critic"), strict=True):
    axis.scatter(*result[:800].T, s=4)
    axis.set(title=name, xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), aspect="equal")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
good dots: 0 %
all dots are close together: True
```

![Two charts with dots. With a critic, the student makes six spots on a ring. Without a critic, all dots lie in one small cloud in the middle](media/lazy.png)

**The student has lost all its variety.** A very noisy dot could come from any of the six spots. So the teacher guesses the average, which is the middle. Every dot is pulled there, and nobody pushes back. With a critic, this cannot happen. When too many dots lie in the middle, the critic guesses the middle, too. The two answers cancel out.

**In a world, this looks different.** The average of "to the left" and "to the right" is "stay where you are". So the free object nearly stops moving, or it always takes the same way. Each single picture can still look good. The `shape` and `action` scores can stay high, and the loss tells you nothing at all.

**How to detect it:** draw many videos from the same first picture. Look at `variety` and `travel`, and not only at the quality.

**How to fix it:** ask the critic, and let it learn in every step.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| All videos from one picture are the same | The critic is missing, or too slow to follow the student | Let the critic learn more often than the student |
| The free object fades or stands still in the second frame | Too few steps for an open question | Use more steps for the first new frames, or train a fast student |
| The student gets worse after a while | The learning rate is too high, or the optimizer has momentum | Use a lower rate, and `betas=(0.0, 0.99)` |
| The fast world looks like the slow one, with the same mistakes | A student cannot be better than its teacher | Train the slow world longer first |
| The demo is still slow | The time goes into remembering the frame, or into the browser | Look at the time of the model on the page, and count the questions for each frame |

## In real models

[Self Forcing](https://github.com/guandeh17/Self-Forcing) makes large video models fast in this way. Look at `_compute_kl_grad` in its file [dmd.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/dmd.py).

- **The same:** the student makes its own past. A noisy copy goes to the teacher and to the critic, and the difference of their guesses moves the student.
- **Different:** its teacher looks at the whole video at once, and ours at one frame after its past. It also divides the push by its usual size, so that all videos count about the same.

The code of [shortcut models](https://github.com/kvfrans/shortcut-models) uses the same average of two half jumps. It has more sizes, down to 1/128 of the way.

## Scale-up path

- **10 times larger:** the three models need three times the memory. Then teams train the student and the critic in turns, and give the critic several steps for each step of the student.
- **100 times larger:** the teacher can be a much larger model than the student. In a long video, the student also learns only a few seconds at a time.

## Recap

- One step leads to the average of all good answers. If there is only one good answer, this is all you need.
- A student learns from the difference between its teacher and a critic, which knows the student's own results.
- The student can learn on its own outputs, because a teacher can judge any past.
- A shortcut model needs no teacher. It learns that one large jump equals two half jumps.
- Always measure variety. A fast model can make good pictures, but always the same video.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** A slow model draws good videos with 20 steps. With one step, a ball that could go left or right stands still, and looks like a ghost. Why?

- A. One step is too short to reach the end of the picture
- B. The first arrow points to the average of all good answers, and the average lies in the middle
- C. The model has forgotten how balls move

<details>
<summary>Show the answer</summary>

**B.** At the start, there is only noise, so the model cannot know which way it will be. Its best guess is the average.

</details>

**Question 2.** The student makes 80% of its dots at the left spot. The teacher uses the left and the right spot equally often. Where does the push of a dot in the middle point?

- A. To the right, because the critic expects the dot more to the left than the teacher does
- B. To the left, because most dots are there
- C. Nowhere, because the dot is in the middle

<details>
<summary>Show the answer</summary>

**A.** The push is the teacher's guess minus the critic's guess: 0 - (-0.6) = +0.6.

</details>

**Question 3.** In chapter 13, a free video of the model was a problem in the training. Why is it no problem for the student here?

- A. The student makes no mistakes
- B. The student is faster
- C. The teacher can judge the next frame after any past, so no real frame is needed

<details>
<summary>Show the answer</summary>

**C.** A real clip fits only its own past. A teacher knows good next frames for every past that is not too strange.

</details>

**Question 4.** A shortcut model makes two half jumps of the size 1/4. The first arrow is 6, and the second one is 2. What is the right arrow for one jump of the size 1/2?

- A. 8
- B. 4
- C. 2

<details>
<summary>Show the answer</summary>

**B.** The way is 1/4 x 6 + 1/4 x 2 = 2. One jump of the size 1/2 needs the arrow 4 for this, the average of both.

</details>

**Question 5.** A fast world has high scores for shape and action. What should you still check?

- A. If many videos from the same first picture differ from each other
- B. If the loss of the student is close to zero
- C. Nothing. High scores are enough

<details>
<summary>Show the answer</summary>

**A.** A model that has lost its variety makes good pictures, but always the same video. The loss does not show it.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): more ways to make few-step models, such as MeanFlow.
- [Autoregressive video and world models](../../docs/resources.md#8-autoregressive-video-and-world-models): from self forcing to real-time worlds.
- [Evaluation](../../docs/resources.md#13-evaluation): how others measure quality and variety.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
