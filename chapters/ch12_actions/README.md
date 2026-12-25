<!-- Generated from main.py. Edit that file instead. -->

# Chapter 12: Press a button

**In one sentence:** We give each frame its own button and its own amount of noise, and get a small world that you can steer.

**Everyday analogy:** You drive a toy car with a remote control. You press a button, and a moment later the car turns. If the signal comes too late, you cannot drive, even if the car looks perfect.

## What you will make

![Diagram: a button and the flow time are added to one list of numbers. The list goes into the video model, together with the new noisy frame and the past. The next frame comes out, and joins the past](media/overview.png)

This is milestone 3. At the end, you play in your terminal, and save your game as a small movie to share.

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | connect buttons with the right frames, train on noisy pasts, practice the moments that decide, and measure if a world obeys |
| **You need** | the model that makes one frame after the other (chapter 11) |
| **You do not need** | a real game. Our player presses random buttons |
| **Last checked** | 2026-12-25 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | your world that you can steer | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch12_actions/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** We connect buttons and frames (1). Then we practice the moments that decide (2), and learn from noisy pasts (3). Then we play (4). At the end comes the long run (5).

## 1. Which button belongs to which frame?

**The idea.** In our world, you control a white ball. There are five **actions**: none, up, down, left, and right. The world counts them from 0 to 4.

You see frame 3 and press "up". What does your button change? Not frame 3, because you already see it. It changes **frame 4**. So we give each frame the button that was pressed just **before** it.

**By hand.** A player presses these buttons:

| | frame 0 | frame 1 | frame 2 | frame 3 |
|---|---|---|---|---|
| **pressed while you see this frame** | up | up | right | none |
| **this frame was made by** | nobody knows | up | up | right |

The second row is the first row, moved one step to the right. For frame 0, nobody knows the button. So "nobody knows" gets its own number, 5.

```python
import torch
from torch import nn

from flowworld.flow.rollout import World
from flowworld.models.causal_dit import CausalDiT

UNKNOWN = 5  # nobody knows which button was pressed


def led_by(actions):
    """Which button made each frame? `actions` [B, T] were pressed while seeing each frame."""
    first = torch.full_like(actions[:, :1], UNKNOWN)
    return torch.cat([first, actions[:, :-1]], dim=1)
```

**The test.** These are the four buttons from the table: up is 1, right is 4, and none is 0.

```python
print(led_by(torch.tensor([[1, 1, 4, 0]])))
```

**Expected output:** `tensor([[5, 1, 1, 4]])`

**Into the model.** A button is one fact about a whole frame, like the flow time. Chapter 10 has a simple way for such facts: we turn the button into a list of numbers, and **add** it to the numbers of the flow time. The sum sets the scale, shift, and gate of each block.

```python
class ActionDiT(CausalDiT):
    """The causal video model of chapter 11, with a button for each frame."""

    def __init__(self, width=192, *size, buttons=5, **options):
        super().__init__(width, *size, **options)
        self.button = nn.Embedding(buttons + 1, width)  # the last one means "nobody knows"
        nn.init.normal_(self.button.weight, std=0.02)  # start small, next to the flow time

    def describe(self, t, hints=None):
        """One list of numbers per frame. `hints` [B, T] are the buttons that made the frames."""
        if hints is None:
            hints = torch.full(t.shape, UNKNOWN, device=t.device)
        return super().describe(t) + self.button(hints)
```

**The test.** We do the test of chapter 11 again, now with a button. We change the button of frame 5. The frames before it must not care.

```python
def wake_up(model):
    """Fill the layers that start at 0, so that every part of a new model has an effect."""
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            nn.init.normal_(weights, std=0.02)
    return model


torch.manual_seed(0)
model = wake_up(ActionDiT(width=48, depth=4, heads=4, window=8, size=16))
clip, t, buttons = torch.randn(1, 8, 3, 16, 16), torch.rand(1, 8), torch.randint(5, (1, 8))
other = buttons.clone()
other[:, 5] = (buttons[:, 5] + 1) % 5  # another button
with torch.no_grad():
    change = (model(clip, t, hints=buttons) - model(clip, t, hints=other)).abs()
print("frames that changed:", change.amax((0, 2, 3, 4)).nonzero().flatten().tolist())
```

**Expected output:** `frames that changed: [5, 6, 7]`

## 2. Practice the early moments

**The idea.** A frame starts as pure noise and gets clear step by step. When does the model decide where your ball goes? Very early. After the first few steps, you can already see the ball through the noise. From then on, the model only makes it sharper, and it does not need your button anymore.

So a button only matters in the **early moments**, close to pure noise. But the logit-normal times of chapter 02 mostly practice the middle. A model can then get a good loss and still ignore you.

The larger the picture, the worse this gets. Many pixels together show the ball even through strong noise. Think of a crowd that whispers the same word: the more people whisper, the easier you understand it.

We pull all flow times toward the noise. With the strength s, a flow time t becomes

t / (t + s · (1 − t))

**By hand.** With s = 3, the middle 0.5 becomes 0.5 / (0.5 + 3 · 0.5) = 0.5 / 2 = 0.25. The ends stay where they are: 0 becomes 0, and 1 becomes 1 / (1 + 0) = 1.

```python
import torch

from flowworld.flow.paths import mix, pick_times


def early_times(shape, strength=3.0, times="logit-normal", device="cpu"):
    """Random flow times, pulled toward pure noise. With the strength 1, nothing changes."""
    t = pick_times(shape.numel(), times, device).view(shape)
    return t / (t + strength * (1 - t))
```

**The test.** How often do we practice the first 5% of the way?

```python
torch.manual_seed(0)
for strength in (1, 3):
    t = early_times(torch.Size([1_000_000]), strength)
    print(f"strength {strength}: {(t < 0.05).float().mean().item():.1%} of all practice")
```

**Expected output:**

```text
strength 1: 0.2% of all practice
strength 3: 3.2% of all practice
```

That is about 20 times as often. You will see in a moment what this changes.

## 3. Learn from noisy pasts

**The idea.** In chapter 11, every past was perfect, because it came from real clips. In a game, the model lives on its own frames, and these have small mistakes. Also, the model had to run twice in each training step: once to read, and once to draw.

**Diffusion Forcing** solves both with one trick. All frames of a clip stand in one row, and **each frame gets its own flow time**. The model improves all of them at once. Each frame looks back at frames that are sometimes nearly clean and sometimes nearly noise. So the model learns to use a past that is not perfect. And one run per step is enough.

**By hand.** One training clip, seen by frame 3:

| | frame 0 | frame 1 | frame 2 | frame 3 |
|---|---|---|---|---|
| **flow time** | 0.7 | 0.1 | 1 | 0.4 |
| **what frame 3 can use** | a slightly noisy frame | almost nothing | a finished frame | itself, half noise |

In the game, all past frames are finished. So we also finish some frames in the training: one of five gets the flow time 1. There is nothing left to draw in such a frame, so it does not count for the loss.

```python
def noisy_clips(clips, finished=0.2, strength=3.0, times="logit-normal"):
    """Give each frame of `clips` [B, T, C, H, W] its own flow time, and mix in the noise."""
    t = early_times(clips.shape[:2], strength, times, clips.device)
    t = torch.where(torch.rand_like(t) < finished, 1.0, t)  # some frames are finished
    frames = clips.flatten(0, 1)  # treat each frame as one example
    x_t, velocity = mix(frames, torch.randn_like(frames), t.flatten())
    return x_t.view_as(clips), velocity.view_as(clips), t


def noisy_past_loss(model, clips, hints=None, finished=0.2, strength=3.0, times="logit-normal"):
    """Diffusion Forcing: improve all frames at once. Each one looks back at noisy frames."""
    x_t, velocity, t = noisy_clips(clips, finished, strength, times)
    miss = (model(x_t, t, hints=hints) - velocity).square().mean((2, 3, 4))
    return miss[t < 1].mean()
```

**The test.** Let us look at one training clip.

```python
import matplotlib.pyplot as plt
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.batches import to_frames, to_model
from flowworld.world.clip import make_clip

world = WorldSettings(features=["actions"], frames=8)
clip = make_clip(1, world.features, world)
torch.manual_seed(3)
x_t, _, t = noisy_clips(to_model(clip.frames[None]))
figure, axes = plt.subplots(1, 8, figsize=(10, 1.6))
for axis, frame, moment in zip(axes, to_frames(x_t[0]), t[0], strict=True):
    axis.imshow(frame)
    axis.set(xticks=[], yticks=[], title=f"t = {moment:.2f}")
plt.tight_layout()
plt.show()
```

**Expected output:** a picture like this one.

![Eight frames in a row, each with its own flow time above it. The first and the last one have t = 1.00. They show a white ball and a red square. The others have flow times from 0.08 to 0.32, and are full of colored noise](media/noisy.png)

Look at the frames with 0.26 or more. You can already find the ball: it is a bright place in the noise. For a model, this is easy. So at 0.26, the most important decision has been made.

**Does it obey?** We need a tiny world that trains in seconds. So we build a piano with four keys. Whatever you press, that key lights up in the next frame. Nobody can guess it, so the model has to use the button.

We train the same model twice. Once with the normal flow times, and once with more early moments.

```python
from flowworld.flow.rollout import roll_out


def piano(count, size, frames=6):
    """Clips [B, T, C, H, W] of a piano, and the pressed keys [B, T]."""
    pressed = torch.randint(4, (count, frames))
    light = 2 * nn.functional.one_hot(pressed, 4).float() - 1
    light = torch.cat([-torch.ones(count, 1, 4), light[:, :-1]], dim=1)  # one frame later
    keys = light.repeat_interleave(size // 4, dim=-1)[:, :, None, None]
    return keys.expand(-1, -1, 3, size, -1), pressed


def practice(model, steps, make_batch, **options):
    """A short training. Returns the average loss of the last 20 steps."""
    optimizer, last = torch.optim.AdamW(model.parameters(), lr=3e-3), []
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        loss = noisy_past_loss(model, *make_batch(), **options)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last = [*last[-19:], loss.item()]
    return sum(last) / len(last)


def recital(model, size, count=64):
    """Play new songs. Returns the pressed keys, and the keys that light up one frame later."""
    clips, pressed = piano(count, size)
    made = roll_out(model, clips[:, :1], clips.shape[1], hints=led_by(pressed))
    brightness = made.mean((2, 3)).unflatten(-1, (4, -1)).mean(-1)
    return pressed[:, :-1], brightness[:, 1:].argmax(-1)
```

A model that ignores you still hits the right key in one of four cases, by luck. Remember this 0.25.

```python
def piano_batch():
    clips, pressed = piano(16, size=16)
    return clips, led_by(pressed)


shares = {}
for strength in (1, 3):
    torch.manual_seed(0)
    model = ActionDiT(width=64, depth=2, heads=4, window=8, size=16)
    practice(model, 200, piano_batch, strength=strength)
    pressed, played = recital(model, size=16)
    shares[strength] = (pressed == played).float().mean().item()
print("normal flow times: most keys are wrong:", shares[1] < 0.5)
print("more early moments: nearly all keys are right:", shares[3] > 0.95)
```

**Expected output:**

```text
normal flow times: most keys are wrong: True
more early moments: nearly all keys are right: True
```

Nothing else changed: the same model, the same number of steps, and the same data. With more steps, the first model learns the piano, too. It only wastes most of its practice.

How much this helps depends on the world. In our short tests with the world of this course, the model learned the buttons only a little earlier. The larger the pictures, the more it matters.

## 4. Play

**The idea.** A game is a rollout that waits for you. You press a button, the model draws one frame, reads it, and waits again. The class `World` from chapter 11 does all the work.

```python
ACTIONS = ("none", "up", "down", "left", "right")


class Game:
    """A world that you can steer."""

    def __init__(self, model, start, steps=5):
        """`start` [1, 1, C, H, W] is the first picture."""
        self.world, self.start = World(model, steps), start
        self.world.read(start)

    def press(self, button):
        """Draw the next frame [1, 1, C, H, W] after a button such as "up"."""
        hints = torch.full((1, 1), ACTIONS.index(button), device=self.start.device)
        frame = self.world.draw(torch.randn_like(self.start[:, 0]), hints)
        self.world.read(frame, hints)
        return frame
```

**Does it work?** A small model learns four clips by heart. They all start with the same picture, but in each one the player holds another button. Then we play from this one picture. Only the button can tell the model where to go.

```python
world = WorldSettings(size=16, frames=6, features=["actions"])
four = [make_clip(4, world.features, world, np.full(6, number)) for number in range(1, 5)]
clips = to_model(np.stack([clip.frames for clip in four]))
buttons = led_by(torch.as_tensor(np.stack([clip.actions for clip in four])))
torch.manual_seed(0)
model = ActionDiT(width=96, depth=4, heads=4, window=6, size=16)
practice(model, 300, lambda: (clips.repeat(4, 1, 1, 1, 1), buttons.repeat(4, 1)))

games = []
for button in ACTIONS[1:]:
    game = Game(model, clips[:1, :1])  # always the same picture
    games.append(torch.cat([game.start, *(game.press(button) for _ in range(5))], dim=1))
miss = (torch.cat(games)[:, None] - clips[None]).square().mean((2, 3, 4, 5))
print("each button leads to its own clip:", miss.argmin(1).tolist() == [0, 1, 2, 3])

figure, axes = plt.subplots(4, 1, figsize=(6, 4.4))
for axis, game, button in zip(axes, games, ACTIONS[1:], strict=True):
    axis.imshow(np.concatenate(list(to_frames(game[0])), axis=1))
    axis.set(xticks=[], yticks=[], ylabel=button)
plt.tight_layout()
plt.show()
```

**Expected output:** `each button leads to its own clip: True`

![Four rows with six frames each. All rows start with the same picture. The white ball goes up, down, left, or right, and the other object does the same in every row](media/four.png)

Look at the other object. It goes the same way in all four rows, because you do not control it.

## 5. The real run

**How we measure.** The world is ours, so we know what each button must do: it moves the white ball by 2 pixels. The `action` score is the share of steps that do this. Steps in which the ball cannot move freely do not count.

One number alone can fool us. A ball that stands still is right whenever nobody presses a button. So we also grade each video against the buttons of **another** video. A model that ignores you gets the same score for both.

First, all imports, and one function that builds the model from the settings.

```python
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint
from flowworld.core.config import ModelSettings, WorldSettings
from flowworld.core.device import pick_device
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, Game, led_by
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.loop import announce
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import action_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import beginning, make_clip
from flowworld.world.scores import score_many, score_over_time


def make_model(size, world):
    return ActionDiT(size.width, size.depth, size.heads, size.patch, world.frames, world.size)
```

The training loop is the one from chapter 11.

```python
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

The exam gives the model new starting pictures and new buttons. Again, the videos are three times as long as the training clips.

```python
class Exam:
    """The same starting pictures, buttons, and noise for every check."""

    def __init__(self, config, device, count=64):
        self.frames, self.steps = config.world.frames, config.flow.steps
        world = replace(config.world, frames=3 * self.frames)
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        self.start = to_model(np.stack([clip.frames[:1] for clip in self.real]), device)
        actions = np.stack([clip.actions for clip in self.real])
        self.hints = led_by(torch.as_tensor(actions, device=device))
        shape = (count, world.frames - 1, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def draw(self, model, frames, count=64):
        start, hints, noise = (x[:count] for x in (self.start, self.hints, self.noise))
        clips = roll_out(model, start, frames, self.steps, hints, noise[:, : frames - 1])
        return to_frames(clips)

    def grade(self, clips):
        """Scores for the first frames, for the last part, and for the wrong buttons."""
        first = [beginning(clip, self.frames) for clip in self.real[: len(clips)]]
        swapped = [replace(clip, actions=other.actions)
                   for clip, other in zip(first, [*first[1:], first[0]], strict=True)]  # fmt: skip
        scores = score_many(clips[:, : self.frames], first)
        wrong = score_many(clips[:, : self.frames], swapped)
        scores["action_of_another_clip"] = wrong["action"]
        if clips.shape[1] == 3 * self.frames:
            curves = score_over_time(clips, self.real, self.frames)
            scores |= {f"{name}_late": curves[name][2] for name in ("action", "shape", "motion")}
        return scores
```

`run_chapter` puts everything together.

```python
def run_chapter(argv):
    """Train a world that follows buttons, and check if it does."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch12", device=device, resume=resume, data="practice-world-1")
    world, model = config.world, make_model(config.model, config.world).to(device)
    exam = Exam(config, device)

    def make_loss():
        clips, actions = action_batch(config.train.batch, world, device)
        return noisy_past_loss(model, clips, led_by(actions), times=config.flow.time_sampling)

    def show(step, loss, model):
        clips = exam.draw(model, world.frames, count=12)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips, columns=4), world.fps)
        scores = exam.grade(clips)
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    model = train(run, model, make_loss, show)
    clips = exam.draw(model, 3 * world.frames)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    scores = exam.grade(clips)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")
    print(f"Play: uv run python chapters/ch12_actions/summary.py play {run.folder}")
```

**Your turn to play.** The last piece loads your model and draws each frame in the terminal, with colored spaces. You type letters and press Enter. `w`, `a`, `s`, and `d` mean up, left, down, and right. With `dddww`, you go three steps to the right and two up. Enter alone waits for one frame. At the end, `q` saves your game as a small movie.

```python
KEYS = {"w": "up", "a": "left", "s": "down", "d": "right", " ": "none"}


def paint(frame):
    """Draw a picture [H, W, 3] in the terminal. Each pixel becomes two colored spaces."""
    colors = 16 + (frame / 51).round().astype(int) @ [36, 6, 1]  # terminals know 216 colors
    for row in colors:
        print("".join(f"\033[48;5;{color}m  " for color in row) + "\033[0m")


def play(folder):
    """Steer the world of a finished run."""
    device, folder = pick_device(), Path(folder)
    weights, facts = load_checkpoint(folder / "checkpoints" / "last" / "model.safetensors")
    size, world = facts["settings"]["model"], WorldSettings(**facts["settings"]["world"])
    model = make_model(ModelSettings(**size), world).to(device)
    average = {name[8:]: x for name, x in weights.items() if name.startswith("average.")}
    model.load_state_dict(average)
    clip = make_clip(int(torch.randint(1000, ()).item()), world.features, world)
    game = Game(model, to_model(clip.frames[None, :1], device))
    frames = [clip.frames[0]]
    paint(frames[0])
    while "q" not in (typed := input("w a s d, then Enter. q ends the game: ") or " "):
        for letter in typed:
            frames.append(to_frames(game.press(KEYS.get(letter, "none")))[0, 0])
            paint(frames[-1])
    save_gif(folder / "samples" / "game.gif", grid(np.stack(frames)[None], columns=1), world.fps)
    print(f"Share your game: {folder / 'samples' / 'game.gif'}")


def main(argv=None):
    """Run the chapter from the command line, or play."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["play"]:
        return guarded(lambda: play(*argv[1:]))
    return guarded(lambda: run_chapter(argv))
```

Try both in a terminal, from the project folder:

```bash
uv run python chapters/ch12_actions/summary.py --config chapters/ch12_actions/configs/smoke.toml
uv run python chapters/ch12_actions/summary.py play runs/ch12
```

After the smoke run, you see only a dark blur, because the model had only a minute to learn. Then start the long run with `laptop.toml`, and play again.

On the reference laptop, the `action` score was not yet measured. Against the buttons of another video, it was not yet measured. The difference is what your buttons really do.

## Break it on purpose

We forget `led_by` in the training. Each frame now gets the button that was pressed while you **see** it, and not the one that **made** it. This is a shift by only one frame.

**Predict first.** Will the loss show it? And what will happen when you play?

```python
songs, losses = [], []
for forget in (False, True):
    torch.manual_seed(1)
    model = ActionDiT(width=64, depth=4, heads=4, window=8, size=8)

    def batch(forget=forget):
        clips, pressed = piano(16, size=8)
        return clips, pressed if forget else led_by(pressed)

    losses.append(practice(model, 600, batch))
    songs.append(recital(model, size=8))
for name, (pressed, played) in zip(("correct", "shifted"), songs, strict=True):
    right = (pressed == played).float().mean().item()
    late = (pressed[:, :-1] == played[:, 1:]).float().mean().item()
    print(f"{name}: right key at once: {right > 0.9}, right key one frame late: {late > 0.9}")
print("both losses are small:", max(losses) < 0.05)

rows = [songs[0][0][0], songs[0][1][0], songs[1][0][0], songs[1][1][0]]
names = ["pressed", "correct model", "pressed", "shifted model"]
figure, axes = plt.subplots(4, 1, figsize=(6, 4))
for axis, keys, name in zip(axes, rows, names, strict=True):
    axis.imshow(nn.functional.one_hot(keys, 4).T, cmap="gray", aspect="auto")
    axis.set(xticks=[], yticks=[])
    axis.set_ylabel(name, rotation=0, ha="right", va="center")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
correct: right key at once: True, right key one frame late: False
shifted: right key at once: False, right key one frame late: True
both losses are small: True
```

![Four grids. Each column is one frame, and each row is one of the four keys. The keys of the correct model match the pressed keys. The keys of the shifted model are the pressed keys, moved one column to the right](media/late.png)

**The model found a way around our mistake.** It learned: "The button of the frame before tells me what to draw now." In the training, this was true, so the loss is small. But when you play, every answer comes one frame late.

In our real world, this bug hides even better. A player holds each button for a few frames. So the late button is often the right one, and the videos look fine. In a game with 10 frames per second, you only feel that the world is slow.

**How to detect it:** measure, do not look. Compare the steps of the ball with the buttons, and also with the buttons of one frame earlier. The second score must not be the better one. Exercise 2 builds this check.

**How to fix it:** write down for every dataset: "Action t happens between frame t and frame t + 1." Then test it with one real clip, before any training.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Good videos, but the buttons do nothing | The early moments are too rare, or the buttons never reach the model | Compare the `action` score with the one for other buttons. Try a larger strength |
| The world answers one frame late | Buttons and frames are shifted by one | Use `led_by`, and test with a clip where a button changes only once |
| The world obeys at first, and gets worse later | The model lives on its own frames | Chapter 13 works on this |
| The loss is not a number | All frames of a batch were finished, so nothing counts | Use a smaller `finished`, or a larger batch |
| Strange signs instead of colors in the terminal | Your terminal does not know these colors | Use another terminal, or open `movie.gif` |

## In real models

The [Diffusion Forcing Transformer](https://github.com/kwsong0113/diffusion-forcing-transformer) comes from the authors of the idea. It also learns Minecraft videos with actions. Look at its model [dit3d.py](https://github.com/kwsong0113/diffusion-forcing-transformer/blob/main/algorithms/dfot/backbones/dit/dit3d.py), and at the function `_get_training_noise_levels` in [dfot_video.py](https://github.com/kwsong0113/diffusion-forcing-transformer/blob/main/algorithms/dfot/dfot_video.py).

- **The same:** each frame has its own noise level. The numbers of the action are added to the numbers of the noise level.
- **Different:** in this model, a frame may also look at later frames. It is made for videos whose actions are all known before.

Large models also practice more early moments. The file [scheduler.py](https://github.com/guandeh17/Self-Forcing/blob/main/utils/scheduler.py) of Self Forcing calls it `shift`. It is our formula, but it counts the noise instead of the data.

## Scale-up path

- **10 times larger:** real players press several keys at once and move a mouse. Replace the table of buttons with a small network that reads all of them.
- **100 times larger:** you need videos of real games in which every button is recorded. Check first that buttons and frames fit together. Nobody can repair this after the training.

## Recap

- A button belongs to the next frame, not to the frame that you see.
- One fact per frame, such as a button, can be added to the flow time.
- The early moments decide where things go, so we practice them more often.
- Diffusion Forcing gives each frame its own flow time, so the model learns to use an imperfect past.
- Compare the score with the score for wrong buttons. Only the difference proves control.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** You see frame 7 and press "left". Which frame gets this button?

- A. Frame 7
- B. Frame 8
- C. All frames from 7 on

<details>
<summary>Show the answer</summary>

**B.** Frame 7 is finished. Your button changes what comes next.

</details>

**Question 2.** Your world makes beautiful videos, but it ignores the buttons. The loss is good. What is a likely reason?

- A. The model practices the moments close to pure noise too rarely
- B. The model has too many layers
- C. The videos are too short

<details>
<summary>Show the answer</summary>

**A.** The place of the ball is decided early. Later, the model can already see it, and does not need the button.

</details>

**Question 3.** What is special about Diffusion Forcing?

- A. It uses less noise than other methods
- B. It trains only on finished frames
- C. Each frame of a clip gets its own flow time

<details>
<summary>Show the answer</summary>

**C.** So the model sees pasts of every quality, and all frames can be trained at once.

</details>

**Question 4.** A model gets an `action` score of 0.5. Against the buttons of another video, it also gets 0.5. What do you know?

- A. It follows half of the buttons
- B. It does not follow the buttons at all
- C. It answers one frame late

<details>
<summary>Show the answer</summary>

**B.** The right buttons give no better score than wrong ones. So the buttons change nothing.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Autoregressive video and world models](../../docs/resources.md#8-autoregressive-video-and-world-models): Diffusion Forcing, and open worlds that you can study.
- [Flow matching](../../docs/resources.md#5-flow-matching): more about the choice of flow times.
- [Data](../../docs/resources.md#12-data): videos with recorded actions.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
