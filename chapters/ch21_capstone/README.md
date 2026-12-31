<!-- Generated from main.py. Edit that file instead. -->

# Chapter 21: Capstone, the whole world in one command

**In one sentence:** We join the playable world and the sound into one fast model, and then one command builds everything from zero.

**Everyday analogy:** So far, you have built the engine, the wheels, and the horn of a car, each on its own table. Now you put them together and drive. A checklist makes sure that no old part is left in the car.

## What you will make

![Diagram: seven stages in a row. Data and compress prepare the clips. Base, world, sound, and fast train one model, each from the result of the stage before. Score tests the finished model and writes the report card](media/overview.png)

At the end, you have a world of your own: you press a key, the ball moves, and you hear it when it hits something. And you have a **report card** that says how good and how fast it is.

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | give a playable world its sound, make picture and sound fast together, and run a long project in stages that can stop and go on |
| **You need** | the world with buttons and memory (chapters 12 and 13), fast worlds (chapter 14), and linked streams (chapter 16) |
| **You do not need** | any trained model from the earlier chapters. The command trains all parts itself |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | trains only the joined model, for a very short time | not yet measured | not yet measured | none |

The capstone itself is a separate command. Section 6 shows its sizes.

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch21_capstone/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First, we decide which sound belongs to which frame (1). Then we join both models (2), train them (3), and play with sound (4). After that, we make picture and sound fast together (5). At the end, one command does all of it, from the first clip to the report card (6).

## 1. Which sound belongs to a frame?

**The idea.** In chapter 16, we made whole clips. Now somebody plays, so we make one frame and its sound at a time. A frame is a moment, but its sound lasts 100 ms. Which 100 ms do we take: those **before** the frame, or those **after** it?

**By hand.** You see frame 4, and press "left". The ball flies toward the wall, and hits it in the middle of the way. Then frame 5 appears.

| We give frame 4 the sound ... | What must the model know? | Does it know that? |
|---|---|---|
| after it, from 0.4 to 0.5 s | which button you will press next | no, this is still in the future |

| We give frame 5 the sound ... | What must the model know? | Does it know that? |
|---|---|---|
| before it, from 0.4 to 0.5 s | which button has led to frame 5 | yes |

So each frame gets the **sound of the step** that led to it. In code, this is only a small shift. We put 100 ms of silence in front of the sound, and then cut it into pieces as before.

```python
import torch
from torch import nn

from flowworld.flow.few_step import quick_draw
from flowworld.flow.paths import mix
from flowworld.models.actions import ActionDiT
from flowworld.models.causal_dit import Past
from flowworld.models.joint_dit import Link
from flowworld.models.video_dit import Turner
from flowworld.train.diffusion_forcing import early_times

STEP = 1600  # numbers of sound between two frames
TONES = 4  # sound tokens for each frame


def sound_of_steps(autoencoder, sound):
    """Sound [B, samples] to tokens [B, T, 4, 8]. Those of frame t end at the moment of frame t."""
    silence = torch.zeros_like(sound[:, :STEP])  # nothing happened before the first frame
    shifted = torch.cat([silence, sound[:, :-STEP]], dim=1)
    return autoencoder.encode(shifted).unflatten(1, (-1, TONES))


def hear_steps(autoencoder, tones):
    """The way back: the sound [B, samples] of a clip. After the last frame, there is silence."""
    sound = autoencoder.decode(tones.flatten(1, 2))
    return torch.cat([sound[:, STEP:], torch.zeros_like(sound[:, :STEP])], dim=1)
```

**The test.** We take a clip of our world, and look for the first impact. Its tone must sit in the tokens of the first frame **after** the impact.

```python
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.clip import make_clip


class Loudest:
    """Stands in for the autoencoder: each token is the loudest number of its 25 ms."""

    def encode(self, sound):
        return sound.abs().unflatten(1, (-1, 400)).amax(2)[..., None].expand(-1, -1, 8)


features = ["collisions", "hiding", "actions", "sound"]
clip = make_clip(36, features, WorldSettings(features=features))
tones = sound_of_steps(Loudest(), torch.as_tensor(clip.audio)[None])
first = clip.impacts[0]["time_s"]
print("tokens:", list(tones.shape))
print(f"the first impact is at {first:.2f} s, so frame {int(np.ceil(first * 10))} is the next one")
print("the first frame with sound:", (tones[0].amax((1, 2)) > 0.05).nonzero()[0].item())
```

**Expected output:**

```text
tokens: [1, 16, 4, 8]
the first impact is at 0.33 s, so frame 4 is the next one
the first frame with sound: 4
```

## 2. One model that you can steer and hear

**The idea.** The world model of chapter 12 draws frames, one after the other. It has a mask, so it never sees the future. It has notes, so it never reads a frame twice. And it knows the buttons. Our sound needs exactly the same three things. So we take the **same class a second time**, only smaller. For it, the sound of a step is a tiny picture with 4 patches.

Between the two models, we put the links of chapter 16. But who may look at whom? We keep it as simple as possible: **a link connects only the picture and the sound of the same frame**. This is enough, because each picture token already knows the past from its own notes. And it is safe: where only one frame is in a row, nothing can leak from a later one.

**By hand.** One frame has 64 picture tokens and 4 sound tokens.

| Who asks? | Whom? | How many pairs? |
|---|---|---|
| 64 picture tokens | each other, in the same frame | 64 × 64 = 4,096 |
| 4 sound tokens | each other, in the same frame | 4 × 4 = 16 |
| 4 sound tokens | the 64 picture tokens of the same frame | 256 |
| 64 picture tokens | the 4 sound tokens of the same frame | 256 |

So the links add only a little work. That is good for a world that must answer in real time.

```python
class WorldWithSound(ActionDiT):
    """The world model of chapter 12, linked to a small second one that makes the sound."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, window=16, size=32, sound_width=96,
                 rule=None, **options):  # fmt: skip
        super().__init__(width, depth, heads, patch, window, size, rule=rule, **options)
        self.sound = ActionDiT(sound_width, depth, 4, 1, window, 2, channels=8, rule=rule,
                               first_guess=0.0)  # fmt: skip
        moments = torch.arange(TONES) + 0.5  # in ticks of 1/40 s. The picture comes at tick 4
        self.sound.turn_space = Turner(moments[:, None], sound_width // 4)
        now = torch.full(((size // patch) ** 2,), float(TONES))
        see = [Link(sound_width, width, 4, moments, now) for _ in range(depth)]
        hear = [Link(width, sound_width, heads, now, moments) for _ in range(depth)]
        self.see, self.hear = nn.ModuleList(see), nn.ModuleList(hear)

    def forward(self, x_t, sound_t, t, past=None, first=None, keep=False, hints=None):
        """Frames [B, T, C, H, W] and their sound [B, T, 4, 8]. Without sound, give `None`."""
        self.tones = self.moment = None
        if sound_t is not None:
            self.tones = self.sound.enter(sound_t) + self.sound.places
            self.moment = self.sound.describe(t, hints)
        picture = super().forward(x_t, t, past, first, keep, hints)
        tones, self.tones, self.moment = self.tones, None, None  # keep nothing after the work
        return picture, None if tones is None else self.sound.leave(self.sound.norm(tones))

    def one_block(self, number, block, x, condition):
        x = super().one_block(number, block, x, condition)
        if self.tones is None:
            return x
        self.sound.numbers, self.sound.past = self.numbers, self.past  # the same frames and notes
        tones = self.sound.one_block(number, self.sound.blocks[number], self.tones, self.moment)
        frame, tone = x.flatten(0, 1), tones.flatten(0, 1)  # one frame per row
        self.tones = tones + self.see[number](tone, frame).view_as(tones)
        return x + self.hear[number](frame, tone).view_as(x)
```

**The first test.** With the sound switched off, we must get exactly the world model of chapter 13. Also with sound, new links change nothing.

```python
from flowworld.models.actions import ActionDiT
from flowworld.models.memory import KeyFrames

torch.manual_seed(0)
world_alone = ActionDiT(rule=KeyFrames())
torch.nn.init.normal_(world_alone.leave.weight, std=0.02)  # a new model answers only zeros
joined = WorldWithSound(rule=KeyFrames())
new = joined.load_state_dict(world_alone.state_dict(), strict=False).missing_keys
print("only sound parts are new:", {name.split(".")[0] for name in new} == {"sound", "see", "hear"})

frames, tones, t = torch.randn(2, 16, 3, 32, 32), torch.randn(2, 16, 4, 8), torch.rand(2, 16)
buttons = torch.randint(5, (2, 16))
with torch.no_grad():
    expected = world_alone(frames, t, hints=buttons)
    silent, _ = joined(frames, None, t, hints=buttons)
    loud, _ = joined(frames, tones, t, hints=buttons)
print("sound off, the same picture:", torch.equal(silent, expected))
print("new links, the same picture:", torch.allclose(loud, expected, atol=1e-5))
for name, model in (("world alone", world_alone), ("with sound", joined)):
    print(f"{name}: {sum(weights.numel() for weights in model.parameters()) / 1e6:.1f} million weights")
```

**Expected output:**

```text
only sound parts are new: True
sound off, the same picture: True
new links, the same picture: True
world alone: 4.1 million weights
with sound: 6.1 million weights
```

**The second test** is the most important one in every causal model. We change frame 9 and its sound. Which answers change? In a new model, many weights are exactly zero, so its blocks and links do nothing yet. To see their effect, we first give all of these weights some random size.

```python
torch.manual_seed(1)
for weights in joined.parameters():
    if not weights.any():
        torch.nn.init.normal_(weights, std=0.1)
other_frames, other_tones = frames.clone(), tones.clone()
other_frames[:, 9] += 1
other_tones[:, 9] += 1


def frames_that_differ(one, other):
    return (one - other).flatten(2).abs().amax((0, 2)).gt(1e-6).nonzero().flatten().tolist()


with torch.no_grad():
    seen, heard = joined(frames, tones, t, hints=buttons)
    seen_2, heard_2 = joined(other_frames, tones, t, hints=buttons)
    seen_3, heard_3 = joined(frames, other_tones, t, hints=buttons)
print("another picture 9 changes the sound of frames", frames_that_differ(heard, heard_2))
print("another sound 9 changes the pictures", frames_that_differ(seen, seen_3))
```

**Expected output:**

```text
another picture 9 changes the sound of frames [9, 10, 11, 12, 13, 14, 15]
another sound 9 changes the pictures [9, 10, 11, 12, 13, 14, 15]
```

Picture and sound hear each other, and nothing before frame 9 has changed.

## 3. Train picture and sound

**The idea.** We use the training of chapter 12, called Diffusion Forcing. Each frame gets its own flow time, and some frames are already finished. The sound of a frame gets **the same flow time as its picture**. So both become clear together, as in chapter 16.

```python
def both_loss(model, frames, tones, hints, finished=0.2, strength=3.0, times="logit-normal"):
    """Diffusion Forcing for frames [B, T, C, H, W] and their sound [B, T, 4, 8]: two losses."""
    t = early_times(frames.shape[:2], strength, times, frames.device)
    t = torch.where(torch.rand_like(t) < finished, 1.0, t)  # some frames are finished
    noisy, ways = [], []
    for clean in (frames, tones):
        x_t, way = mix(clean.flatten(0, 1), torch.randn_like(clean.flatten(0, 1)), t.flatten())
        noisy.append(x_t.view_as(clean))
        ways.append(way.view_as(clean))
    answers = model(*noisy, t, hints=hints)
    misses = [(a - way).square().flatten(2).mean(2) for a, way in zip(answers, ways, strict=True)]
    return tuple(miss[t < 1].mean() for miss in misses)
```

**A tiny task.** We want to see quickly if everything works together. So we make the smallest world that needs all parts: a lamp. After the button "up", it shines for one frame, and we hear a beep. The lamp chooses its color itself: red with a high beep, or blue with a low one. With any other button, it is dark and quiet.

```python
def lamp(count, frames=4):
    """Tiny clips, their sound, and the button that led to each frame."""
    hints, red = torch.randint(5, (count, frames)), torch.rand(count, frames) < 0.5
    clips, tones = -torch.ones(count, frames, 3, 8, 8), torch.zeros(count, frames, 4, 8)
    for color, one, beep in ((0, red, 1.0), (2, ~red, -1.0)):
        shines = (hints == 1) & one
        clips[:, :, color][shines] = 1
        tones[shines] = beep
    return clips, tones, hints


def practice(model, steps=500, lr=3e-3):
    """Train the slow model on lamps."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        picture, sound = both_loss(model, *lamp(32))
        optimizer.zero_grad()
        (picture + sound).backward()
        optimizer.step()
    return model


torch.manual_seed(0)
TINY = {"width": 48, "depth": 2, "heads": 4, "window": 4, "size": 8, "sound_width": 48}
slow = practice(WorldWithSound(**TINY)).requires_grad_(False)
print("trained:", sum(weights.numel() for weights in slow.parameters()), "weights")
```

**Expected output:** `trained: 226136 weights`

## 4. Play, with sound

**The idea.** `LoudWorld` is the `World` of chapter 11 with sound. `read` puts a finished frame and its sound into the notes. `draw` makes the next frame and its sound from noise.

Our methods to draw, such as `quick_draw` from chapter 14, know only one list of numbers. So we use the trick of chapter 16: we glue picture and sound into one long row, and cut it again inside.

```python
def glue(frames, tones):
    """Frames [N, C, H, W] and their sound [N, 4, 8] as one row of numbers per frame."""
    return torch.cat([frames.flatten(1), tones.flatten(1)], dim=1)


def cut(both, shape):
    """The way back. `shape` is [C, H, W]."""
    size = shape[0] * shape[1] * shape[2]
    return both[:, :size].unflatten(1, shape), both[:, size:].unflatten(1, (TONES, 8))


class LoudWorld:
    """A world that goes on, one frame and its sound at a time."""

    def __init__(self, model, steps=2, method=quick_draw, limit=1.0):
        """No pixel may leave the range from `-limit` to `limit`. Latents need `limit=None`."""
        self.model, self.steps, self.method, self.limit = model, steps, method, limit
        self.past = Past()

    @torch.no_grad()
    def read(self, frames, tones, hints=None):
        """Remember finished frames [B, T, C, H, W] and their sound [B, T, 4, 8]."""
        finished = torch.ones(frames.shape[:2], device=frames.device)
        self.model(frames, tones, finished, self.past, keep=True, hints=hints)

    @torch.no_grad()
    def draw(self, noise, shape, hints=None):
        """Turn one row of noise per player into the next frame and its sound."""

        def velocity(both, t):
            frame, tone = cut(both, shape)
            answer = self.model(frame[:, None], tone[:, None], t[:, None], self.past, hints=hints)
            return glue(answer[0][:, 0], answer[1][:, 0])

        frame, tone = cut(self.method(velocity, noise, self.steps), shape)
        if self.limit:
            frame = frame.clamp(-self.limit, self.limit)
        return frame[:, None], tone[:, None]
```

To make a whole video, we repeat both: draw a frame, read it, draw the next one.

```python
def go_on_loud(world, frames, tones, count, hints):
    """Continue the clips and their sound in a new world, until there are `count` frames."""
    given, shape = frames.shape[1], frames.shape[2:]
    world.read(frames, tones, hints[:, :given])
    for number in range(given, count):
        noise = glue(torch.randn_like(frames[:, 0]), torch.randn_like(tones[:, 0]))
        frame, tone = world.draw(noise, shape, hints[:, number : number + 1])
        frames, tones = torch.cat([frames, frame], dim=1), torch.cat([tones, tone], dim=1)
        if number + 1 < count:
            world.read(frame, tone, hints[:, number : number + 1])
    return frames, tones
```

**The test.** We press "up" three times in 300 games. How often is the lamp clearly red or blue, with the right beep? We ask the slow model with 8 careful steps, and then with only 2 quick ones.

**Predict first.** Remember chapter 14: what does a model draw when it has little time, and two good answers?

```python
from flowworld.flow.samplers import generate


def good_lamps(world, games=300):
    """The share of frames with a clear color and the beep that belongs to it."""
    torch.manual_seed(1)
    clips, tones, hints = lamp(games)
    hints[:, 1:] = 1  # always press "up"
    clips, tones = go_on_loud(world, clips[:, :1], tones[:, :1], 4, hints)
    red, blue = clips[:, 1:, 0].mean((2, 3)), clips[:, 1:, 2].mean((2, 3))
    beep = tones[:, 1:].mean((2, 3))
    clear = ((red - blue).abs() > 1.4) & (beep.abs() > 0.7)
    return (clear & ((red > blue) == (beep > 0))).float().mean().item()


patient, hasty = good_lamps(LoudWorld(slow, 8, generate)), good_lamps(LoudWorld(slow, 2))
print("8 careful steps, most lamps are good:", patient > 0.7)
print("2 quick steps, much worse:", hasty < patient - 0.3)
```

**Expected output:**

```text
8 careful steps, most lamps are good: True
2 quick steps, much worse: True
```

One small model now follows a button, draws a picture, and makes the sound that fits. But it needs time. With 2 steps, many lamps are purple, with a beep somewhere in the middle. This is the average of both answers.

## 5. Make both fast together

**The idea.** In chapter 14, a student learned on its own videos, with a slow teacher and a critic. We do the same for picture and sound at once. The teacher now judges the **pair**. A red lamp with a low beep is not a good answer, even if each of them alone is fine.

Only one thing is new. A frame has 3,072 numbers, and its sound has 32. In one common average, the sound would count for only 1%. So we take the average of each kind first, and then add both.

```python
import torch

from flowworld.flow.few_step import quick_draw
from flowworld.flow.paths import mix, pick_times
from flowworld.models.causal_dit import Past
from flowworld.models.world_with_sound import cut, glue
from flowworld.train.distill import push

SOUND = 32  # numbers of sound at the end of each row


def after_both(model, frames, tones, hints):
    """Read clips and their sound as the past. Returns a model that draws all later frames at once.

    As in chapter 14, each frame is one example. A row holds the frame, and then its sound.
    """
    past, group = Past(), (len(frames), frames.shape[1] - 1)
    finished = torch.ones(frames.shape[:2], device=frames.device)
    model(frames, tones, finished, past, keep=True, hints=hints)

    def velocity(both, t):
        parts = [part.unflatten(0, group) for part in (*cut(both, frames.shape[2:]), t)]
        answer = model(*parts, past, first=1, hints=hints[:, 1:])
        return glue(*(part.flatten(0, 1) for part in answer))

    return velocity
```

The loss itself is the one of chapter 14. `even` is the new part.

```python
def even(numbers):
    """The average for the picture, plus the average for the sound. So both count the same."""
    return numbers[:, :-SOUND].mean() + numbers[:, -SOUND:].mean()


def joint_distill_loss(student, teacher, critic, noise, steps=2, times="logit-normal"):
    """One lesson for the student and one for the critic, for picture and sound together."""
    stop = int(torch.randint(1, steps + 1, ()))  # each step of the student gets its turn
    fake = quick_draw(student, noise, steps, stop)
    lesson = -even(fake * push(fake, teacher, critic))
    t = pick_times(len(fake), times, fake.device)
    x_t, way = mix(fake.detach(), torch.randn_like(fake), t)
    return lesson + even((critic(x_t, t) - way).square())
```

**The test.** The student starts as a copy of the slow model. It learns for only 200 steps, always on videos that it has made itself. Then it has to draw in 2 steps.

```python
import copy

from flowworld.train.joint_few_step import after_both, joint_distill_loss


def speed_up(slow, steps=200, lr=5e-4):
    """Train a student that needs only 2 steps. Returns the student."""
    student, critic = (copy.deepcopy(slow).requires_grad_(True) for _ in range(2))
    learners = [*student.parameters(), *critic.parameters()]
    optimizer = torch.optim.AdamW(learners, lr=lr, betas=(0.0, 0.99))
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        clips, tones, hints = lamp(32)
        clips, tones = go_on_loud(LoudWorld(student, 2), clips[:, :1], tones[:, :1], 4, hints)
        views = [after_both(one, clips, tones, hints) for one in (student, slow, critic)]
        noise = torch.randn(3 * 32, 3 * 8 * 8 + 32)  # 3 new frames per clip, with their sound
        loss = joint_distill_loss(*views, noise, steps=2)
        optimizer.zero_grad()
        loss.backward()
        for one in (student, critic):
            torch.nn.utils.clip_grad_norm_(one.parameters(), 1.0)
        optimizer.step()
    return student


torch.manual_seed(0)
quick = good_lamps(LoudWorld(speed_up(slow), 2))
print("the student with 2 steps, most lamps are good:", quick > 0.7)
print("much better than the hasty slow model:", quick > hasty + 0.2)
```

**Expected output:**

```text
the student with 2 steps, most lamps are good: True
much better than the hasty slow model: True
```

The student is steerable, it is fast, and it has sound. These were the three goals. Now we need the same in a real world, with walls, collisions, and hidden objects.

## 6. One command for everything

**The idea.** A real world needs hours of training in several parts. Something will go wrong: the battery is empty, or you need the computer for something else. So we cut the work into **stages**. Each stage reads files, does one job, and writes new files.

| Stage | What it does | You know it from |
|---|---|---|
| `data` | makes all training clips once | chapters 05 and 12 |
| `compress` | trains the autoencoders, and compresses all clips | chapters 07 and 15 |
| `base` | learns what videos look like, without buttons | chapters 05 and 11 |
| `world` | learns to go on, and to follow the buttons | chapters 12 and 13 |
| `sound` | learns the sound of each step | this chapter |
| `fast` | learns to draw each frame in 2 steps | chapter 14 and this chapter |
| `score` | tests the world, and writes the report card | chapter 06 |

After a break, finished stages must not run again. But there is a trap. Suppose that you train a better autoencoder, and go on with the old compressed clips. All files exist, and nothing complains. So "the file is there" is not enough. Each stage also writes down **what it was made from**, as a fingerprint (chapter 07).

**By hand:** two stages, and a file that changes.

| | Autoencoder | Compressed clips were made from | Result |
|---|---|---|---|
| first run | `a1` | `a1` | equal, so this stage is finished |
| after a new training | `b7` | `a1` | not equal, so make them again |

And if the clips are new, then the model that learned from them is out of date, too. One change runs through the whole chain.

```python
def out_of_date(files, made_from):
    """Which stages must run again? The dictionaries hold fingerprints, in the order of the work."""
    again, changed = [], False
    for stage, source in made_from.items():
        old = source is not None and files[source[0]] != source[1]
        changed = changed or old  # everything after a changed stage is out of date, too
        if changed:
            again.append(stage)
    return again


files = {"autoencoder": "a1", "clips": "c1", "model": "m1"}
made_from = {"clips": ("autoencoder", "a1"), "model": ("clips", "c1"), "scores": ("model", "m1")}
print("nothing has changed:", out_of_date(files, made_from))
files["autoencoder"] = "b7"
print("a new autoencoder:", out_of_date(files, made_from))
files["autoencoder"], files["model"] = "a1", "m2"
print("a new model:", out_of_date(files, made_from))
```

**Expected output:**

```text
nothing has changed: []
a new autoencoder: ['clips', 'model', 'scores']
a new model: ['scores']
```

**The real command** works in the same way. Its code is in [stages.py](../../flowworld/capstone/stages.py), and the training is in [training.py](../../flowworld/capstone/training.py). First try the smallest size:

```bash
uv run flowworld capstone --tier smoke
```

It goes through all seven stages, each only for a moment. The world stays bad, but now you know that everything works on your computer. Then ask how long the real one would take, start it in the evening, and plug in the charger:

```bash
uv run flowworld capstone --tier laptop --predict
uv run flowworld capstone --tier laptop
```

Did it stop? Add `--resume`, and it goes on where it was. All sizes use the same code. Only their settings differ:

| Tier | For | Picture | Limit |
|---|---|---|---|
| `smoke` | any computer | 32 × 32 | 30 minutes |
| `laptop` | the reference laptop | 32 × 32 | 12 hours, under 16 GB of memory in use |
| `baseline` | one GPU with 24 GB | 64 × 64, compressed as in chapter 07 | 24 hours, or 50 US dollars |
| `pro` | one data-center GPU | recorded games | coming |

These limits are goals. The measured minutes are not yet measured for the laptop, and not yet measured for the baseline.

**Play in your world.** This opens it in your browser, with sound:

```bash
uv run flowworld play runs/capstone-laptop
```

**Read your report card.** It is in `runs/capstone-laptop/report-card.md`. Always read these lines together:

| Lines | What they tell you |
|---|---|
| `action`, `fps` | Can you really play? A world that ignores you, or that is slow, is only a video |
| `sync_ms`, and the same with the sound of another clip | Does the sound fit? Only if the first number is clearly smaller than the second one (chapter 16) |
| `shape`, `drift` | Is it still good after 10 seconds? |
| `memory` | Do hidden objects come back? |
| hours, memory, cost, hardware | Only cards of the same tier can be compared |

You can share your card in the [leaderboard](../../leaderboard/README.md). A weak card is welcome, too. It says honestly what this recipe can do on your computer.

**The small run of this chapter.** The next cells train only the joined model, without the earlier stages. This is good for your own tries, because it takes minutes and not hours. First, the parts that it needs.

```python
import copy
import time

import numpy as np
import torch

from flowworld.core.config import ConfigError
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.models.actions import led_by
from flowworld.models.memory import KeyFrames
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.world_with_sound import (
    LoudWorld,
    WorldWithSound,
    both_loss,
    glue,
    go_on_loud,
    hear_steps,
    sound_of_steps,
)
from flowworld.play.worlds import save_loud_world
from flowworld.train.joint_few_step import after_both, joint_distill_loss
from flowworld.train.optimizers import WeightAverage
from flowworld.world.batches import random_clips, save_movie, to_frames, to_model, tone_batch
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_many, score_sound

DRAW = 2  # steps per frame of the fast world


def as_batch(clips, codec, device):
    """Clips of our world as frames, sound tokens, and the buttons that led to each frame."""
    frames = to_model(np.stack([clip.frames for clip in clips]), device)
    sound = torch.as_tensor(np.stack([clip.audio for clip in clips]), device=device)
    actions = torch.as_tensor(np.stack([clip.actions for clip in clips]), device=device)
    with torch.no_grad():
        return frames, sound_of_steps(codec, sound), led_by(actions)
```

`lesson` is the heart of the run. For the first three quarters of the steps, the slow model learns from real clips. Then a copy of it learns to be fast, on its own videos.

```python
def lesson(fast, models, batch, times):
    """The loss for one step: Diffusion Forcing for the slow part, and a teacher for the fast one."""
    if not fast:
        return sum(both_loss(models["model"], *batch, times=times))
    frames, tones, hints = batch
    world = LoudWorld(models["model"], DRAW)
    frames, tones = go_on_loud(world, frames[:, :1], tones[:, :1], frames.shape[1], hints)
    views = [after_both(models[one], frames, tones, hints) for one in ("model", "slow", "critic")]
    noise = torch.randn_like(glue(frames[:, 1:].flatten(0, 1), tones[:, 1:].flatten(0, 1)))
    return joint_distill_loss(*views, noise, DRAW, times)


def pace(step, slow_steps, all_steps):
    """Which part are we in, which step of it, and how large may a step of the training be?"""
    fast = step >= slow_steps
    count, length = (step - slow_steps, all_steps - slow_steps) if fast else (step, slow_steps)
    rate = (0.1 if fast else 1) * min(1, (count + 1) / 200, 5 * (1 - count / length))
    return fast, count, rate
```

`train` first measures one step of each kind, and says how long the run will take. Then it trains.

```python
def train(run, models, average, codec):
    """Train the slow world with sound, and then the fast one."""
    settings, times = run.config.train, run.config.flow.time_sampling
    learners = [models["model"], models["critic"]]
    weights = [x for one in learners for x in one.parameters() if x.requires_grad]
    optimizer, slow_steps = torch.optim.AdamW(weights, lr=settings.lr), settings.steps * 3 // 4
    make = lambda: as_batch(random_clips(settings.batch, run.config.world), codec, run.device)  # noqa: E731
    trials = [lambda f=f: lesson(f, models, make(), times).backward() for f in (False, True)]
    seconds = [seconds_per_step(trial) for trial in trials]
    run.meter.look()
    usual, hours = 0.75 * seconds[0] + 0.25 * seconds[1], run.config.run.max_hours
    print(f"Device: {run.device.type} | seed: {run.config.run.seed} | folder: {run.folder}")
    print(estimate_training(usual, settings.steps, hours, run.meter.peak_gb), flush=True)
    for step in run.steps(models, optimizer):
        fast, count, rate = pace(step, slow_steps, settings.steps)
        if step == slow_steps:  # everybody starts from the finished slow model
            for name in ("model", "slow", "critic"):
                models[name].load_state_dict(average.model.state_dict())
            optimizer.state.clear()
        group, average.count = optimizer.param_groups[0], count
        group["betas"] = (0.0, 0.99) if fast else (0.9, 0.99)
        group["lr"] = settings.lr * rate
        loss = lesson(fast, models, make(), times)
        optimizer.zero_grad()
        loss.backward()
        for one in learners:
            torch.nn.utils.clip_grad_norm_(one.parameters(), 1.0)
        optimizer.step()
        average.update(models["model"])
        if step % 100 == 0 or count == 0:
            run.log(step, loss=loss.item(), fast=float(fast))
            print(f"step {step}, {'fast' if fast else 'slow'}: loss {loss.item():.3f}", flush=True)
```

The exam plays 32 new worlds, and grades the picture, the buttons, and the timing of the sound.

```python
def grade(run, model, codec, count=32):
    """New videos with sound, and their scores."""
    world = run.config.world
    real = [make_clip(seed, world.features, world) for seed in range(count)]
    frames, tones, hints = as_batch(real, codec, run.device)
    torch.manual_seed(0)
    start = time.perf_counter()
    made = go_on_loud(LoudWorld(model, DRAW), frames[:, :1], tones[:, :1], world.frames, hints)
    videos, sounds = to_frames(made[0]), hear_steps(codec, made[1]).detach().cpu().numpy()
    seconds = time.perf_counter() - start
    scores = score_many(videos, real) | score_sound(videos, sounds, real, world.fps)
    others = np.roll(sounds, 1, axis=0)
    scores["sync_ms_of_another_clip"] = score_sound(videos, others, real, world.fps)["sync_ms"]
    return videos, sounds, scores | {"exam_seconds": seconds}
```

`run_chapter` puts everything together, and saves the world in a form that the live demo can open.

```python
def run_chapter(argv):
    """Train a world with sound, make it fast, and save it in a form that you can play."""
    config, device, resume = parse_command(argv)
    size, world = config.model, config.world
    if config.model.space != "pixels":
        raise ConfigError("this small run knows only `pixels`. Use `flowworld capstone` for latents")
    run = Run(config, "ch21", device=device, resume=resume, data="practice-world-1")
    codec = SoundAutoencoder().to(device)
    make = lambda: tone_batch(16, 0.4, mixed=True, device=device)[0]  # noqa: E731
    train_sound_autoencoder(codec, make, max(20, config.train.steps // 10))  # the same after a break
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model = WorldWithSound(*shape, rule=KeyFrames(reach=world.frames)).to(device)
    average = WeightAverage(model, keep=0.998)
    parts = {"model": model, "average": average.model, "critic": copy.deepcopy(model)}
    parts["slow"] = copy.deepcopy(average.model)
    train(run, torch.nn.ModuleDict(parts), average, codec)
    videos, sounds, scores = grade(run, average.model, codec)
    for number in range(6):
        large = videos[number].repeat(8, axis=1).repeat(8, axis=2)
        save_movie(run.samples / f"world_{number}.mp4", large, sounds[number])
    codecs = torch.nn.ModuleDict({"sound": codec})
    save_loud_world(run.folder / "playable.safetensors", average.model, codecs, config, DRAW, run.data)
    run.finish(scores)
    print({name: round(value, 2) for name, value in scores.items()})
    print(f"Play in it: uv run flowworld play {run.folder.as_posix()}")
```

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch21_capstone/summary.py --config chapters/ch21_capstone/configs/smoke.toml
```

## Break it on purpose

We train an autoencoder for pictures, and compress our clips. Later, we train the autoencoder again, only with another seed. It is just as good. But we forget to compress the clips again. So our large model learns from the **old** latents, and at the end, the **new** decoder turns its results into pictures.

**Predict first.** Both autoencoders do the same job equally well. Will the pictures be a little worse, or completely wrong? And will the training notice?

```python
import matplotlib.pyplot as plt

from flowworld.data.latent_cache import fingerprint
from flowworld.models.frame_autoencoder import FrameAutoencoder, train_autoencoder
from flowworld.world.batches import picture_batch


def new_autoencoder(seed, steps=250):
    """A small autoencoder for pictures, as in chapter 07."""
    torch.manual_seed(seed)
    model = FrameAutoencoder(width=16)
    train_autoencoder(model, lambda: picture_batch(16)[0], steps, lr=4e-3)
    return model.requires_grad_(False)


old, new = new_autoencoder(0), new_autoencoder(1)
torch.manual_seed(5)
pictures, _ = picture_batch(64)
saved = old.encode(pictures)  # made long ago, by the old autoencoder


def miss(rebuilt):
    return (rebuilt - pictures).abs().mean().item()


normal = abs(saved.mean()) < 0.2 and abs(saved.std() - 1) < 0.2
print("average and spread look normal:", bool(normal))
fresh, stale = miss(new.decode(new.encode(pictures))), miss(new.decode(saved))
print("fresh latents are rebuilt well:", fresh < 0.1)
print("old latents are much worse:", stale > 1.5 * fresh)
print("the fingerprints are equal:", fingerprint(old) == fingerprint(new))

figure, axes = plt.subplots(3, 5, figsize=(7, 4.4))
rows = (pictures, new.decode(new.encode(pictures)), new.decode(saved))
for row, images, name in zip(axes, rows, ("real", "fresh latents", "old latents"), strict=True):
    for axis, image in zip(row, images[:5], strict=True):
        axis.imshow((image.clamp(-1, 1) + 1).movedim(0, -1) / 2)
        axis.set(xticks=[], yticks=[])
    row[0].set_ylabel(name)
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
average and spread look normal: True
fresh latents are rebuilt well: True
old latents are much worse: True
the fingerprints are equal: False
```

![Three rows of five small pictures. The real shapes and the pictures from fresh latents look alike. The pictures from old latents show wrong colors and broken shapes](media/stale.png)

**The pictures are broken, and the training would not notice.** Every autoencoder invents its own language. Both languages have four channels, an average of 0, and a spread of 1. So old latents look like perfectly good training data, and the loss of the large model goes down as always. Only the finished pictures are wrong, many hours later.

**How to detect it:** compare fingerprints before the training, not pictures after it. And decode a few saved clips with the decoder that you will use at the end.

**How to fix it:** store with every file what it was made from. If it does not match, make the file again, and also everything that came after it. `flowworld capstone --resume` does this for you.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Your ball bounces, but the sound comes one frame early | The sound of the frame after it was used | Shift the sound by one step, in training **and** when you listen |
| Clicks between the frames in the demo | Each piece of sound was decoded alone | Decode the last two frames together, as `Speaker` in [worlds.py](../../flowworld/play/worlds.py) does |
| The picture is fine, but the fast world is silent | In one common average, the sound counts for only 1% | Take the average for picture and sound separately |
| `--resume` starts a stage again | Something before it has changed, or a file is missing | This is right. Read the message, and check what you have changed |
| The report card "cannot be shared yet" | A limit of the tier was missed, or a score is missing | Your world still works. Close other programs, or use a smaller size |

## In real models

[OmniForcing](https://github.com/OmniForcing/OmniForcing) does the same with a very large model. It starts from LTX-2, which makes whole clips with sound. Then it turns this model into one that streams picture and sound in real time. Its page describes the stages.

- **The same:** a mask over time for both streams, notes about the past, and a last stage in which the fast model learns on its own videos with sound. There, it is called "Joint Self-Forcing", with Distribution Matching Distillation (DMD), as in chapter 14.
- **Different:** it follows a text, and not buttons. Its first recipe made the model fast before it was causal. The authors now recommend a shorter one, which starts with the causal part, as we do.

The published model has the license of LTX-2, with its own limits. Read it before you use the model.

## Scale-up path

- **10 times larger:** the baseline tier. The frames are larger, so we compress them first, and train on a GPU. The stages stay the same.
- **100 times larger:** the pro tier, with recorded games. Then nobody knows the true answer any more, so we need other scores. For example, a small network that knows real recordings can read the buttons back from our videos. And one GPU is not enough. Chapters 17 and 18 will show how to plan such a run.

## Recap

- In a playable world, each frame gets the sound of the step that led to it, because its button is known then.
- The sound model is the world model a second time, only smaller, and the links connect only the same frame.
- Picture and sound become fast together, and each of them counts the same in the loss.
- Long work is cut into stages, and each stage remembers what it was made from.
- A report card shows quality, speed, time, memory, and cost together, for cards of the same tier.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** In a playable world, why does a frame get the sound before it, and not the sound after it?

- A. Because the sound after it depends on a button that nobody has pressed yet
- B. Because sound is slower than light
- C. Because the first frame has no sound

<details>
<summary>Show the answer</summary>

**A.** The step that led to this frame is finished, and its button is known. What comes after the frame is still open.

</details>

**Question 2.** Our links connect only the picture and the sound of the same frame. How can the sound still know about an impact between two frames?

- A. It cannot. It has to guess
- B. The picture tokens have looked at the earlier frames in their own time layers
- C. The links also look at the next frame

<details>
<summary>Show the answer</summary>

**B.** Each picture token already carries what it learned from the past. So one look at the tokens of this frame is enough.

</details>

**Question 3.** A frame has 3,072 numbers, and its sound has 32. What happens if the loss is one common average?

- A. Nothing, an average is always fair
- B. The picture is ignored
- C. The sound counts for about 1%, so the model hardly learns it

<details>
<summary>Show the answer</summary>

**C.** 32 of 3,104 numbers are about 1%. We take the average of each kind first, and then add both.

</details>

**Question 4.** You train the autoencoder again. Which stages must run again?

- A. Only the stage that compresses the clips
- B. The stage that compresses the clips, and every stage after it
- C. None, because all files still exist

<details>
<summary>Show the answer</summary>

**B.** The compressed clips change, so the model that learned from them is out of date, and so is its report card.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Autoregressive video and world models](../../docs/resources.md#8-autoregressive-video-and-world-models): larger worlds that you can study, and their training code.
- [Joint audio and video](../../docs/resources.md#9-joint-audio-and-video): the paper of OmniForcing, and other models with sound.
- [What training costs](../../docs/resources.md#14-what-training-costs): real numbers from other projects, before you plan something larger.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
