<!-- Generated from main.py. Edit that file instead. -->

# Chapter 16: Sound that fits the picture

**In one sentence:** We connect the video model and the sound model, so that every impact is heard at the moment when you see it.

**Everyday analogy:** Two musicians in different rooms cannot play together. Give them headphones and the same clock, and it works. Our headphones are called links.

## What you will make

![Diagram: the picture stream and the sound stream run side by side. After each block, links carry information in both directions. One shared clock tells both streams when each token happens](media/overview.png)

Your clips now have sound: [here is an example from the real world](media/real.mp4), to know what we aim for.

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | put sound and picture on one clock, connect two models, build a single model for both, and measure the timing in milliseconds |
| **You need** | the video model that follows prompts (chapter 10), and the sound model (chapter 15) |
| **You do not need** | the chapters 11 to 14. We make whole clips here |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | trains and compares both kinds of models | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch16_sound_and_picture/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we put picture and sound on one clock (1). Then we build a link between two models (2), and connect the two models that we already have (3). We train them on a tiny task, with and without links (4). A second design uses one model for everything (5). After that, we learn to measure the timing (6), and do the real run (7).

## 1. One clock for picture and sound

**The idea.** A clip has 16 frames, but 64 sound tokens. So "number 12" means something different in each row: frame 12 is late in the clip, and sound token 12 is early. If the two rows talk to each other, they need a common language for time. The simplest one is **seconds**.

**By hand.** There are 10 frames and 40 sound tokens per second. We count time in ticks of 1/40 second, because one sound token lasts exactly one tick.

| Token | Moment in seconds | In ticks |
|---|---|---|
| frame 0 | 0 | 0 |
| frame 3 | 3 / 10 = 0.3 | 12 |
| sound token 0 | from 0 to 0.025, so its middle is 0.0125 | 0.5 |
| sound token 12 | from 0.3 to 0.325, so its middle is 0.3125 | 12.5 |

Frame 3 and sound token 12 belong together, and now their numbers say so. This is a **shared clock**.

```python
import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.attention import fast_attention
from flowworld.models.conditioning import PromptDiT
from flowworld.models.sound_dit import SoundDiT
from flowworld.models.text import read_words
from flowworld.models.video_dit import Turner

TICKS = 40  # per second. One sound token lasts one tick
FPS = 10


def picture_ticks(frames, patches):
    """The moment of each picture token. All patches of a frame share it."""
    return (torch.arange(frames) / FPS * TICKS).repeat_interleave(patches)


def sound_ticks(tokens):
    """The moment of each sound token: its middle."""
    return torch.arange(tokens) + 0.5
```

**The test.** Which sound tokens are closest to frame 3?

```python
frame_3 = picture_ticks(16, patches=1)[3]
distance = (sound_ticks(64) - frame_3).abs()
print("frame 3 is at tick", frame_3.item())
print("closest sound tokens:", sorted(distance.topk(2, largest=False).indices.tolist()))
```

**Expected output:**

```text
frame 3 is at tick 12.0
closest sound tokens: [11, 12]
```

## 2. A link between two models

**The idea.** In chapter 10, video tokens asked the words of a prompt. This was cross-attention. Now the sound tokens ask the picture tokens: "Did something happen at my moment?" And the picture tokens ask the sound: "Do you hear an impact at my moment?"

The words "at my moment" are the important part. We build them in with rotary positions, as in chapter 05. The question is turned by the time of its token, and the offer by the time of the other one. If both times are equal, both turns are equal, and the fit does not change. If the times differ, the arrows no longer point in the same direction.

At the start, a link must change nothing. So its last layer begins with zeros.

```python
class Link(nn.Module):
    """The tokens of one model [B, N, D] ask those of another one [B, M, E]. Both know the time."""

    def __init__(self, width, other_width, heads, ticks, other_ticks):
        super().__init__()
        self.heads = heads
        self.norm, self.other_norm = nn.LayerNorm(width), nn.LayerNorm(other_width)
        self.ask, self.offer = nn.Linear(width, width), nn.Linear(other_width, 2 * width)
        self.turn = Turner(ticks[:, None], width // heads)
        self.other_turn = Turner(other_ticks[:, None], width // heads)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)  # start as "do nothing"
        nn.init.zeros_(self.out.bias)

    def forward(self, x, other):
        query = self.turn(self.split(self.ask(self.norm(x))))
        key, value = map(self.split, self.offer(self.other_norm(other)).chunk(2, dim=-1))
        answer = fast_attention(query, self.other_turn(key), value)
        return self.out(answer.transpose(1, 2).flatten(-2))

    def split(self, x):
        """[B, N, D] becomes [B, heads, N, D / heads]."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
```

**The test.** Let us look at the clock alone. Every sound token asks the same question, and every frame offers the same key. Only the turns differ. How well do they fit?

```python
import matplotlib.pyplot as plt


def clock_fit(link):
    """How well do equal questions and keys fit, for each pair of moments?"""
    same = torch.ones(link.turn.angles.shape[0], 32), torch.ones(link.other_turn.angles.shape[0], 32)
    query, key = link.turn(same[0]), link.other_turn(same[1])
    return query @ key.T / 32  # 1 is a perfect fit


link = Link(128, 128, heads=4, ticks=sound_ticks(64), other_ticks=picture_ticks(16, 1))
fit = clock_fit(link)
print("sound token 12 fits best to frame", fit[12].argmax().item())
print("sound token 50 fits best to frame", fit[50].argmax().item())

plt.figure(figsize=(6, 2.8))
plt.imshow(fit.T, aspect="auto", origin="lower")
plt.xlabel("sound token")
plt.ylabel("frame")
plt.colorbar(label="fit")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
sound token 12 fits best to frame 3
sound token 50 fits best to frame 13
```

![A chart with sound tokens from left to right and frames from bottom to top. A bright line goes from the lower left corner to the upper right corner. There, sound and picture have the same time](media/clock.png)

The bright line is where both times are equal. A link starts with this knowledge, and training can still change it. For example, it can learn to look a little before or after its own moment.

## 3. Two linked streams

**The idea.** We already have a good video model, and a good sound model. So we let them work side by side, as two **streams**. After each block, the links carry information in both directions. This design is called **two streams**.

The streams may have different sizes. A picture has much more to say than a tone. So our picture stream has 192 numbers per token, and the sound stream only 96.

**The code** builds on `PromptDiT` from chapter 10. It keeps everything, and adds the sound model and the links. Look at `one_block`: first each stream does its own block, and then both ask each other.

```python
class JointDiT(PromptDiT):
    """The video model of chapter 10 and the sound model of chapter 15, with links."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, sound_width=96):
        super().__init__(width, depth, heads, patch, frames, size)
        tokens = frames * TICKS // FPS
        self.sound = SoundDiT(sound_width, depth, heads=4, tokens=tokens)
        seen, heard = picture_ticks(frames, (size // patch) ** 2), sound_ticks(tokens)
        self.see = nn.ModuleList(
            Link(sound_width, width, 4, heard, seen) for _ in range(depth)
        )  # sound asks picture
        self.hear = nn.ModuleList(
            Link(width, sound_width, heads, seen, heard) for _ in range(depth)
        )  # picture asks sound

    def forward(self, x_t, sound_t, t, words=None):
        """Noisy clips [B, T, C, H, W] and noisy sound tokens [B, N, 8], both at flow time `t`."""
        self.tones, self.moment = self.sound.enter(sound_t), self.sound.describe(t)
        picture = super().forward(x_t, t, words)
        return picture, self.sound.leave(self.sound.norm(self.tones))

    def one_block(self, number, block, x, condition):
        x = super().one_block(number, block, x, condition)
        tones = self.sound.blocks[number](self.tones, self.moment, self.sound.turn)
        picture = x.flatten(1, 2)  # all frames in one long row
        self.tones = tones + self.see[number](tones, picture)
        return x + self.hear[number](picture, tones).view_as(x)
```

**The test.** New links do nothing. So each stream must give exactly the same answer as its earlier model. That is how we know that nothing is broken when we start from trained models.

```python
from flowworld.models.conditioning import PromptDiT
from flowworld.models.sound_dit import SoundDiT

torch.manual_seed(0)
picture_alone, sound_alone = PromptDiT(), SoundDiT(depth=6)
for one in (picture_alone, sound_alone):
    torch.nn.init.normal_(one.leave.weight, std=0.02)  # a new model answers only zeros

joint = JointDiT()
new = joint.load_state_dict(picture_alone.state_dict(), strict=False).missing_keys
joint.sound.load_state_dict(sound_alone.state_dict())
print("only sound parts are new:", all(name.split(".")[0] in ("sound", "see", "hear") for name in new))

clips, tones, t = torch.randn(2, 16, 3, 32, 32), torch.randn(2, 64, 8), torch.rand(2)
with torch.no_grad():
    seen, heard = joint(clips, tones, t)
    print("the picture is the same:", torch.allclose(seen, picture_alone(clips, t), atol=1e-5))
    print("the sound is the same:", torch.allclose(heard, sound_alone(tones, t), atol=1e-5))
```

**Expected output:**

```text
only sound parts are new: True
the picture is the same: True
the sound is the same: True
```

## 4. Train both together

**The idea.** One example is now a clip **and** its sound. Both get noise, and both have the **same flow time**. So at the start, both are only noise. Then picture and sound become clear together, step by step. In the first steps, the model decides roughly when something happens, and both streams hear about it.

The loss is the sum of two parts, one for the picture and one for the sound. We look at both, because one of them can hide problems of the other.

```python
def joint_loss(model, clips, tones, words, drop=0.1, times="logit-normal"):
    """The flow matching loss of the picture, and of the sound. Some prompts are dropped."""
    dropped = torch.rand(len(clips), 1, device=clips.device) < drop
    words = torch.where(dropped, read_words([""], words.shape[1], clips.device), words)
    t = pick_times(len(clips), times, clips.device)  # one flow time for both
    x_t, way = mix(clips, torch.randn_like(clips), t)
    sound_t, sound_way = mix(tones, torch.randn_like(tones), t)
    seen, heard = model(x_t, sound_t, t, words)
    return (seen - way).square().mean(), (heard - sound_way).square().mean()


def make_both(model, noise, sound_noise, words=None, guidance=1.0, steps=10):
    """New clips and their sound tokens. They become clear at the same time."""
    cut, picture, sound = noise[0].numel(), noise.shape[1:], sound_noise.shape[1:]

    def velocity(both, t):
        parts = both[:, :cut].unflatten(1, picture), both[:, cut:].unflatten(1, sound)

        def ask(words):
            return torch.cat([way.flatten(1) for way in model(*parts, t, words)], dim=1)

        answer = ask(words)
        if guidance != 1:
            without = ask(None)
            answer = without + guidance * (answer - without)
        return answer

    both = torch.cat([noise.flatten(1), sound_noise.flatten(1)], dim=1)  # one long list of numbers
    both = generate(velocity, both, steps)
    return both[:, :cut].unflatten(1, picture), both[:, cut:].unflatten(1, sound)
```

`make_both` glues the numbers of picture and sound into one long list. So we can use our sampler from chapter 03 without any change.

**A tiny task.** We want to see quickly if links matter. So we make the simplest film in the world: 8 black frames, and one of them flashes white. At the same moment, there is a beep. Which frame it is changes from clip to clip.

```python
def flash_and_beep(count, frames=8):
    """Tiny clips with one white frame, and one loud sound token at the same moment."""
    row, frame = torch.arange(count), torch.randint(frames, (count,))
    clips, tones = -torch.ones(count, frames, 3, 8, 8), -torch.ones(count, 4 * frames, 8)
    clips[row, frame] = 1
    tones[row, 4 * frame] = 1
    return clips, tones


def in_time(clips, tones):
    """In how many clips do flash and beep come at the same moment?"""
    flash, beep = clips.mean((2, 3, 4)).argmax(1), tones.mean(2).argmax(1)
    return (beep == 4 * flash).float().mean().item()


def practice(model, steps, lr=3e-3):
    """Learn from flashes and beeps, and make 200 new clips. Returns the last losses, too."""
    learners = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learners, lr=lr)
    words = read_words([""] * 32)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        losses = joint_loss(model, *flash_and_beep(32), words)
        optimizer.zero_grad()
        sum(losses).backward()
        optimizer.step()
    made = make_both(model, torch.randn(200, 8, 3, 8, 8), torch.randn(200, 32, 8), steps=8)
    return in_time(*made), sum(losses).item()


print("real clips in time:", in_time(*flash_and_beep(200)))
```

**Expected output:** `real clips in time: 1.0`

Now two models learn the same task. The first one has links. In the second one, we freeze all links, so they stay at "do nothing".

**Predict first.** There are 32 moments for a beep, and 8 for a flash. How often will the second model be right by luck?

```python
from flowworld.models.text import read_words

TINY = {"width": 48, "depth": 2, "heads": 4, "frames": 8, "size": 8, "sound_width": 48}

torch.manual_seed(0)
linked = practice(JointDiT(**TINY), steps=500)[0]

torch.manual_seed(0)
model = JointDiT(**TINY)
for one in (*model.see, *model.hear):
    one.requires_grad_(False)
deaf = practice(model, steps=500)[0]
print("with links, most are in time:", linked > 0.6)
print("without links, only a few by luck:", deaf < 0.3)
```

**Expected output:**

```text
with links, most are in time: True
without links, only a few by luck: True
```

Without links, both streams still make good flashes and good beeps. But each one chooses its own moment. By luck, about 1 in 8 clips can fit.

## 5. One stream for everything

**The idea.** Do we need two models at all? A transformer does not care what a token means. So we can put picture tokens and sound tokens into the same rows, and use the same blocks for both. Only the first and the last layer are different for sound. This design is called **one stream**.

**By hand.** A frame has 64 picture tokens. We add the 4 sound tokens of the same moment, and get rows of 68. The blocks work as before:

| Block | Who talks to each other? |
|---|---|
| space | the 64 picture tokens and the 4 sound tokens of one frame |
| time | the same place in all 16 frames, and also the same sound place |

The clock is simple here. A sound token sits in the row of its frame, and gets the time pattern of this frame. Four small patterns say if it is the first, second, third, or fourth one in it.

```python
import torch
from torch import nn

from flowworld.models.conditioning import PromptDiT
from flowworld.models.dit import from_patches, to_patches
from flowworld.models.text import read_words
from flowworld.models.video_dit import Turner


class JointSingleDiT(PromptDiT):
    """The video model of chapter 10. Each frame also has 4 sound tokens in its row."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, channels=8):
        super().__init__(width, depth, heads, patch, frames, size)
        self.enter_sound, self.leave_sound = nn.Linear(channels, width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave_sound.weight)
        nn.init.zeros_(self.leave_sound.bias)
        self.sound_places = nn.Parameter(0.02 * torch.randn(4, width))
        side = torch.arange(size // patch)
        rows = torch.cat([torch.cartesian_prod(side, side), torch.zeros(4, 2)])
        self.turn_space = Turner(rows, width // heads)  # sound has no place in the picture

    def forward(self, x_t, sound_t, t, words=None):
        """Noisy clips [B, T, C, H, W] and noisy sound tokens [B, 4 T, 8], both at flow time `t`."""
        clips, frames, _, height, width = x_t.shape
        words = read_words([""] * clips, device=x_t.device) if words is None else words
        self.heard = self.text(words)
        condition = self.describe(t[:, None].expand(clips, frames))
        tokens = to_patches(x_t.flatten(0, 1), self.patch).unflatten(0, (clips, frames))
        tones = sound_t.unflatten(1, (frames, 4))
        x = [self.enter(tokens) + self.places, self.enter_sound(tones) + self.sound_places]
        x = torch.cat(x, dim=2) + self.moments[:frames]  # [B, T, 64 + 4, D]
        for number, block in enumerate(self.blocks):
            x = self.one_block(number, block, x, condition)
        seen, heard = self.norm(x).split([tokens.shape[2], 4], dim=2)
        pictures = from_patches(self.leave(seen).flatten(0, 1), self.patch, height, width)
        return pictures.unflatten(0, (clips, frames)), self.leave_sound(heard).flatten(1, 2)
```

**The test.** It gets the same tiny task. We also count the weights of both designs in full size.

```python
torch.manual_seed(0)
tiny = {name: value for name, value in TINY.items() if name != "sound_width"}
single = practice(JointSingleDiT(**tiny), steps=500)[0]
print("one stream, most are in time:", single > 0.6)
for name, kind in (("video alone", PromptDiT), ("two streams", JointDiT), ("one stream", JointSingleDiT)):
    print(f"{name}: {sum(weights.numel() for weights in kind().parameters()) / 1e6:.1f} million weights")
```

**Expected output:**

```text
one stream, most are in time: True
video alone: 5.9 million weights
two streams: 7.9 million weights
one stream: 5.9 million weights
```

**Which one is better?** Both designs are used in large models, and both have good reasons:

| | Two streams | One stream |
|---|---|---|
| Weights | more, because sound has its own blocks | almost none are added |
| Size of each part | free. Sound can be small | the same for both |
| Start from a trained video model | nothing changes at first | the picture is disturbed at first |
| Code | a second model and links | only new first and last layers |

We use two streams as our default. The real run measures both.

## 6. How well does the sound fit?

**The idea.** We see an impact, and we hear a tone. How many milliseconds lie between them? This is the **timing error**. Our world makes it easy to measure:

- **When do we see it?** We follow each object, and look where its path bends. Between two frames, we calculate the exact moment, because one frame lasts 100 ms.
- **When do we hear it?** We look for places where the sound suddenly gets louder.

Now each impact gets one tone of its own, the closest pairs first. Whatever stays alone counts as 500 ms.

**By hand:** we see impacts at 0.30 and 0.80 seconds, and hear tones at 0.32, 0.75, and 1.20.

| | Partner | Distance |
|---|---|---|
| impact at 0.30 | tone at 0.32 | 20 ms |
| impact at 0.80 | tone at 0.75 | 50 ms |
| tone at 0.32 | impact at 0.30 | 20 ms |
| tone at 0.75 | impact at 0.80 | 50 ms |
| tone at 1.20 | none | 500 ms |

The timing error is the average, (20 + 50 + 20 + 50 + 500) / 5 = 128 ms. Why do we ask the tones too? Otherwise, the tone at 1.20 would cost nothing. Then a model could win by making noise all the time.

The real score is a little kinder in two cases. Two impacts within 50 ms may share a tone, because we hear only one. And a tone needs no impact when nobody could see one, for example behind the wall.

```python
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_sound

loud_world = WorldSettings(features=["collisions", "sound"])
real = [make_clip(seed, loud_world.features, loud_world) for seed in range(60)]
frames, sounds = [clip.frames for clip in real], [clip.audio for clip in real]
late = [np.concatenate([np.zeros(2400), sound[:-2400]]) for sound in sounds]  # 150 ms
noise = np.random.default_rng(0).normal(0, 0.3, (60, len(sounds[0])))
others = sounds[1:] + sounds[:1]  # each clip gets the sound of the next one

for name, heard in (("right", sounds), ("150 ms late", late), ("another clip", others), ("noise", noise)):
    print(f"{name}: below 100 ms is", score_sound(frames, heard, real)["sync_ms"] < 100)
```

**Expected output:**

```text
right: below 100 ms is True
150 ms late: below 100 ms is False
another clip: below 100 ms is False
noise: below 100 ms is False
```

The score is called `sync_ms`. Our goal is less than 100 ms, which is one frame. A second number, `impacts_seen`, tells how many impacts we could use. If a model makes clips in which nothing ever happens, its timing means nothing.

## 7. The real run, and milestone 5

The run has four parts:

1. Train the sound autoencoder, as in chapter 15.
2. Train the video model alone. If you have trained chapter 10, you can start from your own model instead, and this part is free.
3. Copy the video model into the design with two streams, and train it on clips with sound.
4. Do the same with one stream, for the same number of steps.

```python
import time
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.config import ConfigError
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.models.conditioning import PromptDiT, prompt_loss
from flowworld.models.joint_dit import JointDiT, joint_loss, make_both
from flowworld.models.joint_single import JointSingleDiT
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.text import read_words
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import random_clips, save_movie, to_frames, to_model, tone_batch
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_many, score_sound

DESIGNS = {"two": JointDiT, "one": JointSingleDiT}


def sound_batch(count, world, device):
    """Random training clips, their sound [B, samples], and their prompts as numbers."""
    clips = random_clips(count, world)
    frames = to_model(np.stack([clip.frames for clip in clips]), device)
    sound = torch.as_tensor(np.stack([clip.audio for clip in clips]), device=device)
    return frames, sound, read_words([clip.caption for clip in clips], device=device)
```

`first_models` loads or trains what the joint models need: the autoencoder, and maybe the video model of chapter 10.

```python
def first_models(run, config, device):
    """The sound autoencoder, and a video model: yours from chapter 10, or a new one."""
    path, autoencoder = run.folder / "autoencoder.safetensors", SoundAutoencoder().to(device)
    if path.exists():
        autoencoder.load_state_dict(load_checkpoint(path)[0])
    else:
        print("Training the sound autoencoder ...", flush=True)
        make = lambda: tone_batch(16, 0.4, mixed=True, device=device)[0]  # noqa: E731
        train_sound_autoencoder(autoencoder, make, max(20, config.train.steps // 20))
        save_checkpoint(path, autoencoder.state_dict(), {"channels": 8}, run.data)

    size, world = config.model, config.world
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    picture = PromptDiT(*shape)
    if config.train.start_from:
        mine = Path(config.train.start_from) / "checkpoints" / "last" / "model.safetensors"
        if not mine.exists():
            raise ConfigError(f"no saved model in {config.train.start_from}. Train chapter 10 first")
        weights = load_checkpoint(mine)[0]
        weights = {k.removeprefix("average."): v for k, v in weights.items() if k.startswith("average.")}
        try:
            picture.load_state_dict(weights)
        except RuntimeError:
            raise ConfigError("this model has another size. Use the [model] settings of its run") from None
    models = {"picture": picture} | {name: kind(*shape) for name, kind in DESIGNS.items()}
    return autoencoder, torch.nn.ModuleDict(models).to(device)
```

The plan is simple. Without a model from chapter 10, the video model gets half of the steps. The two designs share the rest.

```python
def plan(step, steps, have_picture):
    """Which model learns now, how many steps it had already, and how many it gets."""
    first = 0 if have_picture else steps // 2
    part = (steps - first) // 2
    if step < first:
        return "picture", step, first
    if step < first + part:
        return "two", step - first, part
    return "one", step - first - part, steps - first - part


def lesson(name, model, autoencoder, config, device):
    """The two losses for one step. The video model alone has no sound."""
    clips, sound, words = sound_batch(config.train.batch, config.world, device)
    if name == "picture":
        loss = prompt_loss(model, clips, words, times=config.flow.time_sampling)
        return loss, torch.zeros_like(loss)
    with torch.no_grad():
        tones = autoencoder.encode(sound)
    return joint_loss(model, clips, tones, words, times=config.flow.time_sampling)
```

The training loop follows the plan. When a design begins, it gets a copy of the trained video model.

```python
def train(run, models, autoencoder):
    """Train the video model, and then both designs. Returns the averages of the finished models."""
    settings, ready = run.config.train, bool(run.config.train.start_from)
    average = torch.nn.ModuleDict({name: WeightAverage(one).model for name, one in models.items()})
    follow = {name: WeightAverage(one, keep=0.998) for name, one in models.items()}
    for name, one in follow.items():
        one.model = average[name]
    announce(run, lambda: sum(lesson("two", models["two"], autoencoder, run.config, run.device)))
    optimizer = MuonAdamW(models, lr=settings.lr)
    both = torch.nn.ModuleDict({"own": models, "average": average})
    for step in run.steps(both, optimizer):
        name, count, length = plan(step, settings.steps, ready)
        if name != "picture" and count == 0:
            for one in (models[name], average[name]):
                one.load_state_dict(average["picture"].state_dict(), strict=False)
        follow[name].count = count
        for group in optimizer.param_groups:
            group["lr"] = settings.lr * min(1, (count + 1) / 200, 5 * (1 - count / length))
        seen, heard = lesson(name, models[name], autoencoder, run.config, run.device)
        optimizer.zero_grad()
        (seen + heard).backward()
        torch.nn.utils.clip_grad_norm_(models[name].parameters(), 1.0)
        optimizer.step()
        follow[name].update(models[name])
        if step % 100 == 0 or count == 0:
            run.log(step, picture_loss=seen.item(), sound_loss=heard.item())
            print(f"step {step}, {name}: loss {seen.item():.3f} + {heard.item():.3f}", flush=True)
    return {one: average[one] for one in DESIGNS if one == name or name == "one"}
```

As always, the run first says how long it will take. We time a step with two streams, because it is the most expensive one.

```python
def announce(run, make_loss):
    """Say what the run will take, before it starts."""
    settings = run.config
    seconds = seconds_per_step(lambda: make_loss().backward())
    run.meter.look()
    hours, memory = settings.run.max_hours, run.meter.peak_gb
    print(f"Device: {run.device.type} | seed: {settings.run.seed} | folder: {run.folder}")
    print(estimate_training(seconds, settings.train.steps, hours, memory_gb=memory), flush=True)


class Exam:
    """The same prompts and the same noise for both designs."""

    def __init__(self, config, autoencoder, device, count=64):
        world, self.flow, self.autoencoder = config.world, config.flow, autoencoder
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        self.words = read_words([clip.caption for clip in self.real], device=device)
        random = torch.Generator().manual_seed(0)
        shape = (count, world.frames, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=random).to(device)
        self.sound_noise = torch.randn(count, 4 * world.frames, 8, generator=random).to(device)

    @torch.no_grad()
    def draw(self, model, count=64):
        """New clips [B, T, H, W, 3] and their sound [B, samples]."""
        start, flow = (self.noise[:count], self.sound_noise[:count], self.words[:count]), self.flow
        clips, tones = make_both(model, *start, flow.guidance, flow.steps)
        return to_frames(clips), self.autoencoder.decode(tones).cpu().numpy()
```

The grades contain the quality of the picture, the timing, and the costs: the number of weights, and the time for one clip. For comparison, we also give each clip the sound of another one.

```python
def grade(exam, model):
    """The clips, the sounds, and all scores of one design."""
    clips, sounds = exam.draw(model)
    scores = score_many(clips, exam.real) | score_sound(clips, sounds, exam.real)
    others = np.roll(sounds, 1, axis=0)
    scores["sync_ms_of_another_clip"] = score_sound(clips, others, exam.real)["sync_ms"]
    exam.draw(model, count=1)  # the first time is slower
    start = time.perf_counter()
    exam.draw(model, count=1)
    scores["seconds_per_clip"] = time.perf_counter() - start
    scores["million_weights"] = sum(weights.numel() for weights in model.parameters()) / 1e6
    return clips, sounds, scores


def run_chapter(argv):
    """Train both designs on clips with sound, and compare them."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch16", device=device, resume=resume, data="practice-world-1")
    autoencoder, models = first_models(run, config, device)
    finished, exam, metrics = train(run, models, autoencoder), Exam(config, autoencoder, device), {}
    for name, model in finished.items():
        clips, sounds, scores = grade(exam, model)
        metrics |= {f"{name}_{key}": value for key, value in scores.items()}
        for number in range(6):
            large = clips[number].repeat(8, axis=1).repeat(8, axis=2)
            save_movie(run.samples / f"{name}_{number}.mp4", large, sounds[number])
        print(f"{name}:", {key: round(value, 2) for key, value in scores.items()}, flush=True)
    (run.samples / "prompts.txt").write_text("\n".join(clip.caption for clip in exam.real[:6]) + "\n")
    run.finish(metrics)
    print(f"Watch and listen: {run.samples / 'two_0.mp4'}")
```

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch16_sound_and_picture/summary.py --config chapters/ch16_sound_and_picture/configs/smoke.toml
```

The quick run trains for only a few steps. So its videos still show colored noise. That is normal. This run only shows that everything works.

Then start the long run in the evening, with the charger plugged in. With your own model from chapter 10, add its folder:

```bash
uv run python chapters/ch16_sound_and_picture/summary.py --config chapters/ch16_sound_and_picture/configs/laptop.toml train.start_from=runs/ch10
```

**Milestone 5: your video has sound.** Open the movies in `runs/ch16/samples/`, and turn on your speakers. Next to them, `prompts.txt` says what you should see.

These are the measured results, as the lowest and highest of 3 seeds:

| | Two streams | One stream |
|---|---|---|
| Timing error `sync_ms` | not yet measured | not yet measured |
| ... with the sound of another clip | not yet measured | not yet measured |
| `impacts_seen` | not yet measured | not yet measured |
| `shape` | not yet measured | not yet measured |
| `motion` | not yet measured | not yet measured |
| Million weights | not yet measured | not yet measured |
| Seconds per clip | not yet measured | not yet measured |

**Always read the second row, too.** Many clips have several impacts. So even a wrong sound is sometimes close to one of them. The timing is good only if the first row is clearly better than the second.

## Break it on purpose

We count positions in the usual way: token 0, 1, 2, and so on, in both streams. Every shape is right, and nothing complains. But now frame 3 has position 3, and the sound token of the same moment has position 12.

**Predict first.** Both models learn the tiny task again, for only 200 steps. Will the loss show the problem?

```python
def count_steps(model):
    """The bug: picture positions are frame numbers, and not ticks."""
    patches = model.places.shape[0]
    steps = torch.arange(model.moments.shape[0]).repeat_interleave(patches).float()
    for see, hear in zip(model.see, model.hear, strict=True):
        see.other_turn = Turner(steps[:, None], see.other_turn.angles.shape[1] * 2)
        hear.turn = Turner(steps[:, None], hear.turn.angles.shape[1] * 2)
    return model


torch.manual_seed(0)
right, right_loss = practice(JointDiT(**TINY), steps=200)
torch.manual_seed(0)
wrong, wrong_loss = practice(count_steps(JointDiT(**TINY)), steps=200)
print("the losses are close:", abs(right_loss - wrong_loss) < 0.15)
print("one clock is much better:", right > wrong + 0.2)

broken = count_steps(JointDiT(width=128, sound_width=128, heads=4, patch=32))
figure, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
for axis, one, name in zip(axes, (link, broken.see[0]), ("seconds", "steps"), strict=True):
    axis.imshow(clock_fit(one).T, aspect="auto", origin="lower")
    axis.set(title=f"positions in {name}", xlabel="sound token", ylabel="frame")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
the losses are close: True
one clock is much better: True
```

![Two charts of the fit between sound tokens and frames. With positions in seconds, a bright line goes from corner to corner. With positions in steps, the line is much too steep. It already leaves the chart at sound token 16](media/steps.png)

**The wrong clock points to the wrong moment.** Sound token 12 now looks at frame 12, which is 0.9 seconds too late. And the last 48 sound tokens find no frame at all.

The model can learn to work around this, because it also sees what is in the frames. But that takes time. With a long training, the bug hides even better: the clips look right, and the sound is only a little less exact.

**How to detect it:** draw the fit of the clock, as above. The line must go from corner to corner. And compare `sync_ms` with the sound of another clip.

**How to fix it:** give positions in seconds, or in ticks of a second. Then you can also change the frame rate later, and the clock stays right.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Good pictures, good sounds, but they do not fit | The links do not work, or the clock is wrong | Draw the fit of the clock, and check that the links get a gradient |
| `sync_ms` is 500 | No impact was seen, or nothing was heard | Look at `impacts_seen`, and listen to the clips. Train longer |
| The timing is no better than with the sound of another clip | The sound only learned that impacts happen often | Train longer, and check that both parts have the same flow time |
| The picture got worse after adding sound | One stream shares its blocks, so sound takes some of their power | Use two streams, or train longer |
| The movie has no sound in your player | Some previews are silent by default | Open the file in a normal video player |

## In real models

[LTX-2](https://github.com/Lightricks/LTX-2) uses two streams of different sizes, like our default. Its paper describes 14 billion weights for the picture, and 5 billion for the sound. Look for the class `BasicAVTransformerBlock` in its file [transformer.py](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/src/ltx_core/model/transformer/transformer.py).

- **The same:** links in both directions in every block, and positions that count time and not tokens.
- **Different:** each stream also has its own words from the prompt, and the flow time controls how strong the links are.

## Scale-up path

- **10 times larger:** real videos with real sound. Their sound is often only music or a voice that has nothing to do with the picture. So most teams first sort out clips in which sound and picture belong together.
- **100 times larger:** three kinds of data in one model: words that are spoken, noises, and music. The timing is then judged by a second network, because nobody knows the true moments.

## Recap

- Picture and sound need one clock. Count positions in seconds, not in tokens.
- A link is cross-attention between two models. It starts with zeros, so trained models are not disturbed.
- Two streams can have different sizes. One stream needs almost no new weights.
- Both parts get the same flow time, so they become clear together.
- Give each impact a sound of its own, and count everything that stays alone. Compare with the sound of another clip.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** A video has 20 frames per second, and its sound has 50 tokens per second. Which sound token starts together with frame 8?

- A. Token 8
- B. Token 20
- C. Token 40

<details>
<summary>Show the answer</summary>

**B.** Frame 8 comes at 8 / 20 = 0.4 seconds. And 0.4 × 50 = 20.

</details>

**Question 2.** Why does the last layer of a link start with zeros?

- A. So that the link needs less memory
- B. So that both trained models give the same answers as before, until training opens the link
- C. So that sound and picture get the same flow time

<details>
<summary>Show the answer</summary>

**B.** A link adds its answer to the tokens. With zeros, it adds nothing, so nothing that was learned before is lost.

</details>

**Question 3.** Your model has a `sync_ms` of 90. With the sound of another clip, it is 95. What does this mean?

- A. The goal of 100 ms is reached, so everything is fine
- B. The sound hardly depends on the picture
- C. The sound comes 5 ms too late

<details>
<summary>Show the answer</summary>

**B.** If a wrong sound is nearly as good as the right one, the low number is mostly luck. For example, there may be many impacts in every clip.

</details>

**Question 4.** Why does a tone without an impact count as 500 ms?

- A. Because a model could win with noise that never stops
- B. Because sound is slower than light
- C. Because the picture has fewer tokens

<details>
<summary>Show the answer</summary>

**A.** Noise has a loud moment near every impact. But all its other loud moments have no impact, and each of them costs 500 ms.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Joint audio and video](../../docs/resources.md#9-joint-audio-and-video): the papers and the code of large models with sound.
- [Evaluation](../../docs/resources.md#13-evaluation): how others measure if sound and picture fit.
- [Data](../../docs/resources.md#12-data): where videos come from, and which ones you may use.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
