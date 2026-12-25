<!-- Generated from main.py. Edit that file instead. -->

# Chapter 06: Is it any good? Measuring and debugging

**In one sentence:** We learn to measure video models honestly, and to find out from a bad clip what is broken.

**Everyday analogy:** A doctor does not only ask "are you ill?". One test checks the heart, another one the eyes. A single number for your whole health would hide the problem.

## What you will make

![Animation: five rows of clips, each with a name. Healthy: objects move evenly. Frozen: nothing moves. Swapped: the objects have wrong colors. Too early: the objects are covered with noise. Strangers: the object jumps and changes its size in every frame](media/preview.gif)

These are clips from one healthy and four broken models. By the end of this chapter, you can name each illness, and you know which score finds it.

![Diagram: a clip goes into four boxes marked shape, steady, motion, and speed. Below each box stands the illness that it catches: swapped, too early, strangers, and frozen](media/doctor.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | score clips with known answers, understand the standard video score and its blind spots, compare by eye without cheating, and report honest ranges |
| **You need** | the video model and its clips (chapter 05) |
| **You do not need** | a graphics card, or a finished model from chapter 05 |
| **Last checked** | 2026-12-25 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | a better feature network, and all tables below | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch06_measure/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we build a model that is perfect by design, so that we have something healthy to measure (1). Then come four tools: scores with known answers (2), the standard video score (3), your own eyes (4), and honest ranges (5). After a longer run (6), you become the doctor and examine four broken models.

## 1. A model that knows everything by heart

To test our tools, we need a model whose clips are surely good. We could wait a night for the model of chapter 05. But there is a shortcut.

**The idea.** Imagine a model that has learned 96 clips perfectly by heart. Which arrow does it give? In chapter 02 you saw the answer: **the average of all arrows that pass this place.** For only 96 clips, we can calculate this average directly. We need no network and no training.

The model looks at the noisy clip and asks for each known clip: "how likely is it that you are hiding under this noise?" Then it points to the average of the clips, and likely ones count more. This is a softmax, as in chapter 04.

**By hand.** The model knows two clips. Each has only one number: 2 and 6. The noisy value is 3 at flow time 0.5. If the clip was 2, the noise must have been 4, because 0.5 × 4 + 0.5 × 2 = 3. If it was 6, the noise was 0. Noise near 0 is far more likely than 4. So the model is nearly sure: "you are the 6."

```python
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.flow.guidance import guided
from flowworld.flow.samplers import euler_step, generate
from flowworld.world.batches import LABELS, clip_batch, grid, label_of, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score, score_asked


class ByHeart:
    """The perfect flow matching model for a few known clips [K, T, C, H, W]."""

    def __init__(self, clips, labels, frames_talk=True):
        self.clips, self.labels, self.frames_talk = clips, labels, frames_talk

    def __call__(self, x_t, t, label=None):
        t = t[0].clamp(max=0.999)  # all clips of a batch have the same flow time here
        known, seen = self.clips.flatten(2), x_t.flatten(2)  # one long row for each frame
        together = torch.einsum("bfn,kfn->bkf", seen, known)
        fit = t * together - t**2 * known.square().sum(-1) / 2  # how likely, for each frame
        if self.frames_talk:
            fit = fit.sum(dim=2, keepdim=True)  # all frames decide together
        fit = fit / (1 - t) ** 2
        if label is not None:
            fit = fit.masked_fill((label[:, None] != self.labels)[..., None], -torch.inf)
        share = fit.softmax(dim=1).expand(-1, -1, seen.shape[1])
        guess = torch.einsum("bkf,kfn->bfn", share, known).view_as(x_t)
        return (guess - x_t) / (1 - t)
```

**The test.** The two numbers from above must give the arrow to 6. From 3, with half of the flow time left, this arrow is (6 − 3) / 0.5 = 6.

```python
two = ByHeart(torch.tensor([2.0, 6.0]).view(2, 1, 1, 1, 1), labels=torch.tensor([0, 1]))
arrow = two(torch.full((1, 1, 1, 1, 1), 3.0), torch.tensor([0.5]))
print("arrow:", round(arrow.item(), 1))
```

**Expected output:** `arrow: 6.0`

Now a model for 96 real clips: 8 for each of the 12 kinds of objects. We ask it for 48 clips, with `generate` and `guided` from chapter 03.

```python
def known_clips(each=8, first_seed=0):
    """`each` clips for every label, with their labels."""
    found = {number: [] for number in range(len(LABELS))}
    seed = first_seed
    while min(map(len, found.values())) < each:
        clip = make_clip(seed)
        found[label_of(clip)].append(clip.frames)
        seed += 1
    frames = np.stack([frame for clips in found.values() for frame in clips[:each]])
    return to_model(frames), torch.arange(len(LABELS)).repeat_interleave(each)


def draw(model, wishes, steps=20):
    """Ask a model for clips. Returns numbers from 0 to 255."""
    shape = (len(wishes), 16, 3, 32, 32)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(wishes.device)
    return to_frames(generate(guided(model, wishes), noise, steps, euler_step))
```

We draw 48 clips, and show the first 8 of them as film strips with every second frame.

```python
def film(clips, names=None, count=8):
    """Show clips [N, T, H, W, C] as rows of frames."""
    clips = clips[:count, ::2]
    rows = np.concatenate([grid(clip, columns=clip.shape[0]) for clip in clips])
    plt.figure(figsize=(7, 7 * rows.shape[0] / rows.shape[1]))
    plt.imshow(rows)
    middle = rows.shape[0] / len(clips) * (np.arange(len(clips)) + 0.5)
    plt.yticks(middle, names or [""] * len(clips))
    plt.xticks([])
    plt.tight_layout()


clips, labels = known_clips()
wishes = torch.arange(48) % len(LABELS)
healthy = draw(ByHeart(clips, labels), wishes)
film(healthy, [LABELS[n] for n in wishes[:8]])
plt.show()
```

**Expected output:**

![Eight rows of frames, each with a name such as red ball or blue square. In every row, the named object moves evenly across the picture](media/healthy.png)

This model is perfect and useless at the same time: it can only repeat what it knows. But as a healthy patient, it is ideal.

## 2. Scores with known answers

**The idea.** We made the Practice World, so we know its rules: objects keep their shape, their color, and their size. They move in a straight line and bounce only at walls. So a program can check each rule. We call these **known-answer scores**.

**By hand.** An object is at these places from left to right, one number per frame:

| Places | Steps | What we see |
|---|---|---|
| 5, 7, 9, 11, 13 | 2, 2, 2, 2 | even motion: good |
| 5, 7, 14, 16, 18 | 2, **7**, 2, 2 | a jump: bad |
| 5, 5, 5, 5, 5 | 0, 0, 0, 0 | nothing moves |

The last row is interesting. All steps are equal, so the motion is perfectly even! A `motion` score alone would be happy. That is why we also need `speed_ratio`: the speed, divided by the real speed. It is 0 here.

```python
clip = make_clip(3)
frozen_clip = np.repeat(clip.frames[:1], 16, axis=0)  # the first frame, 16 times
for name, frames in (("real", clip.frames), ("frozen", frozen_clip)):
    result = score(frames, clip)
    print(f"{name:6}", {key: round(float(value), 1) for key, value in result.items()})
```

**Expected output:**

```text
real   {'shape': 1.0, 'steady': 1.0, 'motion': 1.0, 'speed_ratio': 1.0}
frozen {'shape': 1.0, 'steady': 1.0, 'motion': 1.0, 'speed_ratio': 0.0}
```

Three of four scores are perfect for a clip in which nothing happens. **Never trust a single score.**

And the scores need a test themselves. While we wrote this course, our own `shape` score had a bug. It counted a haze on the black background that no eye could see, and good clips got a score near 0. We found it because we looked at the clips.

## 3. The standard video score

**The idea.** For real videos, nobody knows the right answer. So how do papers measure quality? They compare **two crowds of clips**: many real ones, and many made by the model. If you cannot tell the crowds apart, the model is good.

But comparing pixels makes no sense, because every clip is different. So a network first turns each clip into a short list of numbers that describe it, called **features**. Then we compare the two crowds of features:

1. Are they centered at the same place? Compare the averages.
2. Are they equally wide? Compare the spreads.

**By hand**, with one feature per clip:

| Crowd | Features | Average | Spread |
|---|---|---|---|
| Real | 1, 2, 3 | 2 | 1 |
| Ours | 2, 5, 8 | 5 | 3 |

$$\text{distance} = (2 - 5)^2 + (1 - 3)^2 = 9 + 4 = 13$$

In words: the squared difference of the averages, plus the squared difference of the spreads. Two equal crowds have the distance 0. The "spread" here is the standard deviation: the typical distance from the average.

With many features, the spreads become a table, because features can also depend on each other. The formula looks harder then, but it asks the same two questions. With one feature, it gives exactly 13.

```python
import math

import torch
import torch.nn.functional as F
from torch import nn


def feature_distance(real, ours):
    """Compare the averages and spreads of two crowds of features [N, D]. 0 means equal."""
    real, ours = real.double().cpu(), ours.double().cpu()
    centers = (real.mean(0) - ours.mean(0)).square().sum()
    a, b = torch.atleast_2d(torch.cov(real.T)), torch.atleast_2d(torch.cov(ours.T))
    shared = torch.linalg.eigvals(a @ b).real.clamp(min=0).sqrt().sum()
    return (centers + a.trace() + b.trace() - 2 * shared).item()
```

**The test:** our example, and two equal crowds.

```python
real = torch.tensor([[1.0], [2.0], [3.0]])
ours = torch.tensor([[2.0], [5.0], [8.0]])
print("by hand:", round(feature_distance(real, ours), 2))
crowd = torch.randn(200, 8)
print("equal crowds:", abs(round(feature_distance(crowd, crowd), 2)))
```

**Expected output:**

```text
by hand: 13.0
equal crowds: 0.0
```

**The feature network.** In papers, a large network that has watched many real videos makes the features. The result is then called Fréchet Video Distance (FVD), after a mathematician. We train a small one ourselves, so you can see where the features come from. It learns a simple task: name the object. To do that, it must learn to see shapes and colors.

So our numbers **cannot be compared with FVD numbers in papers**. That needs exactly the same network and the same number of clips.

```python
class ClipReader(nn.Module):
    """A small network that names the object in a clip. Its last layer but one gives features."""

    def __init__(self, width=16, features=16, labels=12):
        super().__init__()
        self.look = nn.Sequential(  # each frame alone: 32 -> 16 -> 8 -> 4 pixels
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1), nn.ReLU(),
        )  # fmt: skip
        self.join = nn.Conv3d(4 * width, features, 3, padding=1)  # neighbors in time and space
        self.name = nn.Linear(features, labels)

    def features(self, clips):
        """A short description [B, features] of clips [B, T, C, H, W]."""
        seen = self.look(clips.flatten(0, 1)).unflatten(0, clips.shape[:2])
        return F.relu(self.join(seen.transpose(1, 2))).mean(dim=(2, 3, 4))

    def forward(self, clips):
        return self.name(self.features(clips))
```

We train it for a short time. `cross_entropy` is the usual loss for choosing one of several names: it is small when the right name gets a high share. This cell takes about half a minute.

```python
def reader_loss(reader, batch, device="cpu"):
    """One batch of new clips: how badly does the network name the objects?"""
    clips, label = clip_batch(batch, device=device)
    return torch.nn.functional.cross_entropy(reader(clips), label)
```

Guessing would be right in 1 of 12 cases, which is 0.08.

```python
from flowworld.train.evaluate import ClipReader, feature_distance

torch.manual_seed(0)
reader = ClipReader()
optimizer = torch.optim.AdamW(reader.parameters(), lr=5e-3)
for step in range(400):
    optimizer.param_groups[0]["lr"] = 5e-3 * min(1, 3 * (1 - step / 400))  # calm end
    loss = reader_loss(reader, batch=16)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

test_clips, test_labels = known_clips(each=40, first_seed=10_000)
with torch.no_grad():
    right = (reader(test_clips).argmax(dim=1) == test_labels).float().mean().item()
print("much better than guessing:", right > 0.4)
```

**Expected output:** `much better than guessing: True`

Print `right` to see your own share of right names. It changes a lot from computer to computer, because the training is so short.

**Two blind spots.** Now we use the score, and find two problems that also exist in the large version.

First: we compare **real clips with other real clips**. The distance should be 0. We do it with 24 clips in each crowd, and with 240. Second: we freeze all clips. Does the score notice that nothing moves?

```python
@torch.no_grad()
def features_of(reader, clips, size=64):
    """Features of many clips, in small groups to save memory."""
    return torch.cat([reader.features(part) for part in clips.split(size)])


def blind_spots(reader, clips, few=24):
    """Distances that show what the score sees, as a share of the distance to melting clips."""
    clips = clips[torch.randperm(len(clips), generator=torch.Generator().manual_seed(0))]
    first, second = clips[::2], clips[1::2]
    still = second[:, :1].expand_as(second)  # every clip repeats its first frame
    fading = second * torch.linspace(1, 0, 16, device=clips.device).view(-1, 1, 1, 1)
    fading = fading - torch.linspace(0, 1, 16, device=clips.device).view(-1, 1, 1, 1)  # to black
    real = features_of(reader, first)
    scale = feature_distance(real, features_of(reader, fading))
    crowds = {"real": second, "frozen": still}
    shares = {k: feature_distance(real, features_of(reader, v)) / scale for k, v in crowds.items()}
    small = feature_distance(real[:few], features_of(reader, second[:few])) / scale
    return shares | {"real_few": small}
```

A distance has no natural unit. So we compare it with something that is clearly bad: clips in which the object fades to black. Their distance counts as 1.

```python
spots = blind_spots(reader, test_clips)
print("240 real clips get a small distance:  ", spots["real"] < 0.1)
print("24 real clips look worse than 240:    ", spots["real_few"] > spots["real"])
print("frozen clips look better than 24 real:", spots["frozen"] < spots["real_few"])
```

**Expected output:**

```text
240 real clips get a small distance:   True
24 real clips look worse than 240:     True
frozen clips look better than 24 real: True
```

The numbers themselves depend on your computer. Print `spots` to see yours.

1. **Few clips make every model look worse.** Even real clips do not get 0, and with fewer clips the distance is larger. So never compare two distances that were measured with a different number of clips.
2. **It sees only what its network has learned.** Our network names objects, and a frozen red ball is still a red ball. So the frozen clips get a small distance. It is even smaller than the one of 24 real clips! Large networks have the same kind of weakness: they often care more about how single frames look than about motion.

These are the values of the longer laptop run, as the lowest and highest of 3 seeds:

| Crowd | Distance, where fading clips are 1 |
|---|---|
| Real clips, large crowds | not yet measured |
| Real clips, small crowds | not yet measured |
| Frozen clips | not yet measured |

## 4. Your own eyes, without cheating

**The idea.** For real videos, people are still the best judges. But we cheat without noticing: we like the model that we built ourselves. The cure is a **blind comparison**. You see two clips from the same wish, one from each model, in a random order. You pick the better one, and only at the end you learn which model it was.

**How many wins are enough?** Say that both models are equally good. Then your choice is like throwing a coin.

**By hand.** What is the chance that a coin shows heads 3 times in a row? 1/2 × 1/2 × 1/2 = 1/8, or 12.5%. That happens easily. So "my model won 3 of 3" proves very little.

```python
def by_luck(wins, games):
    """The chance to win at least this often if both models are equally good."""
    return sum(math.comb(games, k) for k in range(wins, games + 1)) / 2**games


def blind_order(pairs, seed=0):
    """For each pair: True if the first model is shown on the left. Keep it secret!"""
    return torch.rand(pairs, generator=torch.Generator().manual_seed(seed)) < 0.5
```

Let us calculate a few examples.

```python
from flowworld.train.evaluate import by_luck

for wins, games in ((3, 3), (6, 10), (9, 10), (15, 20)):
    print(f"{wins} of {games}: {100 * by_luck(wins, games):.1f}% by luck")
```

**Expected output:**

```text
3 of 3: 12.5% by luck
6 of 10: 37.7% by luck
9 of 10: 1.1% by luck
15 of 20: 2.1% by luck
```

A common rule is to believe a result if luck explains it in less than 5% of the cases. So plan at least 10 pairs, better 20. And decide the number **before** you start. If you stop as soon as you like the result, you are cheating again.

## 5. Honest ranges

**The idea.** Training starts with random numbers. So the same code with another seed gives another score. One run is like one throw of a die. We therefore train with at least 3 seeds and report the lowest and the highest score.

**By hand.** Two models, three seeds each:

| | Seed 0 | Seed 1 | Seed 2 | Range |
|---|---|---|---|---|
| Model A | 0.71 | 0.78 | 0.74 | 0.71 to 0.78 |
| Model B | 0.76 | 0.83 | 0.80 | 0.76 to 0.83 |

With seed 1 of A and seed 0 of B, A wins. With the other seeds, B wins. The ranges **overlap** between 0.76 and 0.78. So the honest sentence is: "B may be better, but three seeds do not show it clearly."

```python
def honest_winner(a, b):
    """Compare the scores of two models over several seeds. Higher is better."""
    if min(len(a), len(b)) < 3:
        return "not enough seeds"
    if min(a) > max(b):
        return "the first"
    if min(b) > max(a):
        return "the second"
    return "no clear winner"
```

**The test:** our two models, and a third one with clearly better scores.

```python
from flowworld.train.evaluate import honest_winner

model_a, model_b, model_c = [0.71, 0.78, 0.74], [0.76, 0.83, 0.80], [0.91, 0.88, 0.93]
print("A or B:", honest_winner(model_a, model_b))
print("A or C:", honest_winner(model_a, model_c))
print("one seed each:", honest_winner([0.71], [0.93]))
```

**Expected output:**

```text
A or B: no clear winner
A or C: the second
one seed each: not enough seeds
```

Every measured number in this course is such a range. If something was not measured, the page says so.

## 6. The real run

The laptop run trains the feature network for longer, on many more clips. Then it examines all models of this chapter, healthy and broken. It can also examine **your own model** from chapter 05.

First, the patients. Look at `broken_models` closely: each illness is one small mistake that really happens in projects. You will meet them in the next section.

```python
def broken_models(clips, labels, wishes):
    """Clips of one healthy and four broken models. Each bug is a single small mistake."""
    healthy = ByHeart(clips, labels)
    first_frame = clips[:, :1].expand_as(clips)  # the loader always reads frame 0
    strangers = ByHeart(clips, labels, frames_talk=False)  # each frame decides alone
    made = draw(healthy, wishes)

    def stops_early(x_t, t, label=None):
        return healthy(x_t, t, label) * (t[0] < 0.75)  # the last quarter of the way is missing

    return {
        "healthy": made,
        "frozen": draw(ByHeart(first_frame, labels), wishes),
        "swapped": made[..., ::-1].copy(),  # saved as blue, green, red
        "too early": draw(stops_early, wishes),
        "strangers": draw(strangers, wishes),
    }


CAUGHT_BY = {
    "frozen": "speed_ratio",
    "swapped": "shape",
    "too early": "steady",
    "strangers": "motion",
}
```

To examine your own model, give the run the folder of chapter 05. This function loads it with the settings it was trained with.

```python
from pathlib import Path

from flowworld.core.checkpoint import load_checkpoint
from flowworld.core.config import ConfigError
from flowworld.models.video_dit import VideoDiT


def my_clips(folder, wishes):
    """Clips of a model that you trained in chapter 05, such as `runs/ch05`."""
    path = Path(folder) / "checkpoints" / "last" / "model.safetensors"
    if not path.exists():
        raise ConfigError(f"no saved model in {folder}. Train chapter 05 first")
    weights, about = load_checkpoint(path)
    model, world = about["settings"]["model"], about["settings"]["world"]
    if (world["frames"], world["size"]) != (16, 32):
        raise ConfigError("this chapter examines models for 16 frames of 32 x 32 pixels")
    mine = VideoDiT(
        model["width"], model["depth"], model["heads"], model["patch"], attention=model["attention"]
    )
    mine.load_state_dict(weights)
    return draw(mine.to(wishes.device), wishes)
```

Now the run itself. It trains the reader, and then collects all scores.

```python
from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train the feature network, and examine all models."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch06", device=device, resume=resume, data="practice-world-1")
    reader = ClipReader(config.model.width).to(device)
    train(run, reader, lambda: reader_loss(reader, config.train.batch, device))

    test_clips, test_labels = known_clips(each=40, first_seed=10_000)
    with torch.no_grad():
        names = torch.cat([reader(part.to(device)).argmax(1) for part in test_clips.split(64)])
    scores = {"right_names": (names.cpu() == test_labels).float().mean().item()}
    spots = blind_spots(reader, test_clips.to(device))
    scores |= {f"distance_{name}": value for name, value in spots.items()}

    clips, labels = known_clips()
    wishes = torch.arange(48) % len(LABELS)
    patients = broken_models(clips, labels, wishes)
    if config.train.start_from:
        patients["mine"] = my_clips(config.train.start_from, wishes.to(device))
    for name, made in patients.items():
        result = score_asked(made, wishes)
        print(f"{name:10}", {key: round(value, 2) for key, value in result.items()})
        scores |= {f"{name.replace(' ', '_')}_{key}": value for key, value in result.items()}
    save_gif(run.samples / "patients.gif", grid(row_by_row(patients), columns=8))
    run.finish(scores)
    print(f"Watch the patients: {run.samples / 'patients.gif'}")


def row_by_row(patients):
    """The first 8 clips of each model, one model per row."""
    return np.concatenate([made[:8] for made in patients.values()])


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch06_measure/summary.py --config chapters/ch06_measure/configs/smoke.toml
```

If you have trained the model of chapter 05, add its folder at the end: `train.start_from=runs/ch05`.

## Break it on purpose

Now you are the doctor. Here are four broken models. In each one, a single line of code is wrong. This cell makes their clips and shows one clip of each.

```python
patients = broken_models(clips, labels, wishes)
film(np.stack([made[1] for made in patients.values()]), list(patients))
plt.show()
```

**Expected output:**

![Five rows of frames with names. Healthy: a blue ball moves evenly. Frozen: the ball stays at one place. Swapped: the ball is orange instead of blue. Too early: the ball is covered with colored noise. Strangers: the ball jumps to another place in every frame and changes its size](media/patients.png)

**Predict first.** Look at each row and answer two questions. Which line of code could be wrong? And which of the four scores will fall: `shape`, `steady`, `motion`, or `speed_ratio`? Then run the examination.

```python
for name, made in patients.items():
    result = score_asked(made, wishes)
    print(f"{name:10}", {key: round(value, 1) for key, value in result.items()})
```

**Expected output:** your numbers may differ a little.

```text
healthy    {'shape': 1.0, 'steady': 1.0, 'motion': 1.0, 'speed_ratio': 1.0}
frozen     {'shape': 1.0, 'steady': 1.0, 'motion': 1.0, 'speed_ratio': 0.0}
swapped    {'shape': 0.2, 'steady': 1.0, 'motion': 1.0, 'speed_ratio': 1.0}
too early  {'shape': 0.0, 'steady': 0.0, 'motion': 0.0, 'speed_ratio': 0.1}
strangers  {'shape': 1.0, 'steady': 0.5, 'motion': 0.1, 'speed_ratio': 5.1}
```

| Patient | What you see | The broken line | Caught by |
|---|---|---|---|
| Frozen | nothing moves | the data loader reads frame 0 again and again | `speed_ratio` near 0 |
| Swapped | wrong colors, good motion | colors saved as blue, green, red | `shape` low, because it also checks the color |
| Too early | noise over everything | the steps end before `t = 1` | `steady` near 0, and all others low too |
| Strangers | the object jumps and changes its size | the frames do not see each other | `motion` low |

**Look at "frozen" once more.** `shape`, `steady`, and `motion` are all perfect. If you had only looked at them, you would have shipped a video model that makes still pictures.

**The training loss does not help you here.** Two of the four bugs happen after the training. The frozen model even has an *easier* task, so its loss would be lower than normal.

**How to fix a sick model:** find the first step where something is wrong. Look at the training clips, then at the numbers right after the last step, and then at the saved file. Check one step at a time. All four bugs are also in our [failure gallery](../../docs/failure_gallery.md).

## Common problems

| What you see | Why | What to do |
|---|---|---|
| All scores are near 0, but the clips look good | The scores may have a bug | Score real clips first. They must get 1 |
| The distance is large even for real clips | Too few clips, or two crowds of different size | Use the same large number for all models |
| One score is perfect, and the clip is bad | Each score checks only one rule | Look at all scores, and at the clips |
| A second run gives another winner | The difference is smaller than the luck of the seed | Use at least 3 seeds and compare ranges |

## In real models

The authors of the standard video score published their code. The file [frechet_video_distance.py](https://github.com/google-research/google-research/blob/master/frechet_video_distance/frechet_video_distance.py) does the same two steps: a network makes features, and then the averages and spreads are compared.

- **The same:** the formula for the distance, and its blind spots.
- **Different:** the network has learned to name actions in hundreds of thousands of real videos. Newer test collections add many separate scores, for example for motion and for the match with a text. That is the idea of our section 2.

## Scale-up path

- **10 times larger:** real videos have no known answers, so you need features, separate scores, and people. Keep a small known world anyway. It finds bugs in minutes.
- **100 times larger:** scoring itself becomes expensive. Large teams choose a fixed set of wishes and a fixed number of clips once, and use them for every version of the model.

## Recap

- Known-answer scores check one rule each, and only together they give a full picture.
- The standard video score compares two crowds of features, and it is blind to what its network never learned.
- A blind comparison protects you from liking your own model too much.
- Report the range over at least 3 seeds, and say "no clear winner" when ranges overlap.
- Every broken model looks broken in its own way, so look at clips and at several scores.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** A clip has perfect values for `shape`, `steady`, and `motion`. Can it still be bad?

- A. No, three perfect scores are enough
- B. Yes, for example if nothing moves at all
- C. Only if the loss was high

<details>
<summary>Show the answer</summary>

**B.** A frozen clip breaks none of these three rules. Only `speed_ratio` shows that the object does not move.

</details>

**Question 2.** You measure the feature distance with 50 clips. A paper reports a smaller distance with 2,000 clips. What can you say?

- A. The model of the paper is better
- B. Your model is better
- C. Nothing, because the numbers cannot be compared

<details>
<summary>Show the answer</summary>

**C.** Fewer clips make the distance larger, even for real clips. The feature network must also be the same.

</details>

**Question 3.** Your model wins 6 of 10 blind comparisons. What is an honest sentence?

- A. Our model is better
- B. Our model is 60% better
- C. The test shows no clear difference

<details>
<summary>Show the answer</summary>

**C.** With two equally good models, this happens by luck in about 38% of all tests.

</details>

**Question 4.** Model A has scores from 0.80 to 0.86 over 3 seeds, and model B from 0.84 to 0.90. Which one is better?

- A. Model A
- B. Model B
- C. The ranges overlap, so there is no clear winner

<details>
<summary>Show the answer</summary>

**C.** Both models can reach 0.84 to 0.86. More seeds may show a difference, but these three do not.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Evaluation](../../docs/resources.md#13-evaluation): the common test collections and what they measure.
- [Video](../../docs/resources.md#7-video-vaes-3d-tokens-and-full-models): how large projects report their results.
- [Autoregressive video](../../docs/resources.md#8-autoregressive-video-and-world-models): models that you will be able to judge now.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
