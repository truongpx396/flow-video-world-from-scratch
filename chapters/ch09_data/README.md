<!-- Generated from main.py. Edit that file instead. -->

# Chapter 09: Clean your data

**In one sentence:** We turn a messy folder of video files into clean clips with captions, and write down why each bad clip was removed.

**Everyday analogy:** Before you cook, you sort the vegetables. You throw away what is spoiled, wash the rest, cut it into pieces, and put labels on the boxes. A good recipe cannot save bad vegetables.

## What you will make

![Diagram: a folder with video files goes through five steps: read, split at cuts, filter, write captions, and group. A report keeps the reason for each removed clip](media/overview.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | check a license, read video files, find cuts, remove bad clips and copies, write captions, and group clips by size |
| **You need** | the video model (chapter 05) and the scores (chapter 06) |
| **You do not need** | your own videos. We make a messy folder ourselves, so we know every right answer |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | clean data against messy data | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch09_data/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we ask where data comes from, and whether we may use it (1). Then we read video files (2), split them at cuts (3), and remove bad clips and copies (4). We write captions (5) and group clips of different sizes (6). At the end, we train on messy and on clean data, and compare (7).

## 1. May I use this video?

**The idea.** A video on the internet is not free to use just because you can see it. Its **license** says what you may do. So the first question is not technical at all.

| Where it comes from | Usually fine? | What to check |
|---|---|---|
| You made it yourself | yes | Are other people in it? Ask them |
| A dataset with an open license | often | Does the license allow your purpose? Do the makers own the videos? |
| A game that you recorded | it depends | the rules of the game's maker |
| Videos copied from a website | often not | the terms of the website, and the rights of the people who made them |

This is not legal advice. The rules differ between countries. If money or other people are involved, ask an expert.

**Write a data card.** A **data card** is a page with facts about a dataset: its source, its exact version, its license, how it was made, and its limits. If a problem appears later, you can find the clips and remove them. Our card for recordings of a small game is a complete example: [CoinRun](../../data/cards/coinrun.md).

This chapter uses videos that we make ourselves. That solves the question of rights, and it has a second advantage. We hide mistakes in the folder on purpose. So we can check whether our tools find them.

## 2. Read a video file

**The idea.** A video file is not a list of pictures. It stores a few full pictures, and between them only what changes. A **decoder** turns this back into frames. We use PyAV, which can read nearly every format.

Videos also differ in their speed: 24, 25, 30, or 60 frames per second. Our model wants 10. So we take a frame at each tenth of a second.

**By hand.** A video has 30 frames per second. Its frames appear at 0, 0.033, 0.067, 0.1 seconds, and so on. We need frames at 0, 0.1, and 0.2 seconds. So we take frames 0, 3, and 6.

What if we forget this step? Then everything in a video with 30 frames per second moves 3 times slower than in one with 10. The model gets confused about speed.

```python
from pathlib import Path

import av
import numpy as np
from PIL import Image

ENDINGS = (".mp4", ".mov", ".mkv", ".webm", ".avi")


def find_videos(folder):
    """All video files in a folder and its subfolders, always in the same order."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in ENDINGS)


def read_video(path, size=32, fps=10, square=True):
    """Frames uint8 [T, H, W, 3] at a steady speed. The shorter side gets `size` pixels."""
    frames, wanted = [], 0.0
    with av.open(str(path)) as file:
        for frame in file.decode(video=0):
            if frame.time is None or frame.time < wanted - 1e-4:
                continue  # this moment is not needed
            picture = frame.to_image()
            wide, high = picture.size
            side = min(wide, high)
            left, top = ((wide - side) // 2, (high - side) // 2) if square else (0, 0)
            box = (left, top, wide - left, high - top)
            shape = (size, size) if square else (wide * size // side, high * size // side)
            picture = np.asarray(picture.resize(shape, Image.Resampling.BOX, box=box))
            while frame.time >= wanted - 1e-4:  # a slow video repeats its frames
                frames.append(picture)
                wanted += 1 / fps
    if not frames:
        raise ValueError("the file has no frames")
    return np.stack(frames)
```

The way back is shorter. An encoder gets one frame after the other and writes the file.

```python
def save_video(path, frames, fps=10, quality=20):
    """Write frames [T, H, W, 3] to a file. A lower `quality` number means a better picture."""
    with av.open(str(path), "w") as file:
        stream = file.add_stream("libx264", rate=fps, options={"crf": str(quality)})
        coder = stream.codec_context
        coder.height, coder.width, coder.pix_fmt = *frames.shape[1:3], "yuv420p"
        for frame in frames:
            file.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        file.mux(stream.encode())  # the frames that are still waiting
```

**The test.** We save the same clip twice, with 10 and with 20 frames per second. The second file is also wider, with black areas at both sides. Both must give the same frames.

```python
import tempfile

from flowworld.core.config import WorldSettings
from flowworld.world.clip import make_clip

folder = Path(tempfile.mkdtemp())
frames = make_clip(3, [], WorldSettings(size=96, frames=12)).frames
save_video(folder / "square.mp4", frames, fps=10)
wide = np.pad(frames.repeat(2, axis=0), ((0, 0), (0, 0), (32, 32), (0, 0)))
save_video(folder / "wide.mp4", wide, fps=20)

one, two = (read_video(path).astype(int) for path in find_videos(folder))
print("frames:", one.shape, two.shape)
print("nearly the same:", bool(np.abs(one - two).mean() < 2))
```

**Expected output:**

```text
frames: (12, 32, 32, 3) (12, 32, 32, 3)
nearly the same: True
```

They are not exactly the same, because video files throw away tiny details to save space.

## 3. Split at the cuts

**The idea.** A film jumps from one camera to the next. Such a jump is called a **cut**. A clip must never contain one. Otherwise the model learns that things can suddenly turn into other things.

How do we find a cut? We measure how much the picture changes from one frame to the next. Motion changes it a little, again and again. A cut changes it a lot, once.

**By hand.** Here are the changes between 8 frames. Where is the cut?

| Between frames | 0-1 | 1-2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-7 |
|---|---|---|---|---|---|---|---|
| Change | 0.2 | 0.2 | 0.3 | **0.9** | 0.3 | 0.2 | 0.3 |

The change of 0.9 is much larger than its neighbors. So a new part starts at frame 4. We do not only ask "is it large?", because in a wild chase every change is large.

```python
import numpy as np
from av.error import FFmpegError

from flowworld.data.read_video import find_videos, read_video


def changes(frames, places=16):
    """How much each frame differs from the one before: 0 is equal, 1 is completely new."""
    side = frames.shape[1] // places
    small = frames.astype(float).reshape(len(frames), places, side, places, side, 3).mean((2, 4))
    difference = np.abs(np.diff(small, axis=0)).sum((1, 2, 3))
    return difference / np.maximum((small[1:] + small[:-1]).sum((1, 2, 3)), 1e-6)


def find_cuts(frames, least=0.1, times=1.5):
    """The numbers of the frames that start a new part."""
    change, cuts = changes(frames), []
    for i in range(len(change)):
        neighbors = np.r_[change[max(0, i - 2) : i], change[i + 1 : i + 3]]
        if len(neighbors) and change[i] > least and change[i] > times * neighbors.max():
            cuts.append(i + 1)
    return cuts
```

We glue two clips together, and look at the changes.

```python
import matplotlib.pyplot as plt

other = make_clip(8, [], WorldSettings(size=96, frames=12)).frames
save_video(folder / "cut.mp4", np.concatenate([frames, other]))
glued = read_video(folder / "cut.mp4")

figure, (above, below) = plt.subplots(2, 1, figsize=(8, 3), height_ratios=(1, 1.6))
above.imshow(np.concatenate(list(glued[8:16]), axis=1))
above.set(title="frames 8 to 15", xticks=[], yticks=[])
below.bar(range(1, 24), changes(glued), color="#0072B2")
below.set(xlabel="frame", ylabel="change")
plt.tight_layout()
plt.show()
print("cuts in the glued clip:", find_cuts(glued))
print("cuts in the normal clip:", find_cuts(read_video(folder / "square.mp4")))
```

**Expected output:**

```text
cuts in the glued clip: [12]
cuts in the normal clip: []
```

![Eight frames in a row and a bar chart. The object changes its color and place at frame 12, and the bar for frame 12 is much higher than its neighbors](media/cut.png)

No rule is perfect. If two parts look nearly the same, we miss the cut. Slow fades from one part to the next need a different rule, too. Well-known tools such as PySceneDetect have rules for both.

## 4. Remove bad clips and copies

Between the cuts, we take clips of equal length. Then we check each clip:

- **Too short:** the part has fewer frames than a clip needs.
- **Nothing moves:** a title page or a photo teaches nothing about motion.
- **A copy:** the same video is often uploaded many times, with other sizes and qualities. A model that sees one clip a hundred times learns it by heart.

**How to find copies.** The numbers in two copies are never exactly equal. So we make a **fingerprint**: we shrink the frame to 8 × 8 places, and note for each place whether it is brighter than the average.

**By hand.** A frame with 4 places:

| | Places | Average | Fingerprint |
|---|---|---|---|
| Original | 200, 10, 180, 30 | 105 | 1, 0, 1, 0 |
| Copy with less light | 150, 5, 140, 20 | 79 | 1, 0, 1, 0 |
| Another frame | 20, 190, 10, 200 | 105 | 0, 1, 0, 1 |

The brightness changed, but the fingerprint did not. We use the fingerprints of four moments of the clip, for each of the three colors.

```python
def fingerprint(frames, places=8):
    """Which places are brighter than average, at four moments of the clip."""
    moments = frames[np.linspace(0, len(frames) - 1, 4).astype(int)].astype(float)
    side = frames.shape[1] // places
    small = moments.reshape(4, places, side, places, side, 3).mean((2, 4))
    return (small > small.mean((1, 2), keepdims=True)).reshape(-1)


def difference(a, b):
    """The share of bright places that two fingerprints do not have in common."""
    return (a ^ b).sum() / max((a | b).sum(), 1)


def problem_with(frames, known, still=0.5, same=0.15):
    """Why a clip should be removed, or nothing. `known` maps names to earlier fingerprints."""
    if np.abs(np.diff(frames.astype(float), axis=0)).mean() < still:
        return "nothing moves"
    mark = fingerprint(frames)
    for name, other in known.items():
        if difference(mark, other) < same:
            return f"copy of {name}"
    return ""
```

**Everything together.** `clean_folder` goes through all files. It never removes a clip silently: each decision becomes one line in the **report**. You will need this report when somebody asks "why is my video not in the data?"

```python
def clean_folder(folder, length, size=32, fps=10):
    """Good clips [N, length, size, size, 3], and a report with one line for each decision."""
    clips, report, known = [], [], {}

    def note(path, first, last, reason):
        facts = {"file": path.name, "first": first, "last": last}
        report.append(facts | {"kept": not reason, "reason": reason})

    for path in find_videos(folder):
        try:
            video = read_video(path, size, fps)
        except (FFmpegError, ValueError):
            note(path, 0, 0, "cannot be read")
            continue
        borders = [0, *find_cuts(video), len(video)]
        for start, end in zip(borders, borders[1:], strict=False):
            if end - start < length:
                note(path, start, end, "too short")
            for first in range(start, end - length + 1, length):
                clip = video[first : first + length]
                reason = problem_with(clip, known)
                note(path, first, first + length, reason)
                if not reason:
                    clips.append(clip)
                    known[f"{path.name}, frame {first}"] = fingerprint(clip)
    shape = (0, length, size, size, 3)
    return np.stack(clips) if clips else np.zeros(shape, np.uint8), report
```

**The test** needs a folder with hidden mistakes. The next cell makes one, and writes down the truth about each file.

```python
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.data.read_video import save_video
from flowworld.world.clip import make_clip

KINDS = {"good": 0.45, "cut": 0.2, "still": 0.1, "copy": 0.15, "short": 0.05, "broken": 0.05}


def make_messy_folder(folder, count, length, seed=0):
    """Video files with planted mistakes. Returns the truth about each file."""
    folder.mkdir(parents=True, exist_ok=True)
    rng, truth, originals = np.random.default_rng(seed), {}, []
    world = WorldSettings(size=96, frames=2 * length)
    for number in range(count):
        name = f"video_{number:05}.mp4"
        kind = str(rng.choice(list(KINDS), p=list(KINDS.values()))) if number else "good"
        frames, cut = make_clip(int(rng.integers(2**31)), [], world).frames, None
        if kind == "cut":
            cut = int(rng.integers(length // 2, 3 * length // 2 + 1))
            frames[cut:] = make_clip(int(rng.integers(2**31)), [], world).frames[cut:]
        elif kind == "still":
            frames[:] = frames[0]
        elif kind == "short":
            frames = frames[: length // 2]
        elif kind == "copy":
            frames = originals[rng.integers(len(originals))]
        else:
            originals.append(frames)
        faster, border = rng.integers(1, 3), 32 * rng.integers(0, 2)
        shown = frames.repeat(faster, axis=0)
        shown = np.pad(shown, ((0, 0), (0, 0), (border, border), (0, 0)))
        save_video(folder / name, shown, 10 * int(faster), int(rng.integers(18, 28)))
        if kind == "broken":  # half of the file was never downloaded
            (folder / name).write_bytes((folder / name).read_bytes()[:500])
        truth[name] = {"kind": kind, "cut": cut}
    return truth
```

Now we clean 60 files and look at the share of each reason.

```python
from collections import Counter

from flowworld.data.clean import clean_folder

messy = Path(tempfile.mkdtemp())
truth = make_messy_folder(messy, count=60, length=8)
clips, report = clean_folder(messy, length=8)
reasons = Counter(line["reason"].split(" of ")[0] or "kept" for line in report)
for reason, count in sorted(reasons.items()):
    print(f"{reason}: {count / len(report):.2f}")
print("one clean clip:", clips.shape[1:])
```

**Expected output:**

```text
cannot be read: 0.04
copy: 0.07
kept: 0.64
nothing moves: 0.09
too short: 0.16
one clean clip: (8, 32, 32, 3)
```

Were these decisions right? We know the truth, so we can check. Each kind of file must get the right treatment.

```python
lines = {name: [line for line in report if line["file"] == name] for name in truth}


def handled(name):
    """Did the tools find the planted mistake in this file?"""
    kind, reasons = truth[name]["kind"], [line["reason"] for line in lines[name]]
    if kind == "cut":  # no kept clip may contain the cut
        cut = truth[name]["cut"]
        return not any(line["kept"] and line["first"] < cut < line["last"] for line in lines[name])
    wanted = {"good": "", "still": "nothing moves", "copy": "copy of", "short": "too short"}
    return all(reason.startswith(wanted.get(kind, "cannot be read")) for reason in reasons)


for kind in KINDS:
    names = [name for name in truth if truth[name]["kind"] == kind]
    print(f"{kind}: {len(names)} files, right: {np.mean([handled(name) for name in names]):.2f}")
```

**Expected output:**

```text
good: 26 files, right: 1.00
cut: 15 files, right: 0.93
still: 5 files, right: 1.00
copy: 4 files, right: 1.00
short: 6 files, right: 1.00
broken: 4 files, right: 1.00
```

1.00 means that all planted mistakes were found. One cut is missed, because both parts look nearly the same there. With your own videos, you do not know the truth. Then look at 20 kept and 20 removed clips yourself. This takes five minutes, and it is the best check that exists.

**A step beyond our small world.** The script [real_game.py](bonus/real_game.py) uses the same tools on recordings of the game CoinRun. The [data card](../../data/cards/coinrun.md) explains how to get them. There, many clips show the same level, so you will see that "copy" is a matter of degree.

## 5. Write captions

**The idea.** Soon we want to ask for "a red ball, fast". So each clip needs a text that says what it shows: a **caption**. The text must match the clip. Otherwise the model learns that words mean nothing.

For real videos, people use large models that look at a clip and describe it. In our world, simple rules are enough. We look for each color, compare its form with the known shapes, and measure the speed.

```python
from flowworld.world.clip import FAST_WORD, describe
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES
from flowworld.world.scores import SOME_OBJECT, big_enough, common_speed, look_at, only_color


def write_caption(frames):
    """Describe a clip [T, H, W, 3] of our world, such as "a red ball, fast"."""
    size, objects, paths = frames.shape[1], [], []
    for color in COLORS:
        seen = look_at(only_color(frames, color))
        there = (seen["fit"].max(0) >= SOME_OBJECT) & big_enough(seen, size)
        if there.mean() > 0.5:  # visible in most frames
            shape = SHAPES[seen["fit"].mean(1).argmax()]
            objects.append({"color": color, "shape": shape})
            paths.append(seen["centers"])
    if not objects:
        return ""
    return describe(objects, common_speed(paths, size) * 32 / size >= FAST_WORD)
```

**The test.** We describe 200 fresh clips, and compare with the true captions. Clips near the border between "slow" and "fast" are hard, for people too. So we check the words for the object and the speed separately.

```python
examples = [make_clip(seed) for seed in range(200)]
pairs = [(write_caption(clip.frames).split(", "), clip.caption.split(", ")) for clip in examples]
print("example:", ", ".join(pairs[0][0]))
objects = np.mean([ours[0] == true[0] for ours, true in pairs])
speeds = np.mean([ours[-1] == true[-1] for ours, true in pairs])
print("right objects in more than 95%:", bool(objects > 0.95))
print("right speed in more than 90%:", bool(speeds > 0.9))
```

**Expected output:**

```text
example: a yellow triangle, slow
right objects in more than 95%: True
right speed in more than 90%: True
```

Good captions follow three rules:

- **Say only what the clip shows.** "A happy ball on its way home" teaches nothing.
- **Use the words that people will use.** If all captions are long, short prompts will work badly. Many teams keep a long and a short caption for each clip.
- **Check a sample by hand.** A model that writes captions also makes mistakes, and it makes the same ones again and again.

## 6. Group clips by size and length

**The idea.** Real videos are wide, tall, short, and long. But all clips in one batch must have the same shape. We could cut everything to a square, but then we lose the sides of every film.

Instead, we choose a few allowed shapes, called **buckets**. Each clip goes into the bucket that fits best, and each batch takes clips from one bucket only.

**By hand.** Our buckets have 16 frames with 32 × 32, 24 × 40, or 40 × 24 pixels (height × width). A film has 720 × 1,280 pixels. Its width is 1.78 times its height. The buckets have 1.0, 1.67, and 0.6. So 24 × 40 fits best. All buckets have about 1,000 pixels, so each batch takes about the same time and memory.

```python
import math
import random

import torch.nn.functional as F


def choose_bucket(shape, buckets):
    """The bucket (frames, height, width) that loses least, or None if the clip is too short."""
    frames, height, width = shape
    longest = max((b[0] for b in buckets if b[0] <= frames), default=None)
    fitting = [b for b in buckets if b[0] == longest]
    return min(
        fitting, key=lambda b: abs(math.log(width / height) - math.log(b[2] / b[1])), default=None
    )


def fit_to_bucket(clip, bucket):
    """Cut a clip [T, C, H, W] to the form of the bucket, from the middle, and shrink it."""
    frames, high, wide = bucket
    height, width = clip.shape[-2:]
    scale = min(height / high, width / wide)
    h, w = round(high * scale), round(wide * scale)
    top, left = (height - h) // 2, (width - w) // 2
    clip = clip[:frames, :, top : top + h, left : left + w]
    return F.interpolate(clip, (high, wide), mode="bilinear", antialias=True)


def bucket_batches(shapes, buckets, batch, seed=0):
    """Mixed batches (bucket, numbers of the clips). Each clip is used once, if it fits."""
    groups = {}
    for number, shape in enumerate(shapes):
        groups.setdefault(choose_bucket(shape, buckets), []).append(number)
    groups.pop(None, None)  # clips that are too short for every bucket
    rng, batches = random.Random(seed), []
    for bucket, numbers in groups.items():
        rng.shuffle(numbers)
        batches += [(bucket, numbers[i : i + batch]) for i in range(0, len(numbers), batch)]
    rng.shuffle(batches)  # otherwise the model sees only wide clips for a long time
    return batches
```

**The test.** Six videos with different shapes go into batches of two.

```python
import torch

buckets = [(16, 32, 32), (16, 24, 40), (16, 40, 24), (8, 32, 32)]
shapes = [(48, 72, 128), (30, 64, 64), (20, 128, 72), (10, 64, 64), (60, 60, 100), (5, 64, 64)]
for shape in shapes:
    print(shape, "->", choose_bucket(shape, buckets))
batches = bucket_batches(shapes, buckets, batch=2)
print("clips in batches:", sorted(number for _, numbers in batches for number in numbers))
film = torch.zeros(48, 3, 72, 128)
print("one clip:", list(fit_to_bucket(film, (16, 24, 40)).shape))
```

**Expected output:**

```text
(48, 72, 128) -> (16, 24, 40)
(30, 64, 64) -> (16, 32, 32)
(20, 128, 72) -> (16, 40, 24)
(10, 64, 64) -> (8, 32, 32)
(60, 60, 100) -> (16, 24, 40)
(5, 64, 64) -> None
clips in batches: [0, 1, 2, 3, 4]
one clip: [16, 3, 24, 40]
```

The last video is too short for every bucket, so it is left out. In a real project, that belongs in the report, too.

## 7. The real run: clean against messy

Is all this work worth it? We make a large messy folder and train the same model twice. One model gets the clean clips. The other one gets everything that can be read, cut into equal pieces without looking.

Both models see the same number of clips. Then each makes new clips, and we count the jumps with `find_cuts`. We also use the scores of chapter 06.

```python
import json
import shutil
from collections import Counter

import torch
from av.error import FFmpegError

from flowworld.core.estimate import seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.data.captions import write_caption
from flowworld.data.clean import clean_folder, find_cuts
from flowworld.data.read_video import find_videos, read_video
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import grid, save_gif, to_frames, to_model
from flowworld.world.scores import score_many


def careless_clips(folder, length):
    """Everything that can be read, in equal pieces, without looking at it."""
    clips = []
    for path in find_videos(folder):
        try:
            video = read_video(path)
        except (FFmpegError, ValueError):
            continue
        clips += [video[i : i + length] for i in range(0, len(video) - length + 1, length)]
    return np.stack(clips)


def report_facts(report, clips):
    """What the cleaning did, as shares from 0 to 1, and how many clips have a caption."""
    reasons = Counter(line["reason"].split(" of ")[0] or "kept" for line in report)
    facts = {f"share_{name.replace(' ', '_')}": n / len(report) for name, n in reasons.items()}
    captions = [write_caption(clip) for clip in clips]
    return facts | {"share_with_caption": float(np.mean([bool(text) for text in captions]))}
```

The training loop is the one from chapter 05, without labels. `run.steps` counts the steps and saves the model every few minutes. Each of the two models has its own place for that, so a run that was stopped can go on with `--resume`.

```python
def train_on(clips, run, name):
    """Train one video model on a fixed set of clips. It is saved under its name."""
    config, device = run.config, run.device
    size, train = config.model, config.train
    torch.manual_seed(config.run.seed)
    model = VideoDiT(
        size.width, size.depth, size.heads, size.patch, config.world.frames
    ).to(device)  # fmt: skip
    data = to_model(clips, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.lr)

    def one_step():
        chosen = torch.randint(len(data), (train.batch,), device=device)
        loss = flow_loss(model, data[chosen], config.flow.time_sampling)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    for step in run.steps(model, optimizer, name):
        optimizer.param_groups[0]["lr"] = train.lr * min(
            1, (step + 1) / 100, 5 * (1 - step / train.steps)
        )
        if step == 0:
            minutes = seconds_per_step(one_step) * train.steps / 60
            print(f"about {minutes:.1f} minutes for this model", flush=True)
        one_step()
    return model


def look_at_new_clips(model, config, device, count=48):
    """New clips from fixed noise, their scores, and the share of clips with a jump."""
    noise = torch.randn(
        (count, config.world.frames, 3, 32, 32), generator=torch.Generator().manual_seed(0)
    )
    clips = to_frames(generate(model, noise.to(device), config.flow.steps))
    scores = score_many(clips)
    scores["share_with_jump"] = float(np.mean([bool(find_cuts(clip)) for clip in clips]))
    return clips, scores
```

`run_chapter` makes the folder, cleans it, saves the report, and compares the two models.

```python
def run_chapter(argv):
    """Clean a messy folder. Then train on clean and on messy clips, and compare."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch09", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown before each model | download: none | cost: none", flush=True)
    length, metrics = config.world.frames, {}
    with run.meter:
        folder = run.folder / "messy"
        shutil.rmtree(folder, ignore_errors=True)  # a stopped run may have left half of it
        count = max(40, config.train.steps // 5)
        print(f"Making {count} videos with mistakes, then cleaning them ...", flush=True)
        make_messy_folder(folder, count, length, config.run.seed)
        clean, report = clean_folder(folder, length)
        (run.folder / "report.json").write_text(json.dumps(report, indent=1))
        metrics |= report_facts(report, clean)
        print(f"{len(clean)} clean clips. The reasons are in {run.folder / 'report.json'}")
        for name, clips in (("clean", clean), ("messy", careless_clips(folder, length))):
            model = train_on(clips, run, name)
            if run.hit_time_limit:
                print("Continue with --resume and a higher run.max_hours")
                return
            made, scores = look_at_new_clips(model, config, device)
            metrics |= {f"{name}_{key}": value for key, value in scores.items()}
            save_gif(run.samples / f"{name}.gif", grid(made[:12], columns=6))
            print(f"{run.minutes:.1f} minutes, {name}: {scores}", flush=True)
    run.finish(metrics)
    print(f"Look at your clips: {run.samples}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch09_data/summary.py --config chapters/ch09_data/configs/smoke.toml
```

The quick run trains for only a few steps. So its movies still show colored noise. That is normal. This run only shows that everything works.

Then do the real run with `laptop.toml`. If you must stop it, add `--resume` to the same command later. Open `report.json` in the run folder, and read a few lines.

On the reference laptop, the share of new clips with a jump was not yet measured after training on clean clips, and not yet measured after training on messy clips.

## Break it on purpose

We leave out one step only: we do not split at the cuts. Two small models learn one clip each by heart. The clip of the second model contains a cut.

**Predict first.** The loss does not know what a cut is. Will the second model have a higher loss? And what will its clips look like?

```python
from flowworld.data.clean import find_cuts
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import to_frames, to_model


def learn_by_heart(video, steps=600):
    """A small model that memorizes one clip, its last loss, and two clips that it makes."""
    torch.manual_seed(0)
    model, data = VideoDiT(width=96, depth=2, heads=4, frames=8), to_model(video[None])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 50, 5 * (1 - step / steps))
        loss = flow_loss(model, data.expand(4, -1, -1, -1, -1), "logit-normal")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item(), to_frames(generate(model, torch.randn(2, 8, 3, 32, 32), 10))
```

Now we train both, and look at a new clip from each.

```python
one, two = (make_clip(seed, [], WorldSettings(frames=8)).frames for seed in (3, 8))
crossing = np.concatenate([one[:4], two[4:]])

figure, axes = plt.subplots(2, 1, figsize=(8, 2.4))
for axis, name, video in zip(axes, ("clean", "with a cut"), (one, crossing), strict=True):
    loss, made = learn_by_heart(video)
    jumps = any(find_cuts(clip) for clip in made)
    print(f"{name}: low loss: {loss < 0.2}, new clips jump: {jumps}")
    axis.imshow(np.concatenate(list(made[0]), axis=1))
    axis.set(xticks=[], yticks=[], ylabel=name)
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
clean: low loss: True, new clips jump: False
with a cut: low loss: True, new clips jump: True
```

![Two rows with 8 frames each. In the upper row, a red triangle moves evenly. In the lower row, it suddenly turns into a blue triangle in the middle](media/jumps.png)

**Look at the lower row.** The loss is low, and each single frame looks right. But in the middle, one object turns into another one. The model did nothing wrong. It learned exactly what we showed it.

**How to detect it:** use `find_cuts` on the clips that your model makes. If they jump, use it on your training clips, too.

**How to fix it:** split at the cuts before you choose the clips, not after. And look at some training clips yourself.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| New clips suddenly show another object | Some training clips cross a cut | Use `find_cuts` on the training clips |
| New clips hardly move | Many training clips stand still | Remove them, or raise `still` |
| All new clips look alike | One video is in the data many times | Look for copies |
| Everything moves too fast or too slowly | The frame rates were mixed | Read all videos with the same `fps` |
| Fast scenes are cut into tiny pieces | The rule for cuts is too strict | Raise `times`, and look at the changes as a chart |

## In real models

Open-Sora 1.2 is an open video model that came with its tools for data. Look at [scene_detect.py](https://github.com/hpcaitech/Open-Sora/blob/v1.2.0/tools/scene_cut/scene_detect.py).

- **The same:** it splits each video at the cuts first. Its `AdaptiveDetector` also compares each change with the changes around it.
- **Different:** it uses the tool PySceneDetect. Later steps score how beautiful a clip is, look for text in the picture, and let a large model write the captions.

## Scale-up path

- **10 times larger:** use many processors at once, because each file can be read alone. Save the clips compressed, as in chapter 07.
- **100 times larger:** you cannot compare each clip with all others any more. People then use a search index that finds similar fingerprints quickly.

## Recap

- Ask first whether you may use a video, and keep a data card for each dataset.
- Read all videos with the same number of frames per second, or the model learns wrong speeds.
- Split at the cuts, then remove still clips and copies, and keep the reason for each decision.
- A caption must say only what the clip shows.
- A model learns the mistakes in its data without any warning in the loss, so look at the clips.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** You find a great video on a website. What do you check first?

- A. Whether it has enough pixels
- B. Whether its license and the website allow your use
- C. Whether it has a cut

<details>
<summary>Show the answer</summary>

**B.** If you may not use it, everything else is wasted work.

</details>

**Question 2.** In a car chase, every change between two frames is large. Why does `find_cuts` not report a cut at each frame?

- A. It compares each change with its neighbors, and they are large, too
- B. It ignores cars
- C. It looks only at the first frame

<details>
<summary>Show the answer</summary>

**A.** A cut is a single large change between small ones. In a chase, all changes are about equal.

</details>

**Question 3.** Your model makes clips in which objects suddenly change. The loss is low. What do you check first?

- A. The learning rate
- B. The number of sampling steps
- C. Whether training clips cross a cut

<details>
<summary>Show the answer</summary>

**C.** The loss only says that the model imitates the data well. If the data jumps, a good model jumps, too.

</details>

**Question 4.** Why does the cleaning tool write a report with a reason for each removed clip?

- A. So that you can check its decisions and find rules that are too strict
- B. So that the training gets faster
- C. Because video files need it

<details>
<summary>Show the answer</summary>

**A.** Every rule makes mistakes. Without a report, you would never see them.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Data](../../docs/resources.md#12-data): datasets with their licenses, and tools for large folders.
- [License traps](../../docs/resources.md#15-license-traps): where "open" does not mean "free to use".
- [Video](../../docs/resources.md#7-video-vaes-3d-tokens-and-full-models): reports of large models. Many of them describe how the data was cleaned.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
