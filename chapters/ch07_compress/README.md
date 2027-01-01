<!-- Generated from main.py. Edit that file instead. -->

# Chapter 07: Compress the video first

**In one sentence:** We train a small network that shrinks each frame, so the video model has much less to do.

**Everyday analogy:** You move house and take a cupboard apart. The flat parts are easy to carry. At the new place you put them together again, and nearly nothing is lost.

## What you will make

![Two rows of large frames with a ball, a square, and a triangle. The upper row shows the original clip, and the lower row shows the clip after shrinking and rebuilding. They look almost the same](media/preview.png)

![Diagram: a clip goes through the encoder and becomes small compressed frames. The video model works only on these. At the end, the decoder turns them back into a clip](media/overview.png)

The clips now have 64 × 64 pixels, four times as many as before. Still, the video model gets no more work than in chapter 05.

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | build a frame autoencoder, measure what is lost, bring compressed values to a normal range, save compressed clips, and explain time compression |
| **You need** | the video model (chapter 05) and the scores (chapter 06) |
| **You do not need** | a graphics card for this page. The laptop run needs a graphics chip and some hours |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | a video model for large frames | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch07_compress/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we count how much work large frames make (1). Then we build a network that shrinks and rebuilds a frame (2), and train it (3). We bring its values to a normal range (4), and save compressed clips on the disk (5). We look at how large models also compress time (6). At the end, we train a video model on compressed clips (7).

## 1. Large frames are expensive

In chapter 05, a frame had 32 × 32 pixels. With patches of 4 × 4 pixels, that made 64 tokens. What happens with 64 × 64 pixels?

**By hand.** Attention inside one frame compares every token with every other one:

| Frame | Tokens per frame | Pairs per frame |
|---|---|---|
| 32 × 32 | 8 × 8 = 64 | 64 × 64 = 4,096 |
| 64 × 64 | 16 × 16 = 256 | 256 × 256 = 65,536 |

Twice the width gives 4 times the tokens and 16 times the pairs. A real video with 720 × 1,280 pixels would have 57,600 tokens in every single frame.

But look at our frames. Most pixels are black, and most colored pixels look like their neighbors. We store the same information again and again. So let us shrink the frame first.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.world.batches import caption_batch, clip_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score, score_asked
```

From this chapter on, our world can have several objects that bounce off each other. We switch this on with `features = ["collisions"]`. Each clip also has a **caption**, a sentence that says what it shows.

```python
def film_strip(*clips, every=1):
    """Show clips [T, C, H, W] as rows of frames."""
    rows = np.concatenate([grid(to_frames(clip[::every]), len(clip[::every])) for clip in clips])
    plt.figure(figsize=(12, 12 * rows.shape[0] / rows.shape[1]))
    plt.imshow(rows)
    plt.axis("off")
    plt.tight_layout()


torch.manual_seed(1)
crowd = WorldSettings(features=["collisions"], size=64)
clips, captions = caption_batch(1, crowd)
print("a batch of clips:", list(clips.shape))
print("caption:", captions[0])
film_strip(clips[0], every=2)
plt.show()
```

**Expected output:**

```text
a batch of clips: [1, 16, 3, 64, 64]
caption: a blue square and a yellow ball, fast
```

![One row with 8 large frames. Several colored objects move and bounce off each other](media/data.png)

## 2. A network that shrinks and rebuilds

**The idea.** We train two networks together. The **encoder** turns a frame into a few numbers. The **decoder** turns these numbers back into a frame. Both together are called an **autoencoder**. Nobody tells them how to shrink. They only get one task: the frame that comes out must look like the frame that went in.

The few numbers in the middle are called the **latent** of the frame. "Latent" means hidden.

**By hand.** Our tiny frame has 4 pixels in a row. The encoder keeps the average of each pair, and the decoder repeats each average.

| Frame | Latent | Rebuilt | Lost |
|---|---|---|---|
| 1, 1, 0, 0 | 1, 0 | 1, 1, 0, 0 | nothing |
| 1, 0, 1, 0 | 0.5, 0.5 | 0.5, 0.5, 0.5, 0.5 | the pattern |

Half of the numbers are enough for the first frame, because its neighbors are alike. The second frame has fine details, and they are gone. A trained network finds much better rules than an average. But the lesson stays: **we can shrink what repeats itself, and we pay with fine details.**

**The code** uses the convolutions from chapter 03. One layer is new: `GroupNorm` brings the numbers inside the network back to a normal size after each step. We need it for long trainings. Without it, one of our long runs was nearly perfect and then suddenly fell back to black frames. The encoder halves the width and the height twice. So each latent frame has a quarter of the width, a quarter of the height, and 4 numbers per place. The decoder goes the same way back.

```python
import torch
from torch import nn


def conv(before, after, stride=1):
    """A window of 3 x 3 pixels, a normal size, and a bend. A stride of 2 halves the frame."""
    window = nn.Conv2d(before, after, 3, stride, padding=1)
    return nn.Sequential(window, nn.GroupNorm(8, after), nn.SiLU())


class FrameAutoencoder(nn.Module):
    """Shrinks each frame alone: [.., 3, H, W] becomes [.., channels, H / 4, W / 4]."""

    def __init__(self, width=32, channels=4):
        super().__init__()
        w = width
        self.shrink = nn.Sequential(
            conv(3, w), conv(w, 2 * w, 2), conv(2 * w, 4 * w, 2), conv(4 * w, 4 * w),
            nn.Conv2d(4 * w, channels, 3, padding=1),
        )  # fmt: skip
        self.rebuild = nn.Sequential(
            conv(channels, 4 * w), conv(4 * w, 4 * w), nn.Upsample(scale_factor=2),
            conv(4 * w, 2 * w), nn.Upsample(scale_factor=2), conv(2 * w, w),
            nn.Conv2d(w, 3, 3, padding=1),
        )  # fmt: skip
        nn.init.zeros_(self.rebuild[-1].weight)  # the first guess of the decoder is all black
        nn.init.constant_(self.rebuild[-1].bias, -1)
        self.register_buffer("middle", torch.zeros(channels, 1, 1))  # section 4 explains these
        self.register_buffer("spread", torch.ones(channels, 1, 1))

    def encode(self, clips):
        """Clips or pictures to latents in a normal range."""
        latents = self.shrink(clips.flatten(0, -4)).unflatten(0, clips.shape[:-3])
        return (latents - self.middle) / self.spread

    def decode(self, latents):
        """Latents back to clips or pictures."""
        latents = latents * self.spread + self.middle
        return self.rebuild(latents.flatten(0, -4)).unflatten(0, latents.shape[:-3])
```

**The test.** We check the shapes and count the numbers. We also check that each frame is shrunk **alone**: a change in frame 3 may change only latent frame 3.

```python
torch.manual_seed(0)
model = FrameAutoencoder()
latents = model.encode(clips)
print("latents:", list(latents.shape), "| back:", list(model.decode(latents).shape))
print("numbers per frame:", clips[0, 0].numel(), "->", latents[0, 0].numel())

changed = clips.clone()
changed[:, 3] = 0
differs = (model.encode(changed) != latents).flatten(2).any(-1)[0]
print("latent frames that changed:", differs.nonzero().flatten().tolist())
```

**Expected output:**

```text
latents: [1, 16, 4, 16, 16] | back: [1, 16, 3, 64, 64]
numbers per frame: 12288 -> 1024
latent frames that changed: [3]
```

That is 12 times fewer numbers. With patches of 2 × 2, a latent frame gives 8 × 8 = 64 tokens. That is as many as a small frame in chapter 05, and 4 times fewer than before.

**A good first guess helps.** Most of our pixels are black. So we let the decoder start with black frames, and it only has to learn the objects.

Why each frame alone? Later, we want to play in our world. Then every frame must appear at once, without waiting for the next ones. Section 6 shows what other models do.

## 3. Train it

The loss has three parts:

1. **Rebuild.** How far is the rebuilt frame from the original?
2. **Noise.** During training, we add a little noise to the latent. The video model will later make small mistakes. A decoder that has seen noise forgives them.
3. **Size.** A small extra cost for large numbers in the latent. Without it, the encoder could simply shout louder than the noise.

Many large models use a **variational autoencoder (VAE)**. It does the same, but it also learns how much noise each number can bear. Ours uses the same amount everywhere.

```python
def rebuild_loss(model, frames, noise=0.05, size=1e-4):
    """How much is lost when we shrink frames [N, 3, H, W], add noise, and rebuild them."""
    latents = model.shrink(frames)
    rebuilt = model.rebuild(latents + noise * torch.randn_like(latents))
    miss = rebuilt - frames
    return miss.abs().mean() + miss.square().mean() + size * latents.square().mean()


def train_autoencoder(model, make_frames, steps, lr=2e-3):
    """Train on fresh frames [N, 3, H, W]. Then measure the range of the latents."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 5 * (1 - step / steps))
        loss = rebuild_loss(model, make_frames())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no single step may be huge
        optimizer.step()
    set_normal_range(model, make_frames())
    return loss.item()
```

One line is new: `clip_grad_norm_`. It shortens the gradient if it is too long, and is called **gradient clipping**. In our trials without it, some runs took one huge step at the start. After that, they stayed at "everything is black", and the result depended on luck.

`set_normal_range` belongs to section 4, so we write it now and explain it soon.

```python
@torch.no_grad()
def set_normal_range(model, frames):
    """Measure the latents, so that `encode` gives an average of 0 and a spread of 1."""
    latents = model.shrink(frames)
    model.middle.copy_(latents.mean((0, 2, 3)).view(-1, 1, 1))
    model.spread.copy_(latents.std((0, 2, 3)).view(-1, 1, 1))
```

For this page, a small autoencoder and small frames are enough. This takes about half a minute.

```python
small_crowd = WorldSettings(features=["collisions"], frames=4)


def make_frames():
    """32 fresh frames from 8 clips."""
    return caption_batch(8, small_crowd)[0].flatten(0, 1)


torch.manual_seed(0)
autoencoder = FrameAutoencoder(width=16)
train_autoencoder(autoencoder, make_frames, steps=800, lr=4e-3)

torch.manual_seed(1)
clip = caption_batch(1, WorldSettings(features=["collisions"], frames=8))[0]
with torch.no_grad():
    rebuilt = autoencoder.decode(autoencoder.encode(clip))
print("almost nothing is lost:", (rebuilt - clip).square().mean().item() < 0.03)
film_strip(clip[0], rebuilt[0])
plt.show()
```

**Expected output:** `almost nothing is lost: True`

![Two rows with 8 frames each. The upper row is the original. The lower row is rebuilt, with the same objects at the same places and slightly softer edges](media/rebuilt.png)

**Look closely.** The places and the colors are right. If something is wrong, you see it at edges and corners first. That is typical: small details are the first to go.

**How much can we shrink?** More numbers per place keep more details, but give the video model more to learn. The laptop run tries three sizes and measures the `shape` score of the rebuilt clips:

| Numbers per place | `shape` after rebuilding |
|---|---|
| 1 | not yet measured |
| 4 (our choice) | not yet measured |
| 16 | not yet measured |

**Always score the rebuilt clips first.** No video model can be better than its decoder. If rebuilt clips score 0.8, then 0.8 is the limit for everything that follows.

## 4. Bring the latents to a normal range

**The idea.** Flow matching mixes data with noise. The noise has a **spread** of 1: most values lie between -2 and 2. This works well if the data has about the same size. Pixels from -1 to 1 fit well. But the encoder may use any size that it likes.

**By hand.** Half way between noise and data, at flow time 0.5, the mixture is half noise and half data:

| Spread of the latents | Part from the noise | Part from the data | What the model sees |
|---|---|---|---|
| 1 | 0.5 | 0.5 | both |
| 10 | 0.5 | 5 | almost only data |
| 0.1 | 0.5 | 0.05 | almost only noise |

In the last two rows, most flow times are wasted. So we measure the average and the spread of each latent channel once. Then we subtract the average and divide by the spread. The decoder does the reverse. That is what `middle` and `spread` are for.

```python
torch.manual_seed(2)
with torch.no_grad():
    latents = autoencoder.encode(make_frames())
average, spread = latents.mean((0, 2, 3)), latents.std((0, 2, 3))
print("averages near 0:", bool((average.abs() < 0.3).all()))
print("spreads near 1:", bool(((spread > 0.7) & (spread < 1.4)).all()))
```

**Expected output:**

```text
averages near 0: True
spreads near 1: True
```

## 5. Save the compressed clips

**The idea.** The video model sees each clip many times. The encoder never changes any more. So it would do the same work again and again. We let it work **once**, and save the latents in a file. This is a **latent cache**.

Two details matter:

- We save the numbers with 16 bits instead of 32. That halves the file, and the difference is far smaller than the noise that the decoder has seen.
- The file remembers **which** autoencoder made it. Latents from another autoencoder look fine, but they mean something else. So a wrong file must be an error.

```python
import hashlib

import torch

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint


def fingerprint(model):
    """A short text that changes if any weight of the model changes."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode() + value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]
```

Now we can save latents, and read random batches from the file.

```python
@torch.no_grad()
def save_latents(path, autoencoder, make_batch, count, data):
    """Compress at least `count` clips and save them with their labels."""
    latents, labels, saved = [], [], 0
    while saved < count:
        clips, label = make_batch()
        latents.append(autoencoder.encode(clips).to("cpu", torch.float16))
        labels.append(label.cpu())
        saved += len(clips)
    tensors = {"latents": torch.cat(latents)[:count], "labels": torch.cat(labels)[:count]}
    save_checkpoint(path, tensors, {"autoencoder": fingerprint(autoencoder)}, data)


class LatentCache:
    """Random batches of saved latents. Refuses latents of another autoencoder."""

    def __init__(self, path, autoencoder, device="cpu"):
        tensors, facts = load_checkpoint(path)
        if facts["settings"]["autoencoder"] != fingerprint(autoencoder):
            raise ValueError(f"{path} was made by another autoencoder. Make it again")
        self.latents, self.labels, self.device = tensors["latents"], tensors["labels"], device

    def batch(self, count):
        """Latents [B, T, C, H, W] and labels [B]."""
        chosen = torch.randint(len(self.latents), (count,))
        return self.latents[chosen].to(self.device).float(), self.labels[chosen].to(self.device)
```

**The test.** A saved latent must be the same as a fresh one, up to a tiny rounding. And a changed autoencoder must be refused.

```python
import tempfile
from pathlib import Path

settings = WorldSettings(frames=8)
torch.manual_seed(3)
example, label = clip_batch(4, settings)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "latents.safetensors"
    save_latents(path, autoencoder, lambda: (example, label), 4, "practice-world-1")
    cache = LatentCache(path, autoencoder)
    with torch.no_grad():
        fresh = autoencoder.encode(example)
    print("saved is the same as fresh:", torch.allclose(cache.latents.float(), fresh, atol=0.01))
    try:
        LatentCache(path, FrameAutoencoder(width=16))
    except ValueError as error:
        print("another autoencoder:", str(error).split(". ")[-1])
```

**Expected output:**

```text
saved is the same as fresh: True
another autoencoder: Make it again
```

**When is a cache a bad idea?** If you want to change the clips in every step, for example mirror them at random, the encoder must run again. And a cache has a fixed number of clips. Our world could make new ones forever.

## 6. Large models also compress time

Neighboring frames are even more alike than neighboring pixels. So large models also join frames. This is **time compression**. Often, 4 frames become 1 latent frame.

There is a trick with the first frame. It stays alone, and only the following frames are joined in groups of 4. Then a single picture is simply a clip with 1 frame, and the same network can learn from pictures and from videos.

**By hand.** How many latent frames does a clip need?

| Frames | First frame | Groups of 4 | Latent frames |
|---|---|---|---|
| 1 (a picture) | 1 | 0 | 1 |
| 17 | 1 | 4 | 5 |
| 81 | 1 | 20 | 21 |

```python
def latent_frames(frames, group=4):
    """How many latent frames a clip needs. The first frame stays alone."""
    if (frames - 1) % group:
        raise ValueError(f"use 1, {group + 1}, {2 * group + 1}, ... frames")
    return 1 + (frames - 1) // group


print([latent_frames(frames) for frames in (1, 17, 81)])
```

**Expected output:** `[1, 5, 21]`

**What does it cost?** The decoder needs a whole latent frame before it can show anything. With groups of 4 and 10 frames per second, a player would wait 0.4 seconds for the answer to a key press. That is why our world compresses only space.

**Try an open one (optional).** The file [bonus/open_autoencoder.py](bonus/open_autoencoder.py) loads the autoencoder of Wan 2.2. It joins 16 × 16 pixels and 4 frames. You can compare its rebuilt clip with ours. It needs two extra packages and a download of about 3 GB:

```bash
uv run --group compare python chapters/ch07_compress/bonus/open_autoencoder.py
```

## 7. The real run

Now we put everything together, in three steps: train the autoencoder, save the compressed clips, and train the video model of chapter 05 on them. The video model does not change. It only gets frames with 4 channels instead of 3 colors.

The run also measures how much time we save. It compares one training step on latents with one step on the pixels of the same clips.

```python
from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.estimate import seconds_per_step
from flowworld.data.latent_cache import LatentCache, save_latents
from flowworld.flow.paths import flow_loss
from flowworld.models.frame_autoencoder import FrameAutoencoder, train_autoencoder
from flowworld.models.video_dit import VideoDiT


def make_autoencoder(world, steps, channels, device):
    """Train an autoencoder on clips with several objects."""
    crowd = WorldSettings(features=["collisions"], size=world.size, frames=4)
    model = FrameAutoencoder(channels=channels).to(device)
    train_autoencoder(model, lambda: caption_batch(16, crowd, device)[0].flatten(0, 1), steps)
    return model


@torch.no_grad()
def score_rebuilt(model, world, device):
    """Shrink and rebuild 24 new clips with several objects, and score them."""
    crowd, rows = WorldSettings(["collisions"], world.size, world.frames), []
    for seed in range(24):
        clip = make_clip(seed, crowd.features, crowd)
        frames = to_model(clip.frames, device)
        rows.append(score(to_frames(model.decode(model.encode(frames))), clip))
    return {f"rebuilt_{name}": float(np.mean([row[name] for row in rows])) for name in rows[0]}
```

Two helpers answer the questions of this page: how many numbers per place do we need, and how much time do we save?

```python
def compare_sizes(config, device):
    """The `shape` score of rebuilt clips with 1, 4, and 16 numbers per place."""
    scores = {}
    for channels in (1, 4, 16):
        model = make_autoencoder(config.world, config.train.steps // 10, channels, device)
        rebuilt = score_rebuilt(model, config.world, device)
        scores[f"shape_with_{channels}"] = rebuilt["rebuilt_shape"]
    return scores


def pixels_step_time(latent_model, pixel_model, latents, clips):
    """How many times longer a training step takes on pixels than on latents."""
    seconds = []
    for model, data in ((pixel_model, clips), (latent_model, latents)):

        def one_step(model=model, data=data):
            loss = flow_loss(model, data)
            loss.backward()
            loss.item()

        seconds.append(seconds_per_step(one_step))
    return seconds[0] / seconds[1]
```

The next function makes the autoencoder and the latent cache. After a pause, it loads both from the run folder.

```python
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.samplers import generate
from flowworld.train.loop import train
from flowworld.world.batches import LABELS


def prepare(run, config, device):
    """The trained autoencoder, and a cache with a clip for every second training step."""
    path, steps = run.folder / "autoencoder.safetensors", config.train.steps
    if path.exists():
        autoencoder = FrameAutoencoder().to(device)
        autoencoder.load_state_dict(load_checkpoint(path)[0])
    else:
        print("Training the autoencoder ...")
        autoencoder = make_autoencoder(config.world, steps // 10, 4, device)
        save_checkpoint(path, autoencoder.state_dict(), {"channels": 4}, "practice-world-1")
    latents = run.folder / "latents.safetensors"
    if not latents.exists():
        print("Compressing clips ...")
        batch = lambda: clip_batch(16, config.world, device)  # noqa: E731
        save_latents(latents, autoencoder, batch, steps // 2, "practice-world-1")
    return autoencoder, LatentCache(latents, autoencoder, device)


def make_models(config, device):
    """The video model for latents, and one of the same size for pixels."""
    size, world = config.model, config.world
    shared = {"width": size.width, "depth": size.depth, "heads": size.heads}
    shared |= {"frames": world.frames, "attention": size.attention}
    latent = VideoDiT(**shared, size=world.size // 4, patch=size.patch, channels=4)
    return latent.to(device), VideoDiT(**shared, size=world.size, patch=4).to(device)
```

`run_chapter` is nearly the same as in chapter 05. The model learns from `cache.batch`, and every sample goes through the decoder before we look at it.

```python
def run_chapter(argv):
    """Train an autoencoder, save latents, train on them, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch07", device=device, resume=resume, data="practice-world-1")
    autoencoder, cache = prepare(run, config, device)
    model, pixel_model = make_models(config, device)
    wishes = torch.arange(48, device=device) % len(LABELS)
    shape = (48, *cache.latents.shape[1:])
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        latents, label = cache.batch(config.train.batch)
        return label_loss(model, latents, label, config.flow.time_sampling)

    def draw():
        latents = generate(guided(model, wishes, config.flow.guidance), noise, config.flow.steps)
        with torch.no_grad():
            return to_frames(autoencoder.decode(latents))

    def show(step, loss):
        clips = draw()
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], 4, scale=2))
        scores = score_asked(clips, wishes.cpu())
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    train(run, model, make_loss, show)
    clips = draw()
    save_gif(run.samples / "movie.gif", grid(clips[:12], 4, scale=2))
    scores = score_asked(clips, wishes.cpu()) | score_rebuilt(autoencoder, config.world, device)
    scores |= compare_sizes(config, device)
    pixels = clip_batch(4, config.world, device)[0]
    scores["pixels_step_time"] = pixels_step_time(model, pixel_model, cache.batch(4)[0], pixels)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")
```

<details>
<summary>What changed</summary>

**What changed** compared with `run_chapter` in chapter 05:

```diff
 def run_chapter(argv):
-    """Train on clips, save samples, and score the result."""
+    """Train an autoencoder, save latents, train on them, and score the result."""
     config, device, resume = parse_command(argv)
-    run = Run(config, "ch05", device=device, resume=resume, data="practice-world-1")
-    settings, world = config.model, config.world
-    model = make_model(config).to(device)
-    wishes = torch.arange(96, device=device) % len(LABELS)
-    shape = (96, world.frames, 3, world.size, world.size)
+    run = Run(config, "ch07", device=device, resume=resume, data="practice-world-1")
+    autoencoder, cache = prepare(run, config, device)
+    model, pixel_model = make_models(config, device)
+    wishes = torch.arange(48, device=device) % len(LABELS)
+    shape = (48, *cache.latents.shape[1:])
     noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)
     def make_loss():
-        clips, label = clip_batch(config.train.batch, world, device)
-        return label_loss(model, clips, label, config.flow.time_sampling)
+        latents, label = cache.batch(config.train.batch)
+        return label_loss(model, latents, label, config.flow.time_sampling)
 
-    def draw(count=96, guidance=config.flow.guidance):
-        follow = guided(model, wishes[:count], guidance)
-        return to_frames(generate(follow, noise[:count], config.flow.steps))
+    def draw():
+        latents = generate(guided(model, wishes, config.flow.guidance), noise, config.flow.steps)
+        with torch.no_grad():
+            return to_frames(autoencoder.decode(latents))
 
     def show(step, loss):
-        clips = draw(count=24)
-        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], columns=4), world.fps)
-        scores = score_asked(clips, wishes[:24].cpu())
+        clips = draw()
+        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], 4, scale=2))
+        scores = score_asked(clips, wishes.cpu())
         run.log(step, **scores)
     clips = draw()
-    scores = score_asked(clips, wishes.cpu())
-    scores["motion_without_guidance"] = score_asked(draw(guidance=1.0), wishes.cpu())["motion"]
-    if settings.attention == "split":
-        scores["full_attention_time"] = full_attention_time(config, device)
-    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
+    save_gif(run.samples / "movie.gif", grid(clips[:12], 4, scale=2))
+    scores = score_asked(clips, wishes.cpu()) | score_rebuilt(autoencoder, config.world, device)
+    scores |= compare_sizes(config, device)
+    pixels = clip_batch(4, config.world, device)[0]
+    scores["pixels_step_time"] = pixels_step_time(model, pixel_model, cache.batch(4)[0], pixels)
     run.finish(scores)
```

</details>

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch07_compress/summary.py --config chapters/ch07_compress/configs/smoke.toml
```

The quick run trains for only a few steps. So its movie shows only blurry spots. That is normal. This run only shows that everything works.

Then start the real run, with the charger plugged in:

```bash
uv run python chapters/ch07_compress/summary.py --config chapters/ch07_compress/configs/laptop.toml
```

These are its measured scores, as the lowest and highest of 3 seeds. The first column shows the limit that the autoencoder sets:

| Score | Rebuilt clips | Our video model |
|---|---|---|
| `shape` | not yet measured | not yet measured |
| `steady` | not yet measured | not yet measured |
| `motion` | not yet measured | not yet measured |
| `speed_ratio` | not yet measured | not yet measured |

On the pixels of the same clips, one training step takes not yet measured times as long.

## Break it on purpose

We forget the normal range. An encoder may use any unit. So we take our autoencoder and let it use a unit that is 10 times larger: the encoder multiplies by 10, and the decoder divides by 10. The rebuilt frames are **exactly** as good as before.

Then we train a video model on one clip, once with latents in the normal range, and once with the large ones.

**Predict first.** Both models are the same, and both decoders get back the unit that they know. Will both learn the clip?

```python
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.video_dit import VideoDiT


def learn_by_heart(latents, steps=400):
    """Train on the latents of one clip, and make this clip from noise."""
    torch.manual_seed(0)
    model = VideoDiT(width=96, depth=2, heads=4, patch=1, frames=8, size=8, channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 50, 5 * (1 - step / steps))
        loss = flow_loss(model, latents.expand(4, -1, -1, -1, -1), "logit-normal")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(0))
    return generate(model, noise, steps=10)


strips = [rebuilt[0]]
with torch.no_grad():
    latents = autoencoder.encode(clip)
for unit, name in ((1, "normal range"), (10, "10 times larger")):
    made = learn_by_heart(latents * unit) / unit
    with torch.no_grad():
        strips.append(autoencoder.decode(made)[0])
    right = (strips[-1] - rebuilt[0]).square().mean((1, 2, 3)) < 0.05  # one answer per frame
    print(f"{name}: most frames are right: {right.float().mean().item() > 0.5}")
film_strip(*strips)
plt.show()
```

**Expected output:**

```text
normal range: most frames are right: True
10 times larger: most frames are right: False
```

![Three rows with 8 frames each. The first row is the example. The second row, made in the normal range, looks the same. The third row, made with latents that are 10 times larger, shows broken shapes and wrong colors](media/no_range.png)

**Look at the last row.** Nothing crashed, and the autoencoder is perfectly fine. But at nearly every flow time, the large latents drown the noise. So the model hardly practiced the first steps, in which a clip grows out of pure noise.

**How to detect it:** print the average and the spread of the latents before you train. The rebuilt clips cannot show this bug. The loss can: it is far above 2, the value that a new model has on data in the normal range.

**How to fix it:** call `set_normal_range` after training the autoencoder, and use only `encode` and `decode`.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Rebuilt frames stay black | One huge step at the start destroyed the network, or the training is too short | Clip the gradient, use a smaller learning rate, or train longer |
| Rebuilt clips are good, but new clips are broken | The latents are not in the normal range | Print their average and spread |
| An error about another autoencoder | The cache is older than the autoencoder | Delete the cache file, and make it again |
| Small objects lose their corners | The latent is too small | Use more channels, or shrink less |
| The disk is full | Every cached clip takes space | Save fewer clips. One of ours takes 32 KB |

## In real models

Wan 2.2 has an open autoencoder for video. In its file [vae2_2.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/vae2_2.py), look at the class `Wan2_2_VAE`.

- **The same:** an encoder, a decoder, and a list with the average and the spread of each channel. It uses them exactly like our `middle` and `spread`.
- **Different:** it joins 16 × 16 pixels and 4 frames, and it has 48 numbers per place. It learned from real videos with extra losses that care about how a picture looks to people.

## Scale-up path

- **10 times larger:** use a trained open autoencoder instead of your own. Real videos have far more details than our world, and training a good one is a project of its own.
- **100 times larger:** the latents of millions of clips fill many disks. Then the cache is split into many files, and each graphics card reads its own part.

## Recap

- An autoencoder learns to shrink a frame and to rebuild it, and it loses small details first.
- Four times fewer tokens make the attention inside a frame 16 times cheaper.
- The rebuilt clips set the limit for the video model, so score them first.
- Latents must have an average near 0 and a spread near 1, because the noise has them too.
- A latent cache saves work, but it belongs to exactly one autoencoder.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Your rebuilt clips have a `shape` score of 0.8. What does this mean for the video model?

- A. Nothing, because the video model can repair the clips
- B. It can hardly score higher than 0.8, because every clip goes through the decoder
- C. It needs guidance

<details>
<summary>Show the answer</summary>

**B.** The decoder draws the final frames. What it cannot draw, no video model can show. So test the autoencoder first.

</details>

**Question 2.** Why do we divide the latents by their spread?

- A. So that they have about the same size as the noise
- B. So that they need less space on the disk
- C. So that the decoder gets faster

<details>
<summary>Show the answer</summary>

**A.** Flow matching mixes data with noise. If one of them is much larger, the model sees almost only that one at most flow times.

</details>

**Question 3.** A clip has 33 frames. The first stays alone, and the others are joined in groups of 4. How many latent frames are there?

- A. 8
- B. 9
- C. 33

<details>
<summary>Show the answer</summary>

**B.** 1 for the first frame, and 32 / 4 = 8 for the rest.

</details>

**Question 4.** You improved your autoencoder a little. What about the latents that you saved yesterday?

- A. They are still fine, because the shapes are the same
- B. They must be saved again, because the same numbers now mean something else
- C. They must be divided by 2

<details>
<summary>Show the answer</summary>

**B.** Latents belong to exactly one autoencoder. Our cache checks a fingerprint, so it refuses old ones.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Video](../../docs/resources.md#7-video-vaes-3d-tokens-and-full-models): open autoencoders and how they compress time.
- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): other ways to save work.
- [License traps](../../docs/resources.md#15-license-traps): what to check before you reuse a trained network.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
