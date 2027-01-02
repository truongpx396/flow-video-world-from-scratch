# %% [markdown]
# # Chapter 20: Smaller, faster, and out of the door
#
# **In one sentence:** We store a finished model with fewer bits, reuse work between drawing steps, and show the first frame while the rest is still being made.
#
# **Everyday analogy:** When you pack for a trip, most clothes can be squeezed, and nobody will notice. But if you squeeze your glasses, too, you will see everything wrong. Good packing means knowing what must not be squeezed.
#
# ## What you will make
#
# ![Diagram: a finished model becomes smaller with fewer bits, then draws with less work by reusing results, and sends each frame to the viewer at once](media/overview.png)
#
# You will write a layer that needs a sixth of the memory. Then you will find out which few layers must stay as they are.
#
# ## At a glance
#
# | | |
# |---|---|
# | **Reading time** | about {{reading_minutes}} minutes |
# | **You will learn to** | shrink the weights of a model, find its sensitive layers, reuse work between steps, and stream frames |
# | **You need** | the video model (chapter 05), the scores (chapter 06), and the causal model (chapter 11) |
# | **You do not need** | to train again. Everything here happens after the training |
# | **Last checked** | {{last_checked}} |
#
# | Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
# |---|---|---|---|---|
# | `configs/smoke.toml` | shows that everything works | {{result:ch20-smoke.minutes}} | {{result:ch20-smoke.peak_memory_gb}} | none |
# | `configs/laptop.toml` | all ways, with scores for each | {{result:ch20-laptop.minutes}} | {{result:ch20-laptop.peak_memory_gb}} | none |
#
# **How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:
#
# ```bash
# uv run --with jupyterlab jupyter lab chapters/ch20_ship/main.ipynb
# ```
#
# ## 1. A model to ship
#
# Before you make anything smaller, decide what matters. A finished model has four numbers:
#
# | Number | Who cares about it? |
# |---|---|
# | size in memory | everyone with a small graphics card |
# | time for one video | you, because you pay for it |
# | time to the first frame | the viewer, who waits |
# | quality | everyone |
#
# Each trick below improves one of the first three. Each can also harm the last one. So we always measure both sides.
#
# First, we train a small video model. This takes about half a minute.

# %%
import time

import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import mix
from flowworld.flow.samplers import euler_step, generate
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import clip_batch

torch.manual_seed(0)
clips, labels = clip_batch(600, WorldSettings(size=16, frames=8))
model = VideoDiT(width=64, depth=4, heads=4, patch=4, frames=8, size=16)
torch.nn.init.constant_(model.leave.bias, -1.0)  # start with black pictures (chapter 07)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
for step in range(500):
    optimizer.param_groups[0]["lr"] = 2e-3 * min(1, (step + 1) / 30, 3 * (1 - step / 500))
    some, t = torch.randint(500, (16,)), torch.rand(16)
    x_t, way = mix(clips[some], torch.randn(16, 8, 3, 16, 16), t)
    loss = (model(x_t, t, labels[some]) - way).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# %% [markdown]
# **Expected output:** nothing yet. Next, we need three measurements: the error on new clips, a set of videos, and the **flicker**. For the flicker, we compare each video with the one of the original model. How much does the mistake change from one frame to the next? A mistake that stays the same is hard to see. One that jumps is ugly.

# %%
new_clips, new_labels = clips[500:], labels[500:]
noise, times = torch.randn_like(new_clips), torch.rand(100)


@torch.no_grad()
def error(model):
    """The error on new clips. The noise is always the same."""
    x_t, way = mix(new_clips, noise, times)
    return (model(x_t, times, new_labels) - way).square().mean().item()


@torch.no_grad()
def videos(model, steps=20):
    """32 videos. The noise is always the same, so that we can compare."""
    return generate(lambda x, t: model(x, t, new_labels[:32]), noise[:32], steps, euler_step)

# %% [markdown]
# And this is the flicker, in two lines.

# %% tags=["summary"]
def flicker(ours, original):
    """How much the mistake changes from frame to frame, for videos [B, T, C, H, W]."""
    mistake = ours - original
    return (mistake[:, 1:] - mistake[:, :-1]).abs().mean().item()

# %% [markdown]
# Now we note how good the original model is.

# %%
original, original_error = videos(model), error(model)

# %% [markdown]
# ## 2. Fewer bits for each weight
#
# **The idea.** A weight usually has 32 bits. Do we need them all? **Quantization** stores each weight as a small whole number. For a group of neighbors, we also store one scale. The scale times the whole number gives back nearly the old weight.
#
# **By hand.** Four weights: 0.50, −1.27, 0.02, and 0.31. With 8 bits, whole numbers go from −127 to 127.
#
# - The largest weight is 1.27. So the scale is 1.27 / 127 = 0.01.
# - Divide and round: 50, −127, 2, 31.
# - Times 0.01: 0.50, −1.27, 0.02, 0.31. Here, nothing is lost.
#
# With 4 bits, whole numbers go only from −7 to 7:
#
# - The scale is 1.27 / 7 = 0.181.
# - Divide and round: 3, −7, 0, 2.
# - Times 0.181: 0.54, −1.27, 0.00, 0.36. This is only roughly right.
#
# One large weight makes the steps coarse for its whole group. So groups should be small. We use 16 weights per group. The scale has 16 bits, which adds 1 bit per weight.
#
# | Format | Bits per weight, with scales | Compared with 32 bits |
# |---|---|---|
# | 32 bits | 32 | 100% |
# | 8 bits | 9 | 28% |
# | 4 bits | 5 | 16% |

# %% tags=["summary", "export=flowworld/models/quantize.py"]
import copy

import torch
import torch.nn.functional as F
from torch import nn

SENSITIVE = ("enter", "leave", "clock")  # few weights, but everything goes through them
GROUP = 16  # weights that share one scale


class SmallLinear(nn.Module):
    """A finished linear layer with 8 or 4 bits per weight. It cannot learn any more."""

    def __init__(self, layer, bits):
        super().__init__()
        self.bits, self.inputs = bits, layer.in_features
        rows = F.pad(layer.weight.detach().float(), (0, -layer.in_features % GROUP))
        groups = rows.unflatten(1, (-1, GROUP))  # [outputs, groups, 16]
        largest = 2 ** (bits - 1) - 1  # 127 or 7
        scale = groups.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / largest
        self.register_buffer("scale", scale.half())
        numbers = (groups / self.scale.float()).round().clamp(-largest, largest).to(torch.int8)
        if bits == 4:  # two small numbers share one byte
            first, second = (numbers + 8).to(torch.uint8).unflatten(2, (-1, 2)).unbind(dim=3)
            numbers = first + 16 * second
        self.register_buffer("numbers", numbers)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().clone())

    def weight(self):
        """The old weights, nearly."""
        numbers = self.numbers
        if self.bits == 4:
            pair = torch.stack([numbers % 16, numbers // 16], dim=3)
            numbers = pair.flatten(2).to(torch.int8) - 8
        return (numbers * self.scale.float()).flatten(1)[:, : self.inputs]

    def forward(self, x):
        return F.linear(x, self.weight().to(x.dtype), self.bias)

# %% [markdown]
# Now we replace all linear layers of a model. The argument `keep` names the parts that must stay as they are.

# %% tags=["summary", "export=flowworld/models/quantize.py"]
def shrink(model, bits=8, keep=SENSITIVE):
    """A copy of the model with small weights. The parts in `keep` stay as they are."""
    model = copy.deepcopy(model).requires_grad_(False)
    for path, parent in list(model.named_modules()):
        for name, layer in list(parent.named_children()):
            part = f"{path}.{name}".strip(".").split(".")[0]
            if isinstance(layer, nn.Linear) and part not in keep:
                setattr(parent, name, SmallLinear(layer, bits))
    return model


def megabytes(model):
    """The memory for everything that must be loaded."""
    parts = [*model.parameters(), *model.buffers()]
    return sum(part.numel() * part.element_size() for part in parts) / 1e6

# %% [markdown]
# **The tests.** First our example, and then the whole model with 8 bits.

# %%
example = nn.Linear(4, 1, bias=False)
example.weight.data = torch.tensor([[0.50, -1.27, 0.02, 0.31]])
for bits in (8, 4):
    print(f"{bits} bits:", [round(x, 2) for x in SmallLinear(example, bits).weight()[0].tolist()])

eight = shrink(model, bits=8, keep=())
print(f"size with 8 bits: {megabytes(eight) / megabytes(model):.0%}")
print("the error changes by less than 2%:", abs(error(eight) / original_error - 1) < 0.02)

# %% [markdown]
# **Expected output:**
#
# ```text
# 8 bits: [0.5, -1.27, 0.02, 0.31]
# 4 bits: [0.54, -1.27, 0.0, 0.36]
# size with 8 bits: 30%
# the error changes by less than 2%: True
# ```
#
# With 8 bits, you hardly lose anything, and you do not need to choose layers. This is the first thing to try with any large model.
#
# **Smaller does not mean faster.** Our layer turns the small numbers back into normal ones before it calculates. So it saves memory, but it needs a little more time. Special programs can calculate with small numbers directly. For large models, there is one more gain: if the model finally fits on your card, it no longer waits for the memory of the computer.
#
# ## 3. Find the sensitive layers
#
# **The idea.** With 4 bits, the mistakes become real. But not every layer is equally important. We shrink one part at a time, and look at the error.

# %%
harm = {}
parts = ("enter", "leave", "clock", "blocks")
for part in parts:
    keep = tuple(other for other in parts if other != part)
    harm[part] = error(shrink(model, bits=4, keep=keep)) / original_error - 1

weights = sum(layer.weight.numel() for layer in model.blocks.modules()
              if isinstance(layer, nn.Linear))  # fmt: skip
edge = model.enter.weight.numel()
print(f"weights in the blocks: {weights}, in the first layer: {edge}")
print("the first layer hurts more than all blocks together:", harm["enter"] > harm["blocks"])

# %% [markdown]
# **Expected output:**
#
# ```text
# weights in the blocks: 294912, in the first layer: 3072
# the first layer hurts more than all blocks together: True
# ```
#
# The first layer has only one hundredth of the weights, but shrinking it does more harm than shrinking all blocks. Everything that the model sees goes through this layer. A mistake here reaches every later layer. The last layer writes the pixels, so its mistakes go directly into the picture.
#
# So we keep these few layers as they are. This costs nearly nothing.

# %%
careful = shrink(model, bits=4)
print(f"size with 4 bits, with care: {megabytes(careful) / megabytes(model):.0%}")
print("the error grows by less than 25%:", error(careful) / original_error < 1.25)

# %% [markdown]
# **Expected output:**
#
# ```text
# size with 4 bits, with care: 22%
# the error grows by less than 25%: True
# ```
#
# Is a larger error of this size good enough? The number alone cannot tell you. Look at the videos, and use the scores from chapter 06. For a tiny model like ours, 4 bits hurt more than for large ones, which have more weights that can help each other.
#
# ## 4. Do not calculate the same thing twice
#
# **The idea.** Drawing takes many steps, and neighboring steps are similar. So maybe we can reuse something. This is a **step cache**:
#
# 1. Always calculate the first block. It is cheap, compared with all of them.
# 2. Compare what it added with what it added at the last full step.
# 3. Nearly the same? Then skip all other blocks, and reuse what they added last time.
# 4. Clearly different? Then calculate everything, and remember it.
#
# **By hand.** At the last full step, the first block added 2.0, −1.0, and 1.0. Now it adds 2.1, −1.0, and 0.9.
#
# - The average change: (0.1 + 0 + 0.1) / 3 = 0.067
# - The average size before: (2 + 1 + 1) / 3 = 1.333
# - The relative change: 0.067 / 1.333 = 5%
#
# With a limit of 10%, we reuse. With a limit of 2%, we calculate everything.

# %% tags=["summary", "export=flowworld/flow/step_cache.py"]
import torch

from flowworld.models.dit import from_patches, to_patches


def first_block(model, x_t, t, label):
    """The start of a video model. Returns the tokens before and after block 0."""
    clips, frames = x_t.shape[:2]
    condition = model.describe(t.view(clips, -1).expand(clips, frames), label)
    tokens = to_patches(x_t.flatten(0, 1), model.patch).unflatten(0, (clips, frames))
    start = model.enter(tokens) + model.places + model.moments[:frames]
    return start, model.one_block(0, model.blocks[0], start, condition), condition

# %% [markdown]
# The cache itself looks like a model from outside. So every sampler can use it.

# %% tags=["summary", "export=flowworld/flow/step_cache.py"]
class StepCache:
    """Use it like the video model. It skips most blocks if the first one says that little changed.

    With guidance, use one cache for the questions with a label, and one for those without.
    """

    def __init__(self, model, limit=0.05):
        self.model, self.limit = model, limit
        self.start_again()

    def start_again(self):
        """Forget the last video."""
        self.first = self.rest = None  # what the first block added, and what the others added
        self.full = self.reused = 0  # how often we did what

    def little_changed(self, first):
        """Compare with the last full step."""
        if self.first is None or self.first.shape != first.shape:
            return False
        change = (first - self.first).abs().mean() / self.first.abs().mean()
        return change.item() < self.limit

    @torch.no_grad()
    def __call__(self, x_t, t, label=None):
        if t.max() == 0:  # pure noise: a new video begins
            self.start_again()
        model = self.model
        start, x, condition = first_block(model, x_t, t, label)
        first = x - start
        if self.little_changed(first):
            self.reused += 1
        else:
            end = x
            for number, block in enumerate(model.blocks[1:], start=1):
                end = model.one_block(number, block, end, condition)
            self.first, self.rest, self.full = first, end - x, self.full + 1
        pictures = model.leave(model.norm(x + self.rest)).flatten(0, 1)
        return from_patches(pictures, model.patch, *x_t.shape[-2:]).unflatten(0, x_t.shape[:2])

# %% [markdown]
# **The test.** With a limit of 0, nothing is reused, and the videos must be the same as before. Then we allow a small change.
#
# There is one more comparison, and many people forget it. If the cache does 12 full steps, we could also simply draw with 12 steps. **A trick must beat the simple way.**

# %%
def draw_with_cache(limit):
    """20 steps for the same 32 videos as before."""
    cache = StepCache(model, limit)
    return generate(lambda x, t: cache(x, t, new_labels[:32]), noise[:32], 20, euler_step), cache


same, _ = draw_with_cache(limit=0)
print("limit 0 changes nothing:", torch.allclose(same, original, atol=1e-4))

ours, cache = draw_with_cache(limit=0.05)
print("some steps were reused:", cache.reused > 0, "| all steps:", cache.full + cache.reused)
fewer = videos(model, steps=cache.full)
far = [(one - original).abs().mean().item() for one in (ours, fewer)]
print("simply using fewer steps is closer to the original:", far[1] < far[0])

# %% [markdown]
# **Expected output:**
#
# ```text
# limit 0 changes nothing: True
# some steps were reused: True | all steps: 20
# simply using fewer steps is closer to the original: True
# ```
#
# **So here, the famous trick loses.** Our model draws nearly straight paths, and 12 steps are enough for it. Large models often need 50 steps, and between them less changes. For those, papers report a clear gain. Test it for your model, and always against fewer steps. The stretch exercise shows a small change that makes the cache win here, too. If you have a few-step model from chapter 14, there is nothing left to reuse.
#
# ## 5. Show the first frame at once
#
# **The idea.** A normal video model finishes all frames at the same moment. So the viewer waits for the whole video. The causal model from chapter 11 finishes one frame after the other. We can show each one at once. This is called **streaming**. The total time does not change, but the **time to first frame** does.
#
# **By hand.** A video has 16 frames, and each one needs 50 ms.
#
# - All at once: the viewer waits 16 × 50 = 800 ms.
# - Streaming: the first frame comes after 50 ms.
# - Shown at 10 frames per second, each frame stays for 100 ms. So the model is always ahead, and the video never stops.
#
# In Python, a function that hands out results one by one uses `yield`.

# %% tags=["summary"]
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import CausalDiT


def stream(model, start, frames, steps=4):
    """Continue `start` [B, 1, C, H, W], and hand out each new frame as soon as it is ready."""
    world = World(model, steps)
    world.read(start)
    for number in range(1, frames):
        frame = world.draw(torch.randn_like(start[:, 0]))
        yield frame[:, 0]  # the viewer sees it now
        if number + 1 < frames:
            world.read(frame)


def waiting_times(model, start, frames):
    """Seconds until the first frame, and until the last one."""
    begin, moments = time.perf_counter(), []
    for frame in stream(model, start, frames):
        frame.sum().item()  # wait until a graphics card has finished
        moments.append(time.perf_counter() - begin)
    return moments[0], moments[-1]

# %% [markdown]
# For this test, the model does not need any training, because we measure only the time.

# %%
causal = CausalDiT(width=64, depth=4, heads=4, patch=4, window=8, size=16)
waiting_times(causal, new_clips[:1, :1], 3)  # the first call is always slower
first, last = waiting_times(causal, new_clips[:1, :1], 17)
print("the first of 16 frames comes in less than a quarter of the time:", first < last / 4)

# %% [markdown]
# **Expected output:** `the first of 16 frames comes in less than a quarter of the time: True`
#
# The live demo works in this way. The server in [server.py](../../flowworld/play/server.py) sends each frame to your browser, and shows the frame rate and the response delay. Try it with `uv run flowworld play`.
#
# **What about compressed video?** If your model works with an autoencoder that joins several frames (chapter 07), you can only show whole groups of frames. Then the time to first frame is the time for one group.
#
# ## The program for videos
#
# Now we compare all ways with a larger model, and with the scores from chapter 06.

# %% tags=["summary"]
import time
from types import SimpleNamespace

import numpy as np

from flowworld.core.estimate import in_words, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import euler_step, generate
from flowworld.flow.step_cache import StepCache
from flowworld.models.quantize import megabytes, shrink
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import LABELS, clip_batch, to_frames
from flowworld.world.scores import score


def teach(model, config, device, run=None):
    """The usual training. Without a `run`, it only measures the seconds for one step."""
    settings, steps = config.train, config.train.steps
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)

    def one_step(step=0):
        optimizer.param_groups[0]["lr"] = (
            settings.lr * min(1, (step + 1) / 100, 5 * (1 - step / steps)))
        clips, labels = clip_batch(settings.batch, config.world, device)
        t = pick_times(len(clips), config.flow.time_sampling, device)
        x_t, way = mix(clips, torch.randn_like(clips), t)
        loss = (model(x_t, t, labels) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    if run is None:
        return seconds_per_step(one_step, warmup=1, repeats=3)
    for step in run.steps(model, optimizer):  # saves regularly, and stops at the time limit
        run.log(step, loss=one_step(step))

# %% [markdown]
# Each way of drawing gets the same labels and the same noise. We note the size, the time, the scores, and the flicker.

# %% tags=["summary"]
def exam(draw, config, device, count=48):
    """Videos with fixed labels and noise, their scores, and the seconds for 16 videos."""
    world, dice = config.world, torch.Generator().manual_seed(12345)
    labels = torch.arange(count, device=device) % len(LABELS)
    shape = (count, world.frames, 3, world.size, world.size)
    noise, parts, seconds = torch.randn(shape, generator=dice).to(device), [], []
    for some, names in zip(noise.split(16), labels.split(16), strict=True):
        begin = time.perf_counter()
        parts.append(draw(some, names))
        parts[-1].sum().item()  # wait until the result is there
        seconds.append(time.perf_counter() - begin)
    rows, ours = [], torch.cat(parts)
    for clip, label in zip(to_frames(ours), labels.tolist(), strict=True):
        color, shape = LABELS[label].split()
        true = SimpleNamespace(objects=[{"color": color, "shape": shape}], wall=(0, 0),
                               velocities=np.array([[[1.75, 0.0]]]))  # fmt: skip
        rows.append(score(clip, true))
    scores = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
    return ours, scores | {"seconds": sorted(seconds)[len(seconds) // 2]}

# %% [markdown]
# These are the ways that we compare.

# %% tags=["summary"]
def all_ways(model, steps):
    """For each way: the model whose size counts, and a function that draws."""
    def plain(model, steps):
        return lambda x, y: generate(lambda z, t: model(z, t, y), x, steps, euler_step)

    def cached(limit):
        cache = StepCache(model, limit)
        return lambda x, y: generate(lambda z, t: cache(z, t, y), x, steps, euler_step)

    small = {"8_bits": shrink(model, 8, keep=()), "4_bits": shrink(model, 4),
             "4_bits_everywhere": shrink(model, 4, keep=())}  # fmt: skip
    ways = {"original": (model, plain(model, steps))}
    ways |= {name: (one, plain(one, steps)) for name, one in small.items()}
    ways |= {f"cache_{limit}": (model, cached(limit / 100)) for limit in (5, 10)}
    return ways | {"half_the_steps": (model, plain(model, max(1, steps // 2)))}

# %% [markdown]
# The main function trains one model, and then looks at it in all ways.

# %% tags=["summary"]
def run_chapter(argv):
    """Train once, then measure each way."""
    config, device, resume = parse_command(argv)
    size, world = config.model, config.world
    run = Run(config, "ch20", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown after 5 steps | download: none | cost: none", flush=True)
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model = VideoDiT(*shape).to(device)
    nn.init.constant_(model.leave.bias, -1.0)
    minutes = 1.1 * teach(copy.deepcopy(model), config, device) * config.train.steps / 60
    print(f"Expected time: about {in_words(minutes)}", flush=True)
    teach(model, config, device, run)
    model.requires_grad_(False)
    rows, original = {}, None
    for name, (loaded, draw) in all_ways(model, config.flow.steps).items():
        draw(torch.randn(1, *(world.frames, 3, world.size, world.size), device=device),
             torch.zeros(1, dtype=torch.long, device=device))  # fmt: skip
        ours, row = exam(draw, config, device)
        original = ours if original is None else original
        row |= {"mb": megabytes(loaded), "flicker": flicker(ours, original)}
        rows[name] = row
        print(f"{name}: {row}", flush=True)
        run.meter.look()
    causal = CausalDiT(*shape[:4], window=world.frames, size=world.size).to(device)
    start = torch.zeros(1, 1, 3, world.size, world.size, device=device)
    waiting_times(causal, start, 3)
    first, last = waiting_times(causal, start, world.frames + 1)
    results = {f"{name}_{key}": x for name, row in rows.items() for key, x in row.items()}
    results |= {"stream_first_ms": 1000 * first, "stream_last_ms": 1000 * last}
    run.finish({name: x for name, x in results.items() if np.isfinite(x)})

# %% [markdown]
# Only the start of the program is missing.

# %% tags=["summary"]
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))

# %% [markdown]
# Try it in a terminal, from the project folder:
#
# ```bash
# uv run python chapters/ch20_ship/summary.py --config chapters/ch20_ship/configs/smoke.toml
# ```
#
# The results of the laptop settings. The time is for 16 videos:
#
# | | Size, in MB | Seconds | `shape` | `motion` | Flicker |
# |---|---|---|---|---|---|
# | original | {{result:ch20-laptop.original_mb}} | {{result:ch20-laptop.original_seconds}} | {{result:ch20-laptop.original_shape}} | {{result:ch20-laptop.original_motion}} | 0 |
# | 8 bits everywhere | {{result:ch20-laptop.8_bits_mb}} | {{result:ch20-laptop.8_bits_seconds}} | {{result:ch20-laptop.8_bits_shape}} | {{result:ch20-laptop.8_bits_motion}} | {{result:ch20-laptop.8_bits_flicker}} |
# | 4 bits, with care | {{result:ch20-laptop.4_bits_mb}} | {{result:ch20-laptop.4_bits_seconds}} | {{result:ch20-laptop.4_bits_shape}} | {{result:ch20-laptop.4_bits_motion}} | {{result:ch20-laptop.4_bits_flicker}} |
# | step cache, limit 5% | {{result:ch20-laptop.cache_5_mb}} | {{result:ch20-laptop.cache_5_seconds}} | {{result:ch20-laptop.cache_5_shape}} | {{result:ch20-laptop.cache_5_motion}} | {{result:ch20-laptop.cache_5_flicker}} |
# | step cache, limit 10% | {{result:ch20-laptop.cache_10_mb}} | {{result:ch20-laptop.cache_10_seconds}} | {{result:ch20-laptop.cache_10_shape}} | {{result:ch20-laptop.cache_10_motion}} | {{result:ch20-laptop.cache_10_flicker}} |
# | half of the steps | {{result:ch20-laptop.half_the_steps_mb}} | {{result:ch20-laptop.half_the_steps_seconds}} | {{result:ch20-laptop.half_the_steps_shape}} | {{result:ch20-laptop.half_the_steps_motion}} | {{result:ch20-laptop.half_the_steps_flicker}} |
#
# **A flicker of 0 in the rows of the step cache is a warning.** It means that the cache never reused a step, so it saved nothing. This happened on a free graphics card (a T4) with the limit of 5%. This limit was fine for the tiny model above, so the right limit depends on the model. With 10%, the cache did help there:
#
# | On a T4 | Seconds | Flicker |
# |---|---|---|
# | original | {{result:ch20-t4.original_seconds}} | 0 |
# | step cache, limit 10% | {{result:ch20-t4.cache_10_seconds}} | {{result:ch20-t4.cache_10_flicker}} |
# | half of the steps | {{result:ch20-t4.half_the_steps_seconds}} | {{result:ch20-t4.half_the_steps_flicker}} |
#
# But simply using half of the steps was faster, and its flicker was not stronger. So the simple way wins again.
#
# With streaming, the first frame comes after {{result:ch20-laptop.stream_first_ms}} ms, and the last one after {{result:ch20-laptop.stream_last_ms}} ms.
#
# ## Break it on purpose
#
# We want the smallest model of all. So we also shrink the sensitive layers: `keep=()`. They have only few weights, so what could go wrong?
#
# **Predict first.** How much smaller does the model become? What will you see in the videos?

# %%
import matplotlib.pyplot as plt

from flowworld.world.batches import grid, to_frames

greedy = shrink(model, bits=4, keep=())
made = {"4 bits, with care": videos(careful), "4 bits everywhere": videos(greedy)}
saved = 1 - megabytes(greedy) / megabytes(careful)
print("it saves less than a quarter of the small model:", saved < 0.25)
print("the error grows by more than 40%:", error(greedy) / original_error > 1.4)
jumps = [flicker(ours, original) for ours in made.values()]
print("the flicker is more than 1.4 times as strong:", jumps[1] > 1.4 * jumps[0])

rows = {"original video": original[2]}
rows |= {f"mistakes of {name}, 5 times as bright": 10 * (ours[2] - original[2]).abs() / 2 - 1
         for name, ours in made.items()}  # fmt: skip
figure, axes = plt.subplots(3, 1, figsize=(7, 3.6))
for axis, (name, frames) in zip(axes, rows.items(), strict=True):
    axis.imshow(grid(to_frames(frames), columns=8))
    axis.set_title(name, fontsize=9)
    axis.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Expected output:**
#
# ```text
# it saves less than a quarter of the small model: True
# the error grows by more than 40%: True
# the flicker is more than 1.4 times as strong: True
# ```
#
# ![Three rows with the 8 frames of one video. The first row is the original. The other two show only the mistakes, made brighter. With care, they are few and dark. With 4 bits everywhere, there are many bright spots, and they change from frame to frame](media/flicker.png)
#
# Our tiny model draws rough videos even before we touch it. So the picture shows only what the small numbers have changed.
#
# **You saved a few kilobytes, and got mistakes that jump from frame to frame.** In a single picture, you may not notice them. In a video, they flicker.
#
# **How to detect it:** compare with the videos of the original model, with the same noise. And look at moving videos, not at single frames.
#
# **How to fix it:** shrink one part at a time, as in section 3. Keep the parts that hurt most. They are nearly always small: the first layer, the last layer, and the clock.
#
# ## Common problems
#
# | What you see | Why | What to do |
# |---|---|---|
# | The small model is slower than the large one | The weights are turned back into normal numbers at each step | Use a library with special programs, or accept it, if memory was the problem |
# | The model file is small, but the memory is still full | The tokens inside the model need memory, too, and they are not smaller | Use smaller batches, or shorter videos |
# | The first video is fine, and the second one is strange | The step cache still knows the last video | Call `start_again` before each new video |
# | The cache never reuses anything | The limit is too low for this model | Raise it step by step, and watch `cache.reused` and the flicker |
# | With guidance, the cache never reuses anything | It compares the question with a label to the one without | Use two caches |
# | The stream stops again and again | The model needs longer for a frame than the viewer watches it | Use fewer steps, or show fewer frames per second |
#
# ## In real models
#
# The step cache is in the library [diffusers](https://github.com/huggingface/diffusers/blob/main/src/diffusers/hooks/first_block_cache.py). Look for `_should_compute_remaining_blocks`. It compares the change of the first block with a `threshold`, which is 0.05 if you do not choose another one.
#
# - **The same:** the first block decides, and the sum of all other changes is reused.
# - **Different:** it works for many models, because it hooks into their blocks from outside.
#
# [TeaCache](https://arxiv.org/abs/2411.19108) skips even the first block. It guesses from the input how much will change.
#
# For fewer bits, see the program that prepares many open models for home computers, in [this converter](https://github.com/city96/ComfyUI-GGUF/blob/main/tools/convert.py). It never shrinks very small tables, and `keys_hiprec` lists names that must stay exact. For your own projects, try [torchao](https://github.com/pytorch/ao).
#
# ## Scale-up path
#
# - **A model that nearly fits on your card:** try 8 bits first. It takes one line with a library.
# - **A model that is far too large:** use 4 bits with care, and let the text reader wait in the memory of the computer.
# - **Many viewers:** now the cost per video matters most. A few-step model (chapter 14) saves more than any trick on this page.
#
# ## Recap
#
# - Quantization stores small whole numbers and a scale for each group, and 8 bits are nearly free.
# - A few layers are sensitive, and they hold so few weights that you can leave them alone.
# - A step cache reuses the work of similar steps, but it must beat simply using fewer steps.
# - Streaming does not make the model faster, but the viewer waits much less.
# - Every trick has a price in quality, so measure it with the same noise and look at moving videos.
#
# ## Check yourself
#
# Think of your answer first, then open the solution.
#
# {{quiz}}
#
# ## Exercises
#
# Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).
#
# ## Further reading
#
# - [Efficiency: train and sample faster](../../docs/resources.md#11-efficiency-train-and-sample-faster): caches, and tools for smaller models.
# - [Autoregressive video and world models](../../docs/resources.md#8-autoregressive-video-and-world-models): models that are made for streaming.
# - [Evaluation](../../docs/resources.md#13-evaluation): how to notice what a trick has cost.
#
# ## Feedback
#
# Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
