"""Generated from chapters/ch20_ship/main.py. Edit that file instead.

Run: python chapters/ch20_ship/summary.py --config chapters/ch20_ship/configs/smoke.toml
"""

def flicker(ours, original):
    """How much the mistake changes from frame to frame, for videos [B, T, C, H, W]."""
    mistake = ours - original
    return (mistake[:, 1:] - mistake[:, :-1]).abs().mean().item()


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


import torch

from flowworld.models.dit import from_patches, to_patches


def first_block(model, x_t, t, label):
    """The start of a video model. Returns the tokens before and after block 0."""
    clips, frames = x_t.shape[:2]
    condition = model.describe(t.view(clips, -1).expand(clips, frames), label)
    tokens = to_patches(x_t.flatten(0, 1), model.patch).unflatten(0, (clips, frames))
    start = model.enter(tokens) + model.places + model.moments[:frames]
    return start, model.one_block(0, model.blocks[0], start, condition), condition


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


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
