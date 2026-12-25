"""Generated from chapters/ch11_causal/main.py. Edit that file instead.

Run: python chapters/ch11_causal/summary.py --config chapters/ch11_causal/configs/smoke.toml
"""

import torch
from torch import nn

from flowworld.models.attention import Attention, fast_attention
from flowworld.models.rope import turn, turn_angles
from flowworld.models.video_dit import VideoDiT


class Recent:
    """A rule: each frame may look at itself and at the frames just before it."""

    def __init__(self, window):
        self.window = window

    def __call__(self, now, then):
        """May frame number `now` look at frame number `then`?"""
        return (then <= now) & (now - then < self.window)


class Past:
    """What the time layers remember about finished frames."""

    def __init__(self):
        self.frames = 0  # how many frames we have read
        self.keep = False  # are we reading right now?
        self.notes = {}  # for each time layer: keys, values, and their frame numbers


def use_notes(layer, past, key, value, numbers):
    """Join old and new keys and values, and say who may look at whom. Reading adds notes."""
    now, then = numbers[:, None], numbers
    look = layer.rule(now, then) if past.keep else now == then  # noisy frames stay alone
    if layer in past.notes:
        old_key, old_value, old = past.notes[layer]
        if past.keep:  # throw away what is too old for the new frame
            near = layer.rule(numbers[0], old)
            old_key, old_value, old = old_key[..., near, :], old_value[..., near, :], old[near]
        look = torch.cat([layer.earlier(now, old), look], dim=1)
        key, value = torch.cat([old_key, key], dim=-2), torch.cat([old_value, value], dim=-2)
        then = torch.cat([old, numbers])
    if past.keep:
        past.notes[layer] = key, value, then
    return key, value, then, look


class CausalAttention(Attention):
    """Attention over time [.., T, D] that never looks into the future."""

    def __init__(self, width, heads, rule):
        super().__init__(width, heads)
        self.rule = rule

    def earlier(self, now, then):
        """Which notes may a frame look at?"""
        return self.rule(now, then) & (then < now)

    def forward(self, x, numbers, past=None):
        """`numbers` says which frame of the video each of the T frames is."""
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)  # each [.., heads, T, D / heads]
        then, look = numbers, self.rule(numbers[:, None], numbers)
        if past is not None:
            key, value, then, look = use_notes(self, past, key, value, numbers)
        query, key = self.turn(query, numbers), self.turn(key, then)
        answer = fast_attention(query, key, value, look.to(x.device))
        return self.out(answer.transpose(-3, -2).flatten(-2))

    def turn(self, x, numbers):
        """Rotary positions (chapter 05). Only the distance between two frames matters."""
        return turn(x, turn_angles(numbers[:, None], x.shape[-1]).to(x.device))


class CausalDiT(VideoDiT):
    """The video model of chapter 05, but it makes one frame after the other."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, window=16, size=32, channels=3,
                 rule=None, first_guess=-1.0):  # fmt: skip
        super().__init__(width, depth, heads, patch, window, size, time_positions=False,
                         channels=channels)  # fmt: skip
        self.moments = nn.Parameter(torch.zeros(1, 1, width), requires_grad=False)
        for block in self.blocks[1::2]:  # the time layers
            block.ask = CausalAttention(width, heads, rule or Recent(window))
        nn.init.constant_(self.leave.bias, first_guess)  # black pixels, as in chapter 10

    def forward(self, x_t, t, past=None, first=None, keep=False, hints=None):
        """`first` is the number of the first frame in `x_t` [B, T, C, H, W]. `t` is [B, T].

        `keep` reads finished frames into the past. `hints` are extra facts for each frame.
        """
        if first is None:
            first = past.frames if past else 0
        self.numbers, self.past = first + torch.arange(x_t.shape[1]), past
        if past:
            past.keep = keep
        answer = super().forward(x_t, t, hints)
        if past and keep:
            past.frames = first + x_t.shape[1]
        return answer

    def one_block(self, number, block, x, condition):
        if number % 2 == 0:  # space: nothing new
            return super().one_block(number, block, x, condition)
        x = x.transpose(1, 2)  # time: the block hands the last two things on to its attention
        return block(x, condition[:, None], self.numbers, self.past).transpose(1, 2)


import torch

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.causal_dit import Past


def true_past_loss(model, clips, hints=None, times="logit-normal"):
    """The flow matching loss for the next frame, after the true frames before it."""
    past = Past()
    finished = torch.ones(clips.shape[:2], device=clips.device)  # flow time 1
    model(clips, finished, past, keep=True, hints=hints)
    return next_frame_loss(model, clips, past, hints, times)


def next_frame_loss(model, clips, past, hints=None, times="logit-normal"):
    """Draw all frames [B, T, C, H, W], each one after the notes that `past` has about it."""
    shape, frames = clips.shape[:2], clips.flatten(0, 1)  # treat each frame as one example
    t = pick_times(len(frames), times, clips.device)
    x_t, velocity = mix(frames, torch.randn_like(frames), t)
    answer = model(x_t.unflatten(0, shape), t.unflatten(0, shape), past, first=0, hints=hints)
    return (answer - velocity.unflatten(0, shape))[:, 1:].square().mean()


class World:
    """A video that goes on, one frame at a time."""

    def __init__(self, model, steps=4):
        self.model, self.steps, self.past = model, steps, Past()

    @torch.no_grad()
    def read(self, frames, hints=None):
        """Remember finished frames [B, T, C, H, W]."""
        finished = torch.ones(frames.shape[:2], device=frames.device)
        self.model(frames, finished, self.past, keep=True, hints=hints)

    @torch.no_grad()
    def draw(self, noise, hints=None):
        """Turn noise [B, C, H, W] into the next frame [B, 1, C, H, W]."""

        def velocity(x, t):
            return self.model(x[:, None], t[:, None], self.past, hints=hints)[:, 0]

        return generate(velocity, noise, self.steps)[:, None].clamp(-1, 1)


def roll_out(model, start, frames, steps=4, hints=None, noise=None, cached=True):
    """Continue `start` [B, P, C, H, W] one frame at a time, until there are `frames` frames.

    `cached=False` reads the whole past again for each frame. It is slow, and only for tests.
    """
    given, clip, world = start.shape[1], start, World(model, steps)
    if noise is None:
        noise = torch.randn(len(start), frames - given, *start.shape[2:], device=start.device)

    def part(first, last):
        return None if hints is None else hints[:, first:last]

    if cached:
        world.read(start, part(0, given))
    for number in range(given, frames):
        if not cached:
            world = World(model, steps)
            world.read(clip, part(0, number))
        new = world.draw(noise[:, number - given], part(number, number + 1))
        clip = torch.cat([clip, new], dim=1)
        if cached and number + 1 < frames:
            world.read(new, part(number, number + 1))
    return clip


import time

import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.rollout import roll_out, true_past_loss
from flowworld.models.causal_dit import CausalDiT
from flowworld.train.loop import announce
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import clip_batch, grid, label_of, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_asked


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


class Exam:
    """The same starting pictures and noise for every check."""

    def __init__(self, config, device, count=64):
        world = config.world
        real = [make_clip(seed, world.features, world) for seed in range(count)]  # not in training
        self.labels = [label_of(clip) for clip in real]
        self.start = to_model(np.stack([clip.frames[:1] for clip in real]), device)
        self.steps, shape = config.flow.steps, (count, 3 * world.frames, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def draw(self, model, frames, count=64):
        start, noise = self.start[:count], self.noise[:count, 1:frames]
        return to_frames(roll_out(model, start, frames, self.steps, noise=noise))


def grade(exam, model, frames):
    """Scores at the training length and for the last part of a long video. Also the speed."""
    begin = time.perf_counter()
    clips = exam.draw(model, 3 * frames)
    speed = 2 * len(clips) * frames / (time.perf_counter() - begin)
    scores = score_asked(clips[:, :frames], exam.labels)
    late = score_asked(clips[:, 2 * frames :], exam.labels)
    scores |= {f"{name}_late": late[name] for name in ("shape", "motion")}
    return {**scores, "frames_per_second": speed}, clips


def run_chapter(argv):
    """Train a model that makes one frame after the other, and score its videos."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch11", device=device, resume=resume, data="practice-world-1")
    size, world = config.model, config.world
    model = CausalDiT(
        size.width, size.depth, size.heads, size.patch, world.frames, world.size
    ).to(device)  # fmt: skip
    exam = Exam(config, device)

    def make_loss():
        clips, _ = clip_batch(config.train.batch, world, device)
        return true_past_loss(model, clips, times=config.flow.time_sampling)

    def show(step, loss, model):
        clips = exam.draw(model, world.frames, count=12)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips, columns=4), world.fps)
        scores = score_asked(clips, exam.labels[:12])
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    model = train(run, model, make_loss, show)
    scores, clips = grade(exam, model, world.frames)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
