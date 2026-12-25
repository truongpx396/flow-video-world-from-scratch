"""Generated from chapters/ch05_video/main.py. Edit that file instead.

Run: python chapters/ch05_video/summary.py --config chapters/ch05_video/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.dit import to_patches
from flowworld.world.batches import LABELS, clip_batch, grid, save_gif, to_frames
from flowworld.world.scores import score_asked


import torch


def turn_angles(positions, width):
    """The angle of each arrow. `positions` is [N, axes]. Two numbers make one arrow."""
    arrows, axes = width // 2, positions.shape[1]
    shares = [arrows // axes] * axes  # the axes share the arrows
    shares[0] += arrows - sum(shares)
    parts = []
    for axis, count in enumerate(shares):
        speeds = 100 ** -(torch.arange(count) / count)  # from 1 down to nearly 1/100
        parts.append(positions[:, axis, None] * speeds)
    return torch.cat(parts, dim=1)


def turn(x, angles):
    """Turn each pair of numbers in `x` [.., N, width] by its angle [N, width / 2]."""
    across, up = x[..., ::2], x[..., 1::2]
    turned = across * angles.cos() - up * angles.sin(), across * angles.sin() + up * angles.cos()
    return torch.stack(turned, dim=-1).flatten(-2)


import torch
from torch import nn

from flowworld.models.conv_net import waves
from flowworld.models.dit import DiT, from_patches, to_patches
from flowworld.models.rope import turn, turn_angles


class Turner(nn.Module):
    """Turns queries and keys by the angles of their positions [N, axes]."""

    def __init__(self, positions, width):
        super().__init__()
        self.register_buffer("angles", turn_angles(positions, width), persistent=False)

    def forward(self, x):
        return turn(x, self.angles[: x.shape[-2]])  # shorter clips use only the first angles


class VideoDiT(DiT):
    """A diffusion transformer that predicts the velocity of clips [B, T, C, H, W]."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, labels=12,
                 attention="split", time_positions=True, channels=3):  # fmt: skip
        super().__init__(width, depth, heads, patch, size, labels, channels=channels)
        self.attention = attention
        side = torch.arange(size // patch)
        frame = torch.arange(frames) * time_positions  # all 0 without time positions
        moments = waves(frame / frames, width)[:, None]  # one pattern for each frame
        self.moments = nn.Parameter(moments, requires_grad=time_positions)
        self.turn_space = Turner(torch.cartesian_prod(side, side), width // heads)
        self.turn_time = Turner(frame[:, None], width // heads)
        self.turn_all = Turner(torch.cartesian_prod(frame, side, side), width // heads)

    def forward(self, x_t, t, label=None):
        clips, frames, _, height, width = x_t.shape
        t = t.view(clips, -1).expand(clips, frames)  # one flow time for all frames, or one each
        condition = self.describe(t, label)  # [B, T, D]
        tokens = to_patches(x_t.flatten(0, 1), self.patch).unflatten(0, (clips, frames))
        x = self.enter(tokens) + self.places + self.moments[:frames]  # [B, T, N, D]
        for number, block in enumerate(self.blocks):
            x = self.one_block(number, block, x, condition)
        pictures = self.leave(self.norm(x)).flatten(0, 1)
        return from_patches(pictures, self.patch, height, width).unflatten(0, (clips, frames))

    def describe(self, t, label=None):
        """One condition for each frame. `t` is [B, T], and `label` is [B]."""
        return super().describe(t, None if label is None else label[:, None])

    def one_block(self, number, block, x, condition):
        """Decide which tokens sit in one row, and let them look at each other."""
        frames, patches = x.shape[1:3]
        if self.attention == "full":
            everywhere = condition.repeat_interleave(patches, dim=1)
            return block(x.flatten(1, 2), everywhere, self.turn_all).unflatten(1, (frames, patches))
        if number % 2 == 0:  # space: each row is one frame
            return block(x, condition[:, :, None], self.turn_space)
        x = x.transpose(1, 2)  # time: each row is one place
        return block(x, condition[:, None], self.turn_time).transpose(1, 2)


from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train on clips, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch05", device=device, resume=resume, data="practice-world-1")
    settings, world = config.model, config.world
    model = make_model(config).to(device)
    wishes = torch.arange(96, device=device) % len(LABELS)
    shape = (96, world.frames, 3, world.size, world.size)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        clips, label = clip_batch(config.train.batch, world, device)
        return label_loss(model, clips, label, config.flow.time_sampling)

    def draw(count=96, guidance=config.flow.guidance):
        follow = guided(model, wishes[:count], guidance)
        return to_frames(generate(follow, noise[:count], config.flow.steps))

    def show(step, loss):
        clips = draw(count=24)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], columns=4), world.fps)
        scores = score_asked(clips, wishes[:24].cpu())
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    train(run, model, make_loss, show)
    clips = draw()
    scores = score_asked(clips, wishes.cpu())
    scores["motion_without_guidance"] = score_asked(draw(guidance=1.0), wishes.cpu())["motion"]
    if settings.attention == "split":
        scores["full_attention_time"] = full_attention_time(config, device)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


from dataclasses import replace

from flowworld.core.estimate import seconds_per_step
from flowworld.models.video_dit import VideoDiT


def make_model(config):
    """The video model with all choices from the settings file."""
    model, world = config.model, config.world
    sizes = {"frames": world.frames, "size": world.size, "attention": model.attention}
    return VideoDiT(model.width, model.depth, model.heads, model.patch, **sizes)


def full_attention_time(config, device):
    """How many times longer a training step takes with full attention."""
    clips = clip_batch(4, config.world, device)[0]
    seconds = []
    for attention in ("full", "split"):
        model = make_model(replace(config, model=replace(config.model, attention=attention)))
        model = model.to(device)

        def one_step(model=model):
            loss = flow_loss(model, clips)
            loss.backward()
            loss.item()

        seconds.append(seconds_per_step(one_step))
    return seconds[0] / seconds[1]


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
