"""Generated from chapters/ch03_points_to_pictures/main.py. Edit that file instead.

Run: python chapters/ch03_points_to_pictures/summary.py --config chapters/ch03_points_to_pictures/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.flow.paths import flow_loss
from flowworld.world.batches import LABELS, grid, picture_batch, save_gif, to_frames
from flowworld.world.scores import score_pictures


import math

import torch
import torch.nn.functional as F
from torch import nn


def waves(values, count=64):
    """Turn each number into `count` waves, from slow to fast. Adds one dimension at the end."""
    speeds = torch.logspace(0, 2, count // 2, device=values.device)  # from 1 to 100
    angles = math.pi / 2 * values[..., None] * speeds
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ConvBlock(nn.Module):
    """Two convolutions. The condition is added between them."""

    def __init__(self, before, after, condition):
        super().__init__()
        self.first = nn.Conv2d(before, after, 3, padding=1)
        self.second = nn.Conv2d(after, after, 3, padding=1)
        self.norm_1, self.norm_2 = nn.GroupNorm(8, after), nn.GroupNorm(8, after)
        self.tell = nn.Linear(condition, after)
        self.short = nn.Conv2d(before, after, 1)

    def forward(self, x, condition):
        y = F.silu(self.norm_1(self.first(x)))
        y = y + self.tell(condition)[:, :, None, None]  # the same for every pixel
        y = F.silu(self.norm_2(self.second(y)))
        return self.short(x) + y


class ConvNet(nn.Module):
    """A small U-Net that predicts the velocity of pictures [B, 3, H, W]."""

    def __init__(self, width=32, labels=12):
        super().__init__()
        self.labels = labels  # this number itself means "no label"
        small, middle, large = width, 2 * width, 4 * width
        self.clock = nn.Sequential(nn.Linear(64, large), nn.SiLU(), nn.Linear(large, large))
        self.name = nn.Embedding(labels + 1, large)  # one list of numbers for each label
        self.down_1 = ConvBlock(3, small, large)
        self.down_2 = ConvBlock(small, middle, large)
        self.down_3 = ConvBlock(middle, large, large)
        self.bottom = ConvBlock(large, large, large)
        self.up_2 = ConvBlock(large + middle, middle, large)
        self.up_1 = ConvBlock(middle + small, small, large)
        self.out = nn.Conv2d(small, 3, 3, padding=1)

    def forward(self, x_t, t, label=None):
        if label is None:
            label = torch.full((len(x_t),), self.labels, device=x_t.device)
        condition = F.silu(self.clock(waves(t)) + self.name(label))
        a = self.down_1(x_t, condition)  # 32 x 32
        b = self.down_2(F.avg_pool2d(a, 2), condition)  # 16 x 16
        c = self.down_3(F.avg_pool2d(b, 2), condition)  # 8 x 8
        c = self.bottom(c, condition)
        b = self.up_2(torch.cat([F.interpolate(c, scale_factor=2), b], dim=1), condition)
        a = self.up_1(torch.cat([F.interpolate(b, scale_factor=2), a], dim=1), condition)
        return self.out(a)


import torch

from flowworld.flow.paths import flow_loss


def forget_some(label, nothing, share=0.1):
    """Replace a random share of the labels with the number that means "no label"."""
    hide = torch.rand(len(label), device=label.device) < share
    return torch.where(hide, nothing, label)


def label_loss(model, data, label, times="uniform"):
    """The flow matching loss for a model that also gets a label."""
    label = forget_some(label, model.labels)
    return flow_loss(lambda x_t, t: model(x_t, t, label), data, times)


import torch


def euler_step(model, x, t, size):
    """Follow the arrow at this place. One question to the model."""
    return x + size * model(x, t)


def heun_step(model, x, t, size):
    """Try the step, look at the arrow there, and use the average. Two questions."""
    here = model(x, t)
    there = model(x + size * here, t + size)
    return x + size * (here + there) / 2


@torch.no_grad()
def generate(model, noise, steps=20, step=heun_step, watch=None):
    """Go from noise (t = 0) to data (t = 1). `watch` is called with every moment."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        last = i + 1 == steps  # a second look at t = 1 would ask what was never practiced
        x = (euler_step if last else step)(model, x, t, 1 / steps)
        if watch:
            watch(x)
    return x


def guided(model, label, guidance=1.0):
    """Return a model with only `x_t` and `t` as inputs that follows the label more strongly."""

    def velocity(x_t, t):
        with_label = model(x_t, t, label)
        if guidance == 1:
            return with_label  # nothing to add, so save half of the work
        without = model(x_t, t)
        return without + guidance * (with_label - without)

    return velocity


from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train on pictures, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch03", device=device, resume=resume, data="practice-world-1")
    model = ConvNet(config.model.width).to(device)
    wishes = torch.arange(240, device=device) % len(LABELS)
    noise = torch.randn(240, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        pictures, label = picture_batch(config.train.batch, device=device)
        return label_loss(model, pictures, label, config.flow.time_sampling)

    def draw(steps=config.flow.steps, step=heun_step, guidance=1.0):
        return to_frames(generate(guided(model, wishes, guidance), noise, steps, step))

    def show(step, loss):
        pictures = draw()
        plt.imsave(run.samples / f"step_{step:06}.png", grid(pictures[:24], columns=12))
        right = score_pictures(pictures, wishes.cpu())["right_object"]
        print(f"step {step}: loss {loss:.3f}, right_object {right:.2f}")

    train(run, model, make_loss, show)
    scores = score_pictures(draw(), wishes.cpu())
    for name, options in COMPARE.items():
        scores[f"right_object_{name}"] = score_pictures(draw(**options), wishes.cpu())[
            "right_object"
        ]
    save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


COMPARE = {
    "euler_5": {"steps": 5, "step": euler_step},
    "heun_3": {"steps": 3},
    "euler_19": {"steps": 19, "step": euler_step},
    "guidance_2": {"guidance": 2.0},
    "guidance_10": {"guidance": 10.0},
}


def save_movie(path, model, wishes, noise):
    """Save the way from noise to picture as an animation, with a rest at the end."""
    moments = [noise]
    generate(guided(model, wishes), noise, steps=24, watch=moments.append)
    moments += [moments[-1]] * 16
    frames = np.stack([to_frames(moment) for moment in moments], axis=1)
    save_gif(path, grid(frames, columns=4), fps=12)


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
