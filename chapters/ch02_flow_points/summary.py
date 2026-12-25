"""Generated from chapters/ch02_flow_points/main.py. Edit that file instead.

Run: python chapters/ch02_flow_points/summary.py --config chapters/ch02_flow_points/configs/smoke.toml
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

COLORS = {"noise": "#E69F00", "data": "#0072B2", "model": "#009E73", "bug": "#A32A00"}


def face_points(count, jitter=0.03, generator=None):
    """Random dots on a smiling face, with shape [count, 2]."""
    part = torch.rand(count, 1, generator=generator)
    turn = torch.rand(count, generator=generator)

    def arc(radius, start, length):
        angle = 2 * math.pi * (start + length * turn)
        return radius * torch.stack([angle.cos(), angle.sin()], dim=1)

    outline = arc(1.5, start=0.0, length=1.0)
    mouth = arc(0.8, start=0.57, length=0.36)
    side = torch.rand(count, generator=generator).round() * 2 - 1  # -1 is left, 1 is right
    size = 0.12 * torch.rand(count, 1, generator=generator).sqrt()
    eyes = torch.stack([0.55 * side, torch.full((count,), 0.5)], dim=1) + size * arc(1, 0, 1)

    clean = torch.where(part < 0.6, outline, torch.where(part < 0.8, mouth, eyes))
    return clean + jitter * torch.randn(count, 2, generator=generator)


def draw(pictures):
    """Draw sets of dots side by side. `pictures` is {title: (dots, kind)}."""
    figure, axes = plt.subplots(1, len(pictures), figsize=(3 * len(pictures), 3.3), squeeze=False)
    for axis, (title, (dots, kind)) in zip(axes[0], pictures.items(), strict=True):
        axis.scatter(dots[:, 0].cpu(), dots[:, 1].cpu(), s=2, color=COLORS[kind])
        axis.set(title=title, xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
    figure.tight_layout()
    return figure


import torch


def mix(data, noise, t):
    """Return the point at flow time `t` on each path, and the velocity of each path."""
    t = t.view(-1, *[1] * (data.dim() - 1))  # one time per example, such as [B, 1] for dots
    x_t = (1 - t) * noise + t * data
    velocity = data - noise
    return x_t, velocity


def pick_times(count, how="uniform", device="cpu"):
    """Random flow times between 0 and 1, one per example."""
    if how == "uniform":
        return torch.rand(count, device=device)
    if how == "logit-normal":  # more values near the middle
        return torch.sigmoid(torch.randn(count, device=device))
    raise ValueError(f"times must be `uniform` or `logit-normal`, not `{how}`")


def flow_loss(model, data, times="uniform"):
    """How far the model's arrows are from the true ones: the average squared mistake."""
    noise = torch.randn_like(data)
    t = pick_times(len(data), times, data.device)
    x_t, velocity = mix(data, noise, t)
    return ((model(x_t, t) - velocity) ** 2).mean()


import torch
from torch import nn


class PointMLP(nn.Module):
    """Predict the velocity of 2D dots from their places and the flow time."""

    def __init__(self, width=128, depth=3, speeds=(2.0, 4.0)):
        super().__init__()
        self.speeds = speeds
        sizes = [3 + 3 * 2 * len(speeds)] + [width] * depth
        layers = []
        for before, after in zip(sizes, sizes[1:], strict=False):
            layers += [nn.Linear(before, after), nn.SiLU()]  # SiLU is a smooth bend
        self.layers = nn.Sequential(*layers, nn.Linear(width, 2))

    def forward(self, x_t, t):
        """`x_t` has shape [B, 2], and `t` has shape [B]."""
        inputs = torch.cat([x_t, t[:, None]], dim=1)
        waves = [wave(speed * inputs) for speed in self.speeds for wave in (torch.sin, torch.cos)]
        return self.layers(torch.cat([inputs, *waves], dim=1))


@torch.no_grad()
def sample(model, noise, steps=20):
    """Follow the model's arrows from noise (t = 0) to data (t = 1). Returns every moment."""
    moments = [noise]
    for i in range(steps):
        t = torch.full((len(noise),), i / steps, device=noise.device)
        moments.append(moments[-1] + model(moments[-1], t) / steps)
    return moments


def score_points(dots, near=0.1):
    """Compare new dots with the true face. 1 is best."""
    face = face_points(2000, jitter=0, generator=torch.Generator().manual_seed(0))
    distances = torch.cdist(dots.cpu(), face)
    return {
        "on_shape": (distances.amin(dim=1) < near).float().mean().item(),
        "covered": (distances.amin(dim=0) < near).float().mean().item(),
    }


def from_diffusion(mixed, noise, keep, add):
    """Turn a diffusion model's answer (the noise) into our point, velocity, and flow time."""
    data = (mixed - add * noise) / keep
    total = keep + add
    return mixed / total, data - noise, keep / total


import torch

from flowworld.core.estimate import estimate_training, seconds_per_step


def announce(run, make_loss):
    """Say what the run will take, before it starts. A few steps are timed, but not used."""
    settings = run.config

    def one_step():
        loss = make_loss()
        loss.backward()
        loss.item()  # wait until a graphics chip has really finished

    seconds = seconds_per_step(one_step)
    run.meter.look()
    estimate = estimate_training(
        seconds, settings.train.steps, settings.run.max_hours, memory_gb=run.meter.peak_gb
    )
    print(f"Device: {run.device.type} | seed: {settings.run.seed} | folder: {run.folder}")
    print(estimate)


def train(run, model, make_loss, show=None):
    """Train for `train.steps` steps. `make_loss()` gets a batch and returns its loss."""
    settings = run.config.train
    announce(run, make_loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)
    for step in run.steps(model, optimizer):
        calm = min(1, 5 * (1 - step / settings.steps))  # slow down in the last fifth
        optimizer.param_groups[0]["lr"] = settings.lr * calm
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            run.log(step, loss=loss.item())
        if show and run.sample_due():
            show(step, loss.item())


def save_movie(path, moments, kind="model"):
    """Save the moments of `sample` as an animated picture."""
    pictures = []
    for i, dots in enumerate(moments):
        figure = draw({f"flow time t = {i / (len(moments) - 1):.2f}": (dots, kind)})
        figure.canvas.draw()
        pictures.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("P"))
        plt.close(figure)
    waits = [600] + [80] * (len(pictures) - 2) + [2000]  # rest at the start and at the end
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=waits, loop=0)


from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Train on the face, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    plt.switch_backend("agg")  # save pictures without opening a window
    run = Run(config, "ch02", device=device, resume=resume, data="face-points-1")
    model = PointMLP(config.model.width, config.model.depth).to(device)
    noise = torch.randn(2000, 2, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        dots = face_points(config.train.batch).to(device)
        return flow_loss(model, dots, config.flow.time_sampling)

    def show(step, loss):
        dots = sample(model, noise, config.flow.steps)[-1]
        draw({f"step {step}": (dots, "model")}).savefig(run.samples / f"step_{step:05}.png")
        plt.close()
        print(f"step {step}: loss {loss:.2f}, on_shape {score_points(dots)['on_shape']:.2f}")

    train(run, model, make_loss, show)
    moments = sample(model, noise, config.flow.steps)
    save_movie(run.samples / "movie.gif", moments)
    scores = score_points(moments[-1])
    for steps, name in ((1, "1_step"), (4, "4_steps"), (100, "100_steps")):
        scores[f"on_shape_{name}"] = score_points(sample(model, noise, steps)[-1])["on_shape"]
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
