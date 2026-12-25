"""Generated from chapters/ch01_just_enough/main.py. Edit that file instead.

Run: python chapters/ch01_just_enough/summary.py --config chapters/ch01_just_enough/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


def face_picture(size=48):
    """A yellow face on a blue background, with shape [size, size, 3]."""
    line = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(line, line, indexing="ij")

    def disk(x0, y0, radius):
        return ((x - x0) ** 2 + (y - y0) ** 2 < radius**2)[..., None]

    mouth = disk(0, 0.05, 0.55) & ~disk(0, -0.12, 0.55) & (y > 0.1)[..., None]
    eyes = disk(-0.3, -0.25, 0.13) | disk(0.3, -0.25, 0.13)
    blue, yellow, dark = torch.tensor([[0.1, 0.3, 0.7], [1.0, 0.8, 0.2], [0.2, 0.1, 0.1]])
    return torch.where(eyes | mouth, dark, torch.where(disk(0, 0, 0.85), yellow, blue))


def places_of(picture):
    """The two numbers (down, right) of every pixel, from -3 to 3, with shape [pixels, 2]."""
    line = torch.linspace(-3, 3, len(picture))
    return torch.cartesian_prod(line, line)


def painter(width=64, bend=nn.ReLU):
    """A small network: a place goes in, a color comes out."""
    return nn.Sequential(
        nn.Linear(2, width), bend(),
        nn.Linear(width, width), bend(),
        nn.Linear(width, width), bend(),
        nn.Linear(width, 3),
    )  # fmt: skip


from PIL import Image

from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Teach a network the face, and save a movie of its progress."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch01", device=device, resume=resume, data="face-picture-1")
    picture = face_picture().to(device)
    places, colors = places_of(picture).to(device), picture.flatten(0, 1)
    network, moments = painter(config.model.width).to(device), []
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.train.lr)

    def make_loss():
        batch = torch.randint(len(places), (config.train.batch,), device=device)
        return ((network(places[batch]) - colors[batch]) ** 2).mean()

    seconds = seconds_per_step(lambda: make_loss().backward())
    print(estimate_training(seconds, config.train.steps, config.run.max_hours))
    for step in run.steps(network, optimizer):
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
            with torch.no_grad():
                moments.append(network(places).view_as(picture).clamp(0, 1).cpu())
    with torch.no_grad():
        difference = ((network(places) - colors) ** 2).mean().item()
    save_movie(run.samples / "movie.gif", moments)
    run.finish({"picture_loss": difference})
    print(f"loss for the whole picture: {difference:.4f}")
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def save_movie(path, moments, scale=5):
    """Save pictures with numbers from 0 to 1 as an animation, with a rest at the end."""
    frames = []
    for moment in moments:
        pixels = (255 * moment.numpy()).round().astype(np.uint8)
        frames.append(Image.fromarray(pixels.repeat(scale, 0).repeat(scale, 1)))
    if frames:  # a resumed run that was already finished has no new moments
        waits = [80] * (len(frames) - 1) + [2000]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=waits, loop=0)


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
