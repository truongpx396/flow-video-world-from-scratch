"""Generated from chapters/ch04_transformer/main.py. Edit that file instead.

Run: python chapters/ch04_transformer/summary.py --config chapters/ch04_transformer/configs/smoke.toml
"""

import torch
from torch import nn

from flowworld.models.attention import Attention
from flowworld.models.conv_net import waves


def to_patches(pictures, patch):
    """Cut pictures [B, C, H, W] into tokens [B, N, C * patch * patch]."""
    b, c, h, w = pictures.shape
    x = pictures.reshape(b, c, h // patch, patch, w // patch, patch)
    return x.permute(0, 2, 4, 1, 3, 5).flatten(3).flatten(1, 2)


def from_patches(tokens, patch, height, width):
    """Put the tokens back together. The exact reverse of `to_patches`."""
    b, rows, columns = len(tokens), height // patch, width // patch
    x = tokens.reshape(b, rows, columns, -1, patch, patch)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, -1, height, width)


import math

import torch.nn.functional as F
from torch import nn


def simple_attention(query, key, value, mask=None):
    """Every query [.., N, D] looks at all keys. `mask` is True where looking is allowed."""
    fit = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    if mask is not None:
        fit = fit.masked_fill(~mask, -math.inf)
    return fit.softmax(dim=-1) @ value


def fast_attention(query, key, value, mask=None):
    """The same answer from PyTorch. Its fast programs want exactly 4 dimensions."""
    parts = (x.flatten(0, -4) for x in (query, key, value))  # [rows, heads, N, D / heads]
    answer = F.scaled_dot_product_attention(*parts, mask)
    return answer.unflatten(0, query.shape[:-3])


class Attention(nn.Module):
    """All tokens [.., N, D] ask each other, with several heads."""

    def __init__(self, width, heads, simple=False):
        super().__init__()
        self.heads = heads
        self.ask = nn.Linear(width, 3 * width)  # query, key, and value in one go
        self.out = nn.Linear(width, width)
        self.look = simple_attention if simple else fast_attention

    def forward(self, x, turn=None, mask=None):
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))  # [.., N, 3, heads, D / heads]
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)  # each [.., heads, N, D / heads]
        if turn is not None:
            query, key = turn(query), turn(key)
        answer = self.look(query, key, value, mask)
        return self.out(answer.transpose(-3, -2).flatten(-2))


def places(rows, columns, width):
    """A pattern of `width` numbers for each place in the grid, with shape [N, width]."""
    row, column = torch.meshgrid(
        torch.arange(rows) / rows, torch.arange(columns) / columns, indexing="ij"
    )
    halves = [waves(row.flatten(), width // 2), waves(column.flatten(), width // 2)]
    return torch.cat(halves, dim=-1)


class Block(nn.Module):
    """Ask, then think. The condition sets scale, shift, and gate of both parts."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)  # brings numbers to normal size
        self.ask = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.adapt = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.adapt[1].weight)  # start as "do nothing"
        nn.init.zeros_(self.adapt[1].bias)

    def forward(self, x, condition, turn=None, mask=None):
        """`x` is [.., N, D], and `condition` is [.., 1, D] or [.., N, D]."""
        scale_1, shift_1, gate_1, scale_2, shift_2, gate_2 = self.adapt(condition).chunk(6, dim=-1)
        x = x + gate_1 * self.ask(self.norm(x) * (1 + scale_1) + shift_1, turn, mask)
        return x + gate_2 * self.think(self.norm(x) * (1 + scale_2) + shift_2)


class DiT(nn.Module):
    """A diffusion transformer that predicts the velocity of pictures [B, C, H, W]."""

    def __init__(self, width=128, depth=4, heads=4, patch=4, size=32, labels=12, positions=True,
                 channels=3):  # fmt: skip
        super().__init__()
        self.patch, self.labels = patch, labels  # the number `labels` means "no label"
        self.enter = nn.Linear(channels * patch**2, width)
        pattern = places(size // patch, size // patch, width) * positions
        self.places = nn.Parameter(pattern)  # training may improve the patterns
        self.clock = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.name = nn.Embedding(labels + 1, width)
        nn.init.normal_(self.name.weight, std=0.02)  # small, so the gates open slowly
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, channels * patch**2)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.places.requires_grad_(positions)

    def describe(self, t, label=None):
        """The condition: the flow time and the label, as one list of numbers."""
        if label is None:
            label = torch.full_like(t, self.labels, dtype=torch.long)
        return self.clock(waves(t)) + self.name(label)

    def forward(self, x_t, t, label=None):
        condition = self.describe(t, label)[:, None]  # one for all tokens
        x = self.enter(to_patches(x_t, self.patch)) + self.places
        for block in self.blocks:
            x = block(x, condition)
        return from_patches(self.leave(self.norm(x)), self.patch, *x_t.shape[-2:])


import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import euler_step, generate, heun_step
from flowworld.world.batches import LABELS, grid, picture_batch, save_gif, to_frames
from flowworld.world.scores import score_pictures


from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train on pictures, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch04", device=device, resume=resume, data="practice-world-1")
    settings = config.model
    model = DiT(settings.width, settings.depth, settings.heads, settings.patch).to(device)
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
    scores["simple_attention_time"] = simple_attention_time(settings, device)
    save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


from flowworld.core.estimate import seconds_per_step

COMPARE = {"euler_19": {"steps": 19, "step": euler_step}, "guidance_2": {"guidance": 2.0}}


def simple_attention_time(settings, device):
    """How many times longer our simple attention takes than PyTorch's version."""
    tokens = torch.randn(64, 256, settings.width, device=device)
    seconds = []
    for simple in (True, False):
        layer = Attention(settings.width, settings.heads, simple).to(device)
        seconds.append(seconds_per_step(lambda layer=layer: layer(tokens).sum().item()))
    return seconds[0] / seconds[1]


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
